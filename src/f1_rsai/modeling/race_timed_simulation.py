"""Chronological race progression using existing vehicle and strategy models."""

from dataclasses import replace

from f1_rsai.modeling.pit_loss_contract import PitLossRequest
from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyConfig,
    SimulationStrategyDecision,
    SimulationStrategyProvider,
    apply_strategy_decisions,
    retain_strategy,
)
from f1_rsai.modeling.race_event_simulation import (
    EventSimulationEngine,
    SimulationEventLapAdjustment,
)
from f1_rsai.modeling.race_simulation_conditions import (
    SimulationConditionAdjustment,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_events import SimulationRaceEvent
from f1_rsai.modeling.race_timed_contract import (
    TimedLapProposal,
    TimedRaceResult,
    TimedRaceSchedule,
    TimedRaceState,
    TimedRaceTransition,
    TimedTransitionKind,
    complete_crossing,
    restart_race,
    suspend_race,
)
from f1_rsai.modeling.race_timed_traffic import timed_traffic_exposure
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationLap,
    VehicleSimulationState,
    stops_after_pit_closure,
)


class TimedRaceEngine:
    """Advance by finish-line crossings rather than advancing all cars together.

    The existing lap-level vehicle, weather and pit-loss models are reused.
    Conditions are sampled at lap launch. Retirement and red flags interrupt
    pending laps immediately; other changes affect the next launch. Timing is
    a research approximation, not a sector-level or sporting-rule simulator.
    """

    def __init__(
        self,
        event_engine: EventSimulationEngine,
        strategy_provider: SimulationStrategyProvider = retain_strategy,
        configuration: SimulationStrategyConfig | None = None,
    ) -> None:
        if not callable(strategy_provider):
            raise RaceSimulationError("Invalid timed strategy provider.")

        self.event_engine = event_engine
        self.strategy_provider = strategy_provider
        self.configuration = configuration or SimulationStrategyConfig()

    def initial_state(
        self,
        vehicle: VehicleSimulationState,
    ) -> TimedRaceState:
        """Initialize a fresh or supplied common-clock snapshot."""

        return TimedRaceState(
            vehicle=vehicle,
            clock_seconds=max(driver.elapsed_time_seconds for driver in vehicle.race.drivers),
        )

    def _activate_event(
        self,
        state: TimedRaceState,
        event: SimulationRaceEvent,
    ) -> TimedRaceState:
        race = state.vehicle.race

        if event.race_lap != state.race_lap:
            raise RaceSimulationError("Timed event leader-lap boundary mismatch.")

        if any(
            incident.driver_id not in {driver.driver_id for driver in race.drivers}
            for incident in event.incidents
        ):
            raise RaceSimulationError("Incident references an unknown timed driver.")

        active = {driver.driver_id for driver in race.running_drivers}

        retired = {
            incident.driver_id
            for incident in event.incidents
            if incident.retirement and incident.driver_id in active
        }

        active -= retired

        drivers = tuple(
            (
                replace(
                    driver,
                    status=SimulationDriverStatus.RETIRED,
                )
                if driver.driver_id in retired
                else driver
            )
            for driver in race.drivers
        )

        entries = tuple(
            (
                replace(
                    entry,
                    planned_stops=(),
                )
                if entry.vehicle.driver_id in retired
                else entry
            )
            for entry in state.vehicle.entries
        )

        pending = {
            proposal.driver_id: proposal
            for proposal in state.pending
            if proposal.driver_id in active
        }

        delayed = {
            identity: delay for identity, delay in state.incident_delays if identity in active
        }

        for incident in event.incidents:
            identity = incident.driver_id

            if identity not in active or not incident.delay_seconds:
                continue

            if identity in pending:
                proposal = pending[identity]

                pending[identity] = replace(
                    proposal,
                    adjustment=replace(
                        proposal.adjustment,
                        incident_delay_seconds=(
                            proposal.adjustment.incident_delay_seconds + incident.delay_seconds
                        ),
                    ),
                )

            else:
                delayed[identity] = delayed.get(identity, 0.0) + incident.delay_seconds

        restart_losses = {
            identity: loss for identity, loss in state.restart_losses if identity in active
        }

        restart_loss = self.event_engine.configuration.restart_loss(
            race.track_condition,
            event.condition,
        )

        if restart_loss:
            for identity in active:
                restart_losses[identity] = restart_losses.get(identity, 0.0) + restart_loss

        forced = set(state.forced_reviews) & active
        previous = state.active_event

        if (
            previous is None
            or event.pit_lane_closed
            or (
                self.configuration.review_on_neutralization
                and event.condition != previous.condition
            )
            or (self.configuration.review_on_weather_change and event.weather != previous.weather)
        ):
            forced.update(active)

        return replace(
            state,
            vehicle=replace(
                state.vehicle,
                race=replace(
                    race,
                    drivers=drivers,
                    track_condition=event.condition,
                    revision=race.revision + 1,
                ),
                entries=entries,
            ),
            active_event=event,
            pending=tuple(pending[identity] for identity in sorted(pending)),
            release_times=tuple(item for item in state.release_times if item[0] in active),
            incident_delays=tuple(sorted(delayed.items())),
            restart_losses=tuple(sorted(restart_losses.items())),
            forced_reviews=tuple(sorted(forced)),
        )

    def _review_driver(
        self,
        state: TimedRaceState,
        identity: str,
        event: SimulationRaceEvent,
    ) -> tuple[TimedRaceState, SimulationStrategyDecision | None]:
        driver = state.vehicle.race.driver_for(identity)

        driver_event = replace(
            event,
            race_lap=driver.completed_laps + 1,
        )

        review = (
            driver.completed_laps % self.configuration.review_interval_laps == 0
            or identity in state.forced_reviews
            or event.pit_lane_closed
        )

        decision = None
        vehicle = state.vehicle

        if review:
            if state.review_count >= self.configuration.maximum_reviews:
                raise RaceSimulationError("Timed strategy review budget exceeded.")

            decision = self.strategy_provider(
                vehicle,
                driver_event,
                identity,
            )

            if decision.driver_id != identity:
                raise RaceSimulationError("Timed strategy provider returned wrong driver.")

            vehicle = apply_strategy_decisions(
                vehicle,
                driver_event,
                (decision,),
            )

        entry = vehicle.entry_for(identity)

        pit_model = self.event_engine.vehicle_engine.pit_loss_model

        available_pit_cost = any(
            profile.condition == event.condition for profile in pit_model.circuit_profile.profiles
        )

        if event.pit_lane_closed or not available_pit_cost:
            remaining = stops_after_pit_closure(
                vehicle,
                identity,
                driver_event.race_lap,
            )

            vehicle = replace(
                vehicle,
                entries=tuple(
                    (
                        replace(
                            entry,
                            planned_stops=remaining,
                        )
                        if item.vehicle.driver_id == identity
                        else item
                    )
                    for item in vehicle.entries
                ),
            )

        return (
            replace(
                state,
                vehicle=vehicle,
                review_count=(state.review_count + int(decision is not None)),
                forced_reviews=tuple(item for item in state.forced_reviews if item != identity),
            ),
            decision,
        )

    def _launch(
        self,
        state: TimedRaceState,
        identity: str,
        event: SimulationRaceEvent,
    ) -> TimedRaceState:
        race = state.vehicle.race
        driver = race.driver_for(identity)
        entry = state.vehicle.entry_for(identity)
        vehicle_engine = self.event_engine.vehicle_engine

        dynamics = vehicle_engine.vehicle_model.advance(entry.vehicle)

        start = max(
            state.clock_seconds,
            driver.elapsed_time_seconds,
            dict(state.release_times).get(identity, 0.0),
        )

        race_lap = driver.completed_laps + 1

        traffic = timed_traffic_exposure(
            identity,
            driver.completed_laps,
            start,
            dynamics.driving_time_seconds,
            tuple(proposal.sample for proposal in state.pending),
            vehicle_engine.traffic_model.configuration,
        )

        stop = (
            entry.planned_stops[0]
            if entry.planned_stops and entry.planned_stops[0].pit_lap == race_lap
            else None
        )

        pit_loss = 0.0

        if stop is not None:
            pit_loss = vehicle_engine.pit_loss_model.predict(
                PitLossRequest(
                    circuit_id=race.configuration.circuit_id,
                    race_lap=race_lap,
                    condition=event.condition,
                )
            ).loss_seconds

        lap = VehicleSimulationLap(
            race_lap,
            dynamics,
            traffic.loss_seconds,
            pit_loss,
            stop,
        )

        weather = self.event_engine.weather_configuration

        penalty = (
            0.0
            if weather is None
            else weather.penalty_for(
                entry.vehicle.tyre.compound,
                event.weather,
            )
        )

        condition = SimulationConditionAdjustment(
            driving_time_seconds=dynamics.driving_time_seconds,
            condition=event.condition,
            weather=event.weather,
            previous_condition=event.condition,
            configuration=self.event_engine.configuration,
            tyre_weather_penalty_seconds=penalty,
        )

        adjustment = SimulationEventLapAdjustment(
            driver_id=identity,
            weather_delay_seconds=condition.weather_delay_seconds,
            neutralization_delay_seconds=condition.neutralization_delay_seconds,
            restart_loss_seconds=dict(state.restart_losses).get(identity, 0.0),
            incident_delay_seconds=dict(state.incident_delays).get(identity, 0.0),
            overtaking_loss_seconds=0.0,
            tyre_weather_penalty_seconds=penalty,
        )

        proposal = TimedLapProposal(
            lap,
            event,
            start,
            adjustment,
            traffic,
        )

        # Same-distance cars cannot pass under neutralization unless
        # a pit stop or incident explains the change.
        if (
            event.condition != PitTrackCondition.GREEN
            and stop is None
            and not adjustment.incident_delay_seconds
        ):
            ahead_ids = []

            for item in race.classification:
                if item.driver_id == identity:
                    break

                if item.completed_laps == driver.completed_laps:
                    ahead_ids.append(item.driver_id)

            ahead = next(
                (
                    item
                    for candidate in reversed(ahead_ids)
                    for item in state.pending
                    if item.driver_id == candidate and item.lap.race_lap == race_lap
                ),
                None,
            )

            if (
                ahead is not None
                and ahead.lap.executed_stop is None
                and not ahead.adjustment.incident_delay_seconds
                and proposal.finish_seconds < ahead.finish_seconds
            ):
                delay = (
                    ahead.finish_seconds
                    + self.event_engine.configuration.minimum_following_gap_seconds
                    - proposal.finish_seconds
                )

                proposal = replace(
                    proposal,
                    adjustment=replace(
                        adjustment,
                        overtaking_loss_seconds=delay,
                    ),
                )

        return replace(
            state,
            pending=tuple(
                sorted(
                    (*state.pending, proposal),
                    key=lambda item: item.driver_id,
                )
            ),
            release_times=tuple(item for item in state.release_times if item[0] != identity),
            incident_delays=tuple(item for item in state.incident_delays if item[0] != identity),
            restart_losses=tuple(item for item in state.restart_losses if item[0] != identity),
        )

    def _prepare(
        self,
        state: TimedRaceState,
    ) -> tuple[TimedRaceState, tuple[SimulationStrategyDecision, ...]]:
        if state.winner_id is not None:
            return state, ()

        event = state.active_event

        if event is None:
            raise RaceSimulationError("Timed lap requires an active race event.")

        decisions = []

        existing = {proposal.driver_id for proposal in state.pending}

        missing = tuple(
            driver.driver_id
            for driver in state.vehicle.race.classification
            if driver.status == SimulationDriverStatus.RUNNING and driver.driver_id not in existing
        )

        prepared = state

        for identity in missing:
            prepared, decision = self._review_driver(
                prepared,
                identity,
                event,
            )

            if decision is not None:
                decisions.append(decision)

            prepared = self._launch(
                prepared,
                identity,
                event,
            )

        return prepared, tuple(decisions)

    def step(
        self,
        state: TimedRaceState,
        schedule: TimedRaceSchedule,
    ) -> TimedRaceTransition:
        if state.race_finished:
            raise RaceSimulationError("Timed race is already finished.")

        if schedule.events.scheduled_laps != state.vehicle.race.configuration.scheduled_laps:
            raise RaceSimulationError("Timed event schedule distance mismatch.")

        if state.suspended_flag is not None:
            return TimedRaceTransition(
                state,
                restart_race(state),
                TimedTransitionKind.RESTART,
            )

        if state.winner_id is None:
            flag = schedule.flag_for(state.race_lap)

            if flag is not None and flag.race_lap not in state.served_red_flags:
                return TimedRaceTransition(
                    state,
                    suspend_race(state, flag),
                    TimedTransitionKind.RED_FLAG,
                    red_flag=flag,
                )

            event = schedule.events.event_for(state.race_lap)

            if state.active_event != event:
                if state.active_event is not None and state.active_event.race_lap == event.race_lap:
                    raise RaceSimulationError("Timed schedule changes an already active event.")

                return TimedRaceTransition(
                    state,
                    self._activate_event(state, event),
                    TimedTransitionKind.EVENT,
                )

        prepared, decisions = self._prepare(state)

        return TimedRaceTransition(
            state,
            complete_crossing(prepared),
            TimedTransitionKind.CROSSING,
            prepared=prepared,
            decisions=decisions,
        )

    def run(
        self,
        initial_state: VehicleSimulationState | TimedRaceState,
        schedule: TimedRaceSchedule,
        *,
        maximum_steps: int | None = None,
    ) -> TimedRaceResult:
        state = (
            initial_state
            if isinstance(initial_state, TimedRaceState)
            else self.initial_state(initial_state)
        )

        if schedule.events.scheduled_laps != state.vehicle.race.configuration.scheduled_laps:
            raise RaceSimulationError("Timed event schedule distance mismatch.")

        limit = (
            schedule.events.scheduled_laps * (len(state.vehicle.race.drivers) + 1)
            + 2 * len(schedule.red_flags)
            + 1
            if maximum_steps is None
            else maximum_steps
        )

        if type(limit) is not int or limit < 0:
            raise RaceSimulationError("Invalid timed simulation step budget.")

        initial = state
        transitions = []

        for _ in range(limit):
            if state.race_finished:
                break

            transition = self.step(
                state,
                schedule,
            )

            transitions.append(transition)

            state = transition.after

        return TimedRaceResult(
            initial,
            schedule,
            tuple(transitions),
        )
