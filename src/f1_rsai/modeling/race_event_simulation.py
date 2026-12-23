"""Event-aware orchestration of multi-driver vehicle simulation."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_event_compression_bridge import calculate_compression_reductions
from f1_rsai.modeling.race_simulation_conditions import (
    SimulationConditionAdjustment,
    SimulationConditionConfig,
    SimulationOvertakingModel,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventSchedule,
    SimulationRaceEvent,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationEngine,
    VehicleSimulationState,
    VehicleSimulationTransition,
    stops_after_pit_closure,
)
from f1_rsai.modeling.race_weather_tyre_performance import WeatherTyrePerformanceConfig
from f1_rsai.modeling.race_weather_vehicle_model import (
    AssumedWetVehicleLap,
    WeatherCapableVehicleModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class SimulationEventLapAdjustment:
    driver_id: str
    weather_delay_seconds: float
    neutralization_delay_seconds: float
    restart_loss_seconds: float
    incident_delay_seconds: float
    overtaking_loss_seconds: float
    tyre_weather_penalty_seconds: float = 0.0

    def __post_init__(self) -> None:
        for value in (
            self.weather_delay_seconds,
            self.tyre_weather_penalty_seconds,
            self.neutralization_delay_seconds,
            self.restart_loss_seconds,
            self.incident_delay_seconds,
            self.overtaking_loss_seconds,
        ):
            validate_finite_number(
                "event_adjustment",
                value,
                minimum=0.0,
            )

    @property
    def total_seconds(self) -> float:
        return (
            self.weather_delay_seconds
            + self.tyre_weather_penalty_seconds
            + self.neutralization_delay_seconds
            + self.restart_loss_seconds
            + self.incident_delay_seconds
            + self.overtaking_loss_seconds
        )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "driver_id": self.driver_id,
            "weather_delay_seconds": self.weather_delay_seconds,
            "neutralization_delay_seconds": (self.neutralization_delay_seconds),
            "restart_loss_seconds": self.restart_loss_seconds,
            "incident_delay_seconds": self.incident_delay_seconds,
            "overtaking_loss_seconds": self.overtaking_loss_seconds,
            "total_seconds": self.total_seconds,
        }
        if self.tyre_weather_penalty_seconds:
            payload["tyre_weather_penalty_seconds"] = self.tyre_weather_penalty_seconds
        return payload


def prepare_event_state(
    state: VehicleSimulationState,
    event: SimulationRaceEvent,
) -> VehicleSimulationState:
    if state.race.race_finished:
        raise RaceSimulationError("Cannot apply events to a completed race.")

    running = state.race.running_drivers

    if any(driver.completed_laps + 1 != event.race_lap for driver in running):
        raise RaceSimulationError("Event simulation requires a shared lap boundary.")

    active_ids = {driver.driver_id for driver in running}

    field_ids = {driver.driver_id for driver in state.race.drivers}

    if any(incident.driver_id not in field_ids for incident in event.incidents):
        raise RaceSimulationError("Incident references an unknown driver.")

    retired_ids = {
        incident.driver_id
        for incident in event.incidents
        if incident.retirement and incident.driver_id in active_ids
    }

    drivers = tuple(
        (
            replace(
                driver,
                status=SimulationDriverStatus.RETIRED,
            )
            if driver.driver_id in retired_ids
            else driver
        )
        for driver in state.race.drivers
    )

    entries = []

    for entry in state.entries:
        identity = entry.vehicle.driver_id

        if identity in retired_ids:
            entries.append(replace(entry, planned_stops=()))

        elif event.pit_lane_closed and identity in active_ids:
            entries.append(
                replace(
                    entry,
                    planned_stops=stops_after_pit_closure(state, identity, event.race_lap),
                )
            )

        else:
            entries.append(entry)

    return VehicleSimulationState(
        race=replace(
            state.race,
            drivers=drivers,
            track_condition=event.condition,
        ),
        entries=tuple(entries),
    )


def _calculate_uncompressed_event_adjustments(
    before: VehicleSimulationState,
    event: SimulationRaceEvent,
    transition: VehicleSimulationTransition,
    configuration: SimulationConditionConfig,
    weather_configuration: WeatherTyrePerformanceConfig | None = None,
) -> tuple[SimulationEventLapAdjustment, ...]:
    adjustments = {}
    proposed_times = {}
    pitting = []
    incidents = []

    for lap in transition.laps:
        if (
            isinstance(lap.dynamics, AssumedWetVehicleLap)
            and lap.dynamics.weather_configuration != weather_configuration
        ):
            raise RaceSimulationError("Wet vehicle and event weather configurations differ.")

        # The tyre driven on this lap is the pre-stop tyre. A pit stop changes
        # the compound only for the following lap.
        penalty = (
            0.0
            if weather_configuration is None
            else weather_configuration.penalty_for(lap.dynamics.before.tyre.compound, event.weather)
        )
        condition = SimulationConditionAdjustment(
            driving_time_seconds=(lap.dynamics.driving_time_seconds),
            condition=event.condition,
            weather=event.weather,
            previous_condition=before.race.track_condition,
            configuration=configuration,
            tyre_weather_penalty_seconds=penalty,
        )

        incident = event.incident_for(lap.driver_id)

        incident_delay = incident.delay_seconds if incident is not None else 0.0

        if incident is not None:
            incidents.append(lap.driver_id)

        if lap.executed_stop is not None:
            pitting.append(lap.driver_id)

        adjustment = SimulationEventLapAdjustment(
            driver_id=lap.driver_id,
            weather_delay_seconds=condition.weather_delay_seconds,
            neutralization_delay_seconds=(condition.neutralization_delay_seconds),
            restart_loss_seconds=condition.restart_loss_seconds,
            incident_delay_seconds=incident_delay,
            overtaking_loss_seconds=0.0,
            tyre_weather_penalty_seconds=condition.tyre_weather_penalty_seconds,
        )

        adjustments[lap.driver_id] = adjustment

        proposed_times[lap.driver_id] = lap.total_time_seconds + adjustment.total_seconds

    overtaking = SimulationOvertakingModel(configuration).evaluate(
        transition.before.race,
        proposed_times,
        condition=event.condition,
        pitting_drivers=tuple(pitting),
        incident_drivers=tuple(incidents),
    )

    return tuple(
        replace(
            adjustments[item.driver_id],
            overtaking_loss_seconds=(item.restriction_loss_seconds),
        )
        for item in overtaking
    )


def calculate_event_adjustments(
    before: VehicleSimulationState,
    event: SimulationRaceEvent,
    transition: VehicleSimulationTransition,
    configuration: SimulationConditionConfig,
    weather_configuration: WeatherTyrePerformanceConfig | None = None,
) -> tuple[SimulationEventLapAdjustment, ...]:
    """Calculate event delays with bounded safety-car compression."""

    adjustments = _calculate_uncompressed_event_adjustments(
        before,
        event,
        transition,
        configuration,
        weather_configuration,
    )

    if event.condition != PitTrackCondition.SAFETY_CAR:
        return adjustments

    provisional = apply_event_adjustments(
        transition,
        adjustments,
    )

    reductions = calculate_compression_reductions(
        provisional,
        adjustments,
    )

    return tuple(
        replace(
            adjustment,
            neutralization_delay_seconds=(
                adjustment.neutralization_delay_seconds - reductions.get(adjustment.driver_id, 0.0)
            ),
        )
        for adjustment in adjustments
    )


def apply_event_adjustments(
    transition: VehicleSimulationTransition,
    adjustments: tuple[SimulationEventLapAdjustment, ...],
) -> VehicleSimulationState:
    delays = {adjustment.driver_id: adjustment.total_seconds for adjustment in adjustments}

    configuration = transition.after.race.configuration

    for lap in transition.laps:
        validate_finite_number(
            "adjusted_lap_time",
            lap.total_time_seconds + delays[lap.driver_id],
            minimum=configuration.minimum_lap_time_seconds,
            maximum=configuration.maximum_lap_time_seconds,
        )

    drivers = tuple(
        replace(
            driver,
            elapsed_time_seconds=(driver.elapsed_time_seconds + delays.get(driver.driver_id, 0.0)),
        )
        for driver in transition.after.race.drivers
    )

    return replace(
        transition.after,
        race=replace(
            transition.after.race,
            drivers=drivers,
        ),
    )


@dataclass(frozen=True, slots=True)
class EventSimulationTransition:
    before: VehicleSimulationState
    event: SimulationRaceEvent
    prepared: VehicleSimulationState
    configuration: SimulationConditionConfig
    base_transition: VehicleSimulationTransition | None
    adjustments: tuple[SimulationEventLapAdjustment, ...]
    after: VehicleSimulationState
    weather_configuration: WeatherTyrePerformanceConfig | None = None

    def __post_init__(self) -> None:
        if self.weather_configuration is not None and not isinstance(
            self.weather_configuration, WeatherTyrePerformanceConfig
        ):
            raise RaceSimulationError("Invalid event weather configuration.")

        expected_prepared = prepare_event_state(
            self.before,
            self.event,
        )

        if self.prepared != expected_prepared:
            raise RaceSimulationError("Event preparation mismatch.")

        if self.base_transition is None:
            if not self.prepared.race.race_finished:
                raise RaceSimulationError("Missing active vehicle progression.")

            if self.adjustments:
                raise RaceSimulationError("Unexpected adjustments without vehicle laps.")

            expected_after = replace(
                self.prepared,
                race=replace(
                    self.prepared.race,
                    revision=self.before.race.revision + 1,
                ),
            )

        else:
            if self.base_transition.before != self.prepared:
                raise RaceSimulationError("Base vehicle transition origin mismatch.")

            expected_adjustments = calculate_event_adjustments(
                self.before,
                self.event,
                self.base_transition,
                self.configuration,
                self.weather_configuration,
            )

            if self.adjustments != expected_adjustments:
                raise RaceSimulationError("Event adjustment accounting mismatch.")

            expected_after = apply_event_adjustments(
                self.base_transition,
                self.adjustments,
            )

        if self.after != expected_after:
            raise RaceSimulationError("Event transition state mismatch.")

    @property
    def retired_driver_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                driver.driver_id
                for driver in self.after.race.drivers
                if (
                    driver.status == SimulationDriverStatus.RETIRED
                    and self.before.race.driver_for(driver.driver_id).status
                    == SimulationDriverStatus.RUNNING
                )
            )
        )

    @property
    def cancelled_stop_count(self) -> int:
        if not self.event.pit_lane_closed:
            return 0

        return sum(
            1
            for entry in self.before.entries
            if (
                self.before.race.driver_for(entry.vehicle.driver_id).status
                == SimulationDriverStatus.RUNNING
                and entry.vehicle.driver_id not in self.retired_driver_ids
            )
            for stop in entry.planned_stops
            if stop.pit_lap == self.event.race_lap
        )

    def fingerprint(self) -> str:
        payload: dict[str, object] = {
            "before": self.before.fingerprint(),
            "event": self.event.fingerprint(),
            "prepared": self.prepared.fingerprint(),
            "configuration": self.configuration.fingerprint(),
            "base_transition": (
                self.base_transition.fingerprint() if self.base_transition is not None else None
            ),
            "adjustments": [adjustment.payload() for adjustment in self.adjustments],
            "after": self.after.fingerprint(),
        }
        if self.weather_configuration is not None:
            payload["weather_configuration"] = self.weather_configuration.fingerprint()
        return degradation_fingerprint(payload)


@dataclass(frozen=True, slots=True)
class EventSimulationResult:
    initial_state: VehicleSimulationState
    schedule: SimulationEventSchedule
    transitions: tuple[EventSimulationTransition, ...]

    def __post_init__(self) -> None:
        previous = self.initial_state

        if self.schedule.scheduled_laps != previous.race.configuration.scheduled_laps:
            raise RaceSimulationError("Event schedule distance mismatch.")

        for transition in self.transitions:
            if transition.before != previous:
                raise RaceSimulationError("Discontinuous event simulation history.")

            if transition.event != self.schedule.event_for(transition.event.race_lap):
                raise RaceSimulationError("Transition event differs from schedule.")

            previous = transition.after

    @property
    def final_state(self) -> VehicleSimulationState:
        if not self.transitions:
            return self.initial_state

        return self.transitions[-1].after

    @property
    def race_finished(self) -> bool:
        return self.final_state.race.race_finished

    @property
    def deployment_authorized(self) -> bool:
        return False

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "initial_state": self.initial_state.fingerprint(),
                "schedule": self.schedule.fingerprint(),
                "transitions": [transition.fingerprint() for transition in self.transitions],
                "deployment_authorized": False,
            }
        )


class EventSimulationEngine:
    def __init__(
        self,
        vehicle_engine: VehicleSimulationEngine,
        configuration: SimulationConditionConfig | None = None,
    ) -> None:
        self.vehicle_engine = vehicle_engine

        self.configuration = configuration or SimulationConditionConfig()
        model = vehicle_engine.vehicle_model
        self.weather_configuration = (
            model.weather_configuration if isinstance(model, WeatherCapableVehicleModel) else None
        )

    def step(
        self,
        state: VehicleSimulationState,
        event: SimulationRaceEvent,
    ) -> EventSimulationTransition:
        prepared = prepare_event_state(
            state,
            event,
        )

        base_transition = None

        adjustments: tuple[SimulationEventLapAdjustment, ...] = ()

        if prepared.race.race_finished:
            after = replace(
                prepared,
                race=replace(
                    prepared.race,
                    revision=state.race.revision + 1,
                ),
            )

        else:
            base_transition = self.vehicle_engine.step(prepared)

            adjustments = calculate_event_adjustments(
                state,
                event,
                base_transition,
                self.configuration,
                self.weather_configuration,
            )

            after = apply_event_adjustments(
                base_transition,
                adjustments,
            )

        return EventSimulationTransition(
            before=state,
            event=event,
            prepared=prepared,
            configuration=self.configuration,
            base_transition=base_transition,
            adjustments=adjustments,
            after=after,
            weather_configuration=self.weather_configuration,
        )

    def run(
        self,
        initial_state: VehicleSimulationState,
        schedule: SimulationEventSchedule,
        *,
        maximum_steps: int | None = None,
    ) -> EventSimulationResult:
        if schedule.scheduled_laps != initial_state.race.configuration.scheduled_laps:
            raise RaceSimulationError("Event schedule distance mismatch.")

        limit = schedule.scheduled_laps if maximum_steps is None else maximum_steps

        if type(limit) is not int or limit < 0:
            raise RaceSimulationError("Invalid event simulation budget.")

        state = initial_state
        transitions = []

        for _ in range(limit):
            if state.race.race_finished:
                break

            race_lap = state.race.running_drivers[0].completed_laps + 1

            transition = self.step(
                state,
                schedule.event_for(race_lap),
            )

            transitions.append(transition)
            state = transition.after

        return EventSimulationResult(
            initial_state,
            schedule,
            tuple(transitions),
        )
