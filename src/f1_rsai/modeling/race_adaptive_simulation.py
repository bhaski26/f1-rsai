"""Adaptive multi-driver race simulation with strategy decision history."""

from dataclasses import dataclass

from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyConfig,
    SimulationStrategyDecision,
    SimulationStrategyProvider,
    apply_strategy_decisions,
)
from f1_rsai.modeling.race_event_simulation import (
    EventSimulationEngine,
    EventSimulationTransition,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventSchedule,
    SimulationRaceEvent,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)


def strategy_review_required(
    state: VehicleSimulationState,
    event: SimulationRaceEvent,
    previous_event: SimulationRaceEvent | None,
    configuration: SimulationStrategyConfig,
) -> bool:
    if event.pit_lane_closed:
        return True

    if (event.race_lap - 1) % configuration.review_interval_laps == 0:
        return True

    if configuration.review_on_neutralization and event.condition != state.race.track_condition:
        return True

    return bool(
        configuration.review_on_weather_change
        and previous_event is not None
        and previous_event.weather != event.weather
    )


@dataclass(frozen=True, slots=True)
class AdaptiveSimulationTransition:
    before: VehicleSimulationState
    event: SimulationRaceEvent
    decisions: tuple[SimulationStrategyDecision, ...]
    revised_state: VehicleSimulationState
    event_transition: EventSimulationTransition

    def __post_init__(self) -> None:
        expected = apply_strategy_decisions(
            self.before,
            self.event,
            self.decisions,
        )

        if self.revised_state != expected:
            raise RaceSimulationError("Adaptive strategy revision mismatch.")

        if self.event_transition.before != self.revised_state:
            raise RaceSimulationError("Adaptive event transition origin mismatch.")

        if self.event_transition.event != self.event:
            raise RaceSimulationError("Adaptive event identity mismatch.")

    @property
    def after(self) -> VehicleSimulationState:
        return self.event_transition.after

    @property
    def strategy_change_count(self) -> int:
        return sum(decision.strategy_changed for decision in self.decisions)

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "before": self.before.fingerprint(),
                "event": self.event.fingerprint(),
                "decisions": [decision.fingerprint() for decision in self.decisions],
                "revised_state": (self.revised_state.fingerprint()),
                "event_transition": (self.event_transition.fingerprint()),
            }
        )


@dataclass(frozen=True, slots=True)
class AdaptiveSimulationResult:
    initial_state: VehicleSimulationState
    schedule: SimulationEventSchedule
    configuration: SimulationStrategyConfig
    transitions: tuple[AdaptiveSimulationTransition, ...]

    def __post_init__(self) -> None:
        previous = self.initial_state

        if self.schedule.scheduled_laps != previous.race.configuration.scheduled_laps:
            raise RaceSimulationError("Adaptive schedule distance mismatch.")

        for transition in self.transitions:
            if transition.before != previous:
                raise RaceSimulationError("Discontinuous adaptive simulation history.")

            if transition.event != self.schedule.event_for(transition.event.race_lap):
                raise RaceSimulationError("Adaptive transition event mismatch.")

            previous = transition.after

        if self.review_count > self.configuration.maximum_reviews:
            raise RaceSimulationError("Adaptive strategy review budget exceeded.")

    @property
    def final_state(self) -> VehicleSimulationState:
        if not self.transitions:
            return self.initial_state

        return self.transitions[-1].after

    @property
    def race_finished(self) -> bool:
        return self.final_state.race.race_finished

    @property
    def review_count(self) -> int:
        return sum(len(transition.decisions) for transition in self.transitions)

    @property
    def strategy_change_count(self) -> int:
        return sum(transition.strategy_change_count for transition in self.transitions)

    @property
    def executed_stop_count(self) -> int:
        return sum(len(entry.executed_stops) for entry in self.final_state.entries) - sum(
            len(entry.executed_stops) for entry in self.initial_state.entries
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "initial_state": (self.initial_state.fingerprint()),
                "schedule": self.schedule.fingerprint(),
                "configuration": (self.configuration.fingerprint()),
                "transitions": [transition.fingerprint() for transition in self.transitions],
                "deployment_authorized": False,
            }
        )


class AdaptiveSimulationEngine:
    def __init__(
        self,
        event_engine: EventSimulationEngine,
        strategy_provider: SimulationStrategyProvider,
        configuration: SimulationStrategyConfig | None = None,
    ) -> None:
        if not callable(strategy_provider):
            raise RaceSimulationError("Invalid adaptive strategy provider.")

        self.event_engine = event_engine
        self.strategy_provider = strategy_provider

        self.configuration = configuration or SimulationStrategyConfig()

    def step(
        self,
        state: VehicleSimulationState,
        event: SimulationRaceEvent,
        *,
        review: bool = True,
        remaining_reviews: int | None = None,
    ) -> AdaptiveSimulationTransition:
        if state.race.race_finished:
            raise RaceSimulationError("Cannot review a completed race.")

        if any(
            driver.completed_laps + 1 != event.race_lap for driver in state.race.running_drivers
        ):
            raise RaceSimulationError("Invalid adaptive event lap boundary.")

        budget = (
            self.configuration.maximum_reviews if remaining_reviews is None else remaining_reviews
        )

        if type(budget) is not int or budget < 0:
            raise RaceSimulationError("Invalid remaining strategy review budget.")

        drivers = tuple(
            sorted(
                (
                    driver
                    for driver in state.race.running_drivers
                    if not any(
                        incident.driver_id == driver.driver_id and incident.retirement
                        for incident in event.incidents
                    )
                ),
                key=lambda item: item.driver_id,
            )
        )

        decisions = []

        if review:
            if len(drivers) > budget:
                raise RaceSimulationError("Adaptive strategy review budget exceeded.")

            for driver in drivers:
                decision = self.strategy_provider(
                    state,
                    event,
                    driver.driver_id,
                )

                if decision.driver_id != driver.driver_id:
                    raise RaceSimulationError("Strategy provider returned wrong driver.")

                decisions.append(decision)

        revised = apply_strategy_decisions(
            state,
            event,
            tuple(decisions),
        )

        event_transition = self.event_engine.step(
            revised,
            event,
        )

        return AdaptiveSimulationTransition(
            before=state,
            event=event,
            decisions=tuple(decisions),
            revised_state=revised,
            event_transition=event_transition,
        )

    def run(
        self,
        initial_state: VehicleSimulationState,
        schedule: SimulationEventSchedule,
        *,
        maximum_steps: int | None = None,
    ) -> AdaptiveSimulationResult:
        if schedule.scheduled_laps != initial_state.race.configuration.scheduled_laps:
            raise RaceSimulationError("Adaptive schedule distance mismatch.")

        limit = schedule.scheduled_laps if maximum_steps is None else maximum_steps

        if type(limit) is not int or limit < 0:
            raise RaceSimulationError("Invalid adaptive simulation step budget.")

        state = initial_state
        transitions = []
        review_count = 0

        previous_event: SimulationRaceEvent | None = None

        for _ in range(limit):
            if state.race.race_finished:
                break

            race_lap = state.race.running_drivers[0].completed_laps + 1

            event = schedule.event_for(race_lap)

            review = strategy_review_required(
                state,
                event,
                previous_event,
                self.configuration,
            )

            transition = self.step(
                state,
                event,
                review=review,
                remaining_reviews=(self.configuration.maximum_reviews - review_count),
            )

            review_count += len(transition.decisions)

            transitions.append(transition)

            state = transition.after
            previous_event = event

        return AdaptiveSimulationResult(
            initial_state,
            schedule,
            self.configuration,
            tuple(transitions),
        )
