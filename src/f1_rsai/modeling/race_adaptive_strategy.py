"""Validated adaptive strategy decisions for simulated drivers."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum

from f1_rsai.modeling.pit_strategy_contract import PlannedPitStop
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
    require_identifier,
)
from f1_rsai.modeling.race_simulation_events import SimulationRaceEvent
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationState,
    stops_after_pit_closure,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_integer,
)


class SimulationStrategyStatus(StrEnum):
    RETAINED = "retained"
    REVISED = "revised"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class SimulationStrategyConfig:
    review_interval_laps: int = 1
    maximum_reviews: int = 10000
    review_on_neutralization: bool = True
    review_on_weather_change: bool = True

    def __post_init__(self) -> None:
        validate_integer(
            "review_interval_laps",
            self.review_interval_laps,
            minimum=1,
        )

        validate_integer(
            "maximum_reviews",
            self.maximum_reviews,
            minimum=1,
        )

        for value in (
            self.review_on_neutralization,
            self.review_on_weather_change,
        ):
            if type(value) is not bool:
                raise RaceSimulationError("Invalid strategy review flag.")

    def payload(self) -> dict[str, object]:
        return {
            "review_interval_laps": self.review_interval_laps,
            "maximum_reviews": self.maximum_reviews,
            "review_on_neutralization": (self.review_on_neutralization),
            "review_on_weather_change": (self.review_on_weather_change),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SimulationStrategyDecision:
    driver_id: str
    state_fingerprint: str
    event_fingerprint: str
    previous_stops: tuple[PlannedPitStop, ...]
    recommended_stops: tuple[PlannedPitStop, ...] | None
    reason: str
    forecast_fingerprint: str | None = None

    def __post_init__(self) -> None:
        require_identifier("driver_id", self.driver_id)

        validate_digest(
            "state_fingerprint",
            self.state_fingerprint,
        )

        validate_digest(
            "event_fingerprint",
            self.event_fingerprint,
        )

        require_identifier("reason", self.reason)

        if self.forecast_fingerprint is not None:
            validate_digest(
                "forecast_fingerprint",
                self.forecast_fingerprint,
            )

        schedules: tuple[tuple[PlannedPitStop, ...], ...] = (self.previous_stops,)

        if self.recommended_stops is not None:
            schedules += (self.recommended_stops,)

        for schedule in schedules:
            if not isinstance(schedule, tuple):
                raise RaceSimulationError("Strategy schedule must be immutable.")

            if any(not isinstance(stop, PlannedPitStop) for stop in schedule):
                raise RaceSimulationError("Invalid strategy stop.")

            laps = tuple(stop.pit_lap for stop in schedule)

            if laps != tuple(sorted(set(laps))):
                raise RaceSimulationError("Strategy stops must be chronological.")

    @property
    def status(self) -> SimulationStrategyStatus:
        if self.recommended_stops is None:
            return SimulationStrategyStatus.UNAVAILABLE

        if self.recommended_stops == self.previous_stops:
            return SimulationStrategyStatus.RETAINED

        return SimulationStrategyStatus.REVISED

    @property
    def strategy_changed(self) -> bool:
        return self.status == SimulationStrategyStatus.REVISED

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "state_fingerprint": self.state_fingerprint,
            "event_fingerprint": self.event_fingerprint,
            "previous_stops": [
                {
                    "pit_lap": stop.pit_lap,
                    "tyre_set_id": stop.tyre_set_id,
                }
                for stop in self.previous_stops
            ],
            "recommended_stops": (
                [
                    {
                        "pit_lap": stop.pit_lap,
                        "tyre_set_id": stop.tyre_set_id,
                    }
                    for stop in self.recommended_stops
                ]
                if self.recommended_stops is not None
                else None
            ),
            "reason": self.reason,
            "forecast_fingerprint": self.forecast_fingerprint,
            "status": self.status.value,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


SimulationStrategyProvider = Callable[
    [VehicleSimulationState, SimulationRaceEvent, str],
    SimulationStrategyDecision,
]


def validate_strategy_decision(
    state: VehicleSimulationState,
    event: SimulationRaceEvent,
    decision: SimulationStrategyDecision,
) -> None:
    if decision.state_fingerprint != state.fingerprint():
        raise RaceSimulationError("Strategy decision belongs to a stale state.")

    if decision.event_fingerprint != event.fingerprint():
        raise RaceSimulationError("Strategy decision belongs to another event.")

    driver = state.race.driver_for(decision.driver_id)
    entry = state.entry_for(decision.driver_id)

    if driver.status != SimulationDriverStatus.RUNNING:
        raise RaceSimulationError("Cannot revise an inactive driver's strategy.")

    if decision.previous_stops != entry.planned_stops:
        raise RaceSimulationError("Previous strategy does not match vehicle state.")

    if decision.recommended_stops is None:
        return

    for stop in decision.recommended_stops:
        if not (driver.completed_laps < stop.pit_lap < state.race.configuration.scheduled_laps):
            raise RaceSimulationError("Recommended stop outside remaining race.")

        if event.pit_lane_closed and stop.pit_lap == event.race_lap:
            raise RaceSimulationError("Recommended stop uses a closed pit lane.")

    replace(
        entry,
        planned_stops=decision.recommended_stops,
    )


def apply_strategy_decisions(
    state: VehicleSimulationState,
    event: SimulationRaceEvent,
    decisions: tuple[SimulationStrategyDecision, ...],
) -> VehicleSimulationState:
    identities = tuple(decision.driver_id for decision in decisions)

    if len(identities) != len(set(identities)):
        raise RaceSimulationError("Duplicate strategy decisions.")

    for decision in decisions:
        validate_strategy_decision(
            state,
            event,
            decision,
        )

    decision_map = {decision.driver_id: decision for decision in decisions}

    entries = []

    for entry in state.entries:
        selected_decision = decision_map.get(entry.vehicle.driver_id)

        if selected_decision is None or selected_decision.recommended_stops is None:
            entries.append(entry)

        else:
            entries.append(
                replace(
                    entry,
                    planned_stops=(selected_decision.recommended_stops),
                )
            )

    return replace(
        state,
        entries=tuple(entries),
    )


def retain_strategy(
    state: VehicleSimulationState,
    event: SimulationRaceEvent,
    driver_id: str,
) -> SimulationStrategyDecision:
    entry = state.entry_for(driver_id)

    stops = (
        stops_after_pit_closure(state, driver_id, event.race_lap)
        if event.pit_lane_closed
        else entry.planned_stops
    )

    return SimulationStrategyDecision(
        driver_id=driver_id,
        state_fingerprint=state.fingerprint(),
        event_fingerprint=event.fingerprint(),
        previous_stops=entry.planned_stops,
        recommended_stops=stops,
        reason="Retain available scheduled stops.",
    )
