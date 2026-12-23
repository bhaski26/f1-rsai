"""Deterministic synchronous lap progression for race simulation."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isclose

from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    RaceSimulationState,
    SimulationDriverState,
    SimulationDriverStatus,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)

SimulationLapTimeProvider = Callable[
    [RaceSimulationState, SimulationDriverState],
    float,
]


@dataclass(frozen=True, slots=True)
class SimulationLapOutcome:
    driver_id: str
    race_lap: int
    lap_time_seconds: float

    def __post_init__(self) -> None:
        if not self.driver_id:
            raise RaceSimulationError("Missing driver identity.")

        if type(self.race_lap) is not int or self.race_lap < 1:
            raise RaceSimulationError("Invalid simulation lap.")

        validate_finite_number(
            "lap_time_seconds",
            self.lap_time_seconds,
            minimum=0.001,
        )

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "race_lap": self.race_lap,
            "lap_time_seconds": self.lap_time_seconds,
        }


@dataclass(frozen=True, slots=True)
class SimulationTransition:
    before: RaceSimulationState
    after: RaceSimulationState
    outcomes: tuple[SimulationLapOutcome, ...]

    def __post_init__(self) -> None:
        if self.before.race_finished:
            raise RaceSimulationError("Cannot advance a completed race.")

        if self.before.configuration != self.after.configuration:
            raise RaceSimulationError("Simulation configuration changed.")

        if self.after.revision != self.before.revision + 1:
            raise RaceSimulationError("Invalid simulation revision.")

        if self.before.track_condition != self.after.track_condition:
            raise RaceSimulationError("Unexpected track condition change.")

        expected_ids = {driver.driver_id for driver in self.before.running_drivers}

        actual_ids = {outcome.driver_id for outcome in self.outcomes}

        if actual_ids != expected_ids:
            raise RaceSimulationError("Incomplete driver outcomes.")

        if len(actual_ids) != len(self.outcomes):
            raise RaceSimulationError("Duplicate driver outcomes.")

        if {driver.driver_id for driver in self.before.drivers} != {
            driver.driver_id for driver in self.after.drivers
        }:
            raise RaceSimulationError("Driver field changed.")

        outcome_map = {outcome.driver_id: outcome for outcome in self.outcomes}

        configuration = self.before.configuration

        for previous in self.before.drivers:
            current = self.after.driver_for(previous.driver_id)

            if previous.status != SimulationDriverStatus.RUNNING:
                if current != previous:
                    raise RaceSimulationError("Inactive driver state changed.")

                continue

            outcome = outcome_map[previous.driver_id]

            validate_finite_number(
                "lap_time_seconds",
                outcome.lap_time_seconds,
                minimum=configuration.minimum_lap_time_seconds,
                maximum=configuration.maximum_lap_time_seconds,
            )

            if outcome.race_lap != previous.completed_laps + 1:
                raise RaceSimulationError("Unexpected outcome lap.")

            expected_status = (
                SimulationDriverStatus.FINISHED
                if outcome.race_lap == configuration.scheduled_laps
                else SimulationDriverStatus.RUNNING
            )

            if current.grid_position != previous.grid_position:
                raise RaceSimulationError("Grid position changed.")

            if current.completed_laps != outcome.race_lap:
                raise RaceSimulationError("Lap progression mismatch.")

            if current.status != expected_status:
                raise RaceSimulationError("Driver status mismatch.")

            if not isclose(
                current.elapsed_time_seconds,
                previous.elapsed_time_seconds + outcome.lap_time_seconds,
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise RaceSimulationError("Elapsed time accounting mismatch.")

    def payload(self) -> dict[str, object]:
        return {
            "before": self.before.fingerprint(),
            "after": self.after.fingerprint(),
            "outcomes": [
                outcome.payload()
                for outcome in sorted(
                    self.outcomes,
                    key=lambda item: item.driver_id,
                )
            ],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class RaceSimulationResult:
    initial_state: RaceSimulationState
    transitions: tuple[SimulationTransition, ...]

    def __post_init__(self) -> None:
        previous = self.initial_state

        for transition in self.transitions:
            if transition.before != previous:
                raise RaceSimulationError("Simulation history is discontinuous.")

            previous = transition.after

    @property
    def final_state(self) -> RaceSimulationState:
        if not self.transitions:
            return self.initial_state

        return self.transitions[-1].after

    @property
    def race_finished(self) -> bool:
        return self.final_state.race_finished

    @property
    def winner(self) -> SimulationDriverState | None:
        if not self.race_finished:
            return None

        return next(
            (
                driver
                for driver in self.final_state.classification
                if driver.status == SimulationDriverStatus.FINISHED
            ),
            None,
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "initial_state": self.initial_state.fingerprint(),
            "transitions": [transition.fingerprint() for transition in self.transitions],
            "final_state": self.final_state.fingerprint(),
            "race_finished": self.race_finished,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class RaceSimulationEngine:
    """Advance all active drivers using one shared pre-lap snapshot."""

    def __init__(
        self,
        lap_time_provider: SimulationLapTimeProvider,
    ) -> None:
        if not callable(lap_time_provider):
            raise RaceSimulationError("Invalid lap time provider.")

        self.lap_time_provider = lap_time_provider

    def step(
        self,
        state: RaceSimulationState,
    ) -> SimulationTransition:
        if state.race_finished:
            raise RaceSimulationError("Race is already finished.")

        configuration = state.configuration

        outcomes = []
        drivers = []

        for driver in sorted(
            state.drivers,
            key=lambda item: item.driver_id,
        ):
            if driver.status != SimulationDriverStatus.RUNNING:
                drivers.append(driver)
                continue

            lap_time = self.lap_time_provider(state, driver)

            validate_finite_number(
                "lap_time_seconds",
                lap_time,
                minimum=configuration.minimum_lap_time_seconds,
                maximum=configuration.maximum_lap_time_seconds,
            )

            completed_laps = driver.completed_laps + 1

            status = (
                SimulationDriverStatus.FINISHED
                if completed_laps == configuration.scheduled_laps
                else SimulationDriverStatus.RUNNING
            )

            outcomes.append(
                SimulationLapOutcome(
                    driver.driver_id,
                    completed_laps,
                    lap_time,
                )
            )

            drivers.append(
                replace(
                    driver,
                    completed_laps=completed_laps,
                    elapsed_time_seconds=(driver.elapsed_time_seconds + lap_time),
                    status=status,
                )
            )

        after = replace(
            state,
            drivers=tuple(drivers),
            revision=state.revision + 1,
        )

        return SimulationTransition(
            before=state,
            after=after,
            outcomes=tuple(outcomes),
        )

    def run(
        self,
        initial_state: RaceSimulationState,
        *,
        maximum_steps: int | None = None,
    ) -> RaceSimulationResult:
        limit = (
            initial_state.configuration.scheduled_laps if maximum_steps is None else maximum_steps
        )

        if type(limit) is not int or limit < 0:
            raise RaceSimulationError("Invalid simulation step budget.")

        state = initial_state
        transitions = []

        for _ in range(limit):
            if state.race_finished:
                break

            transition = self.step(state)

            transitions.append(transition)
            state = transition.after

        return RaceSimulationResult(
            initial_state,
            tuple(transitions),
        )
