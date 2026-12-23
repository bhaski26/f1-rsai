"""Immutable contracts for deterministic multi-driver race simulation."""

from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)

RACE_SIMULATION_VERSION = "1.0.0"


class RaceSimulationError(TyreDegradationError):
    """Invalid simulation configuration or state."""


class SimulationDriverStatus(StrEnum):
    RUNNING = "running"
    FINISHED = "finished"
    RETIRED = "retired"


def require_identifier(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise RaceSimulationError(f"{name} must be a string.")

    if not value or value != value.strip():
        raise RaceSimulationError(f"Invalid {name}.")


@dataclass(frozen=True, slots=True)
class RaceSimulationConfig:
    circuit_id: str
    scheduled_laps: int
    maximum_drivers: int = 24
    minimum_lap_time_seconds: float = 20.0
    maximum_lap_time_seconds: float = 600.0
    random_seed: int = 42
    allow_lapped_finishes: bool = False

    def __post_init__(self) -> None:
        require_identifier("circuit_id", self.circuit_id)

        if type(self.allow_lapped_finishes) is not bool:
            raise RaceSimulationError("Invalid lapped-finish configuration.")

        validate_integer(
            "scheduled_laps",
            self.scheduled_laps,
            minimum=1,
        )

        validate_integer(
            "maximum_drivers",
            self.maximum_drivers,
            minimum=1,
        )

        validate_integer(
            "random_seed",
            self.random_seed,
        )

        validate_finite_number(
            "minimum_lap_time_seconds",
            self.minimum_lap_time_seconds,
            minimum=0.001,
        )

        validate_finite_number(
            "maximum_lap_time_seconds",
            self.maximum_lap_time_seconds,
            minimum=self.minimum_lap_time_seconds,
        )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "version": RACE_SIMULATION_VERSION,
            "circuit_id": self.circuit_id,
            "scheduled_laps": self.scheduled_laps,
            "maximum_drivers": self.maximum_drivers,
            "minimum_lap_time_seconds": self.minimum_lap_time_seconds,
            "maximum_lap_time_seconds": self.maximum_lap_time_seconds,
            "random_seed": self.random_seed,
        }

        if self.allow_lapped_finishes:
            payload["allow_lapped_finishes"] = True

        return payload

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SimulationDriverState:
    driver_id: str
    grid_position: int
    completed_laps: int = 0
    elapsed_time_seconds: float = 0.0
    status: SimulationDriverStatus = SimulationDriverStatus.RUNNING

    def __post_init__(self) -> None:
        require_identifier("driver_id", self.driver_id)

        validate_integer(
            "grid_position",
            self.grid_position,
            minimum=1,
        )

        validate_integer(
            "completed_laps",
            self.completed_laps,
        )

        validate_finite_number(
            "elapsed_time_seconds",
            self.elapsed_time_seconds,
            minimum=0.0,
        )

        if not isinstance(self.status, SimulationDriverStatus):
            raise RaceSimulationError("Invalid driver status.")

        if self.completed_laps > 0 and self.elapsed_time_seconds <= 0.0:
            raise RaceSimulationError("Completed laps require positive elapsed time.")

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "grid_position": self.grid_position,
            "completed_laps": self.completed_laps,
            "elapsed_time_seconds": self.elapsed_time_seconds,
            "status": self.status.value,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class RaceSimulationState:
    configuration: RaceSimulationConfig
    drivers: tuple[SimulationDriverState, ...]
    revision: int = 0
    track_condition: PitTrackCondition = PitTrackCondition.GREEN

    def __post_init__(self) -> None:
        validate_integer("revision", self.revision)

        if not isinstance(self.drivers, tuple) or not self.drivers:
            raise RaceSimulationError("A nonempty immutable driver field is required.")

        if len(self.drivers) > self.configuration.maximum_drivers:
            raise RaceSimulationError("Driver field exceeds capacity.")

        if not isinstance(self.track_condition, PitTrackCondition):
            raise RaceSimulationError("Invalid track condition.")

        identities = set()
        grid_positions = set()

        for driver in self.drivers:
            if not isinstance(driver, SimulationDriverState):
                raise RaceSimulationError("Invalid driver state.")

            if driver.driver_id in identities:
                raise RaceSimulationError("Duplicate driver identity.")

            if driver.grid_position in grid_positions:
                raise RaceSimulationError("Duplicate grid position.")

            identities.add(driver.driver_id)
            grid_positions.add(driver.grid_position)

            if driver.completed_laps > self.configuration.scheduled_laps:
                raise RaceSimulationError("Driver exceeds race distance.")

            finished = driver.completed_laps == self.configuration.scheduled_laps

            early_finish = (
                self.configuration.allow_lapped_finishes
                and driver.status == SimulationDriverStatus.FINISHED
                and 0 < driver.completed_laps < self.configuration.scheduled_laps
            )

            if not early_finish and finished != (driver.status == SimulationDriverStatus.FINISHED):
                raise RaceSimulationError("Driver finish status conflicts with race distance.")

        short_finishers = tuple(
            driver
            for driver in self.drivers
            if driver.status == SimulationDriverStatus.FINISHED
            and driver.completed_laps < self.configuration.scheduled_laps
        )

        if short_finishers:
            full_finishers = tuple(
                driver
                for driver in self.drivers
                if driver.status == SimulationDriverStatus.FINISHED
                and driver.completed_laps == self.configuration.scheduled_laps
            )

            if not full_finishers:
                raise RaceSimulationError("Lapped finish requires a full-distance winner.")

            winning_time = min(driver.elapsed_time_seconds for driver in full_finishers)

            if any(driver.elapsed_time_seconds < winning_time for driver in short_finishers):
                raise RaceSimulationError("Lapped finish precedes the winner.")

    @property
    def race_finished(self) -> bool:
        return all(driver.status != SimulationDriverStatus.RUNNING for driver in self.drivers)

    @property
    def running_drivers(self) -> tuple[SimulationDriverState, ...]:
        return tuple(
            driver for driver in self.drivers if driver.status == SimulationDriverStatus.RUNNING
        )

    @property
    def classification(self) -> tuple[SimulationDriverState, ...]:
        return tuple(
            sorted(
                self.drivers,
                key=lambda driver: (
                    -driver.completed_laps,
                    driver.status == SimulationDriverStatus.RETIRED,
                    driver.elapsed_time_seconds,
                    driver.grid_position,
                    driver.driver_id,
                ),
            )
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def driver_for(self, driver_id: str) -> SimulationDriverState:
        for driver in self.drivers:
            if driver.driver_id == driver_id:
                return driver

        raise RaceSimulationError(f"Unknown driver: {driver_id}")

    def payload(self) -> dict[str, object]:
        return {
            "configuration": self.configuration.fingerprint(),
            "drivers": [
                driver.payload()
                for driver in sorted(
                    self.drivers,
                    key=lambda item: item.driver_id,
                )
            ],
            "revision": self.revision,
            "track_condition": self.track_condition.value,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
