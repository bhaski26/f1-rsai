"""Approximate physical-track exposure from asynchronous lap trajectories."""

from dataclasses import dataclass

from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    require_identifier,
)
from f1_rsai.modeling.race_simulation_traffic import SimulationTrafficConfig
from f1_rsai.modeling.tyre_degradation_contract import (
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class TimedTrackSample:
    driver_id: str
    completed_laps: int
    start_seconds: float
    finish_seconds: float

    def __post_init__(self) -> None:
        require_identifier("driver_id", self.driver_id)

        validate_integer(
            "completed_laps",
            self.completed_laps,
        )

        validate_finite_number(
            "start_seconds",
            self.start_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "finish_seconds",
            self.finish_seconds,
            minimum=0.0,
        )

        if self.finish_seconds <= self.start_seconds:
            raise RaceSimulationError("Trajectory requires a positive duration.")

    def fraction_at(self, clock_seconds: float) -> float | None:
        if not self.start_seconds <= clock_seconds < self.finish_seconds:
            return None

        return (clock_seconds - self.start_seconds) / (self.finish_seconds - self.start_seconds)


@dataclass(frozen=True, slots=True)
class TimedTrafficExposure:
    driver_id: str
    ahead_driver_id: str | None = None
    gap_seconds: float | None = None
    lap_difference: int = 0
    loss_seconds: float = 0.0

    def __post_init__(self) -> None:
        require_identifier("driver_id", self.driver_id)

        validate_finite_number(
            "loss_seconds",
            self.loss_seconds,
            minimum=0.0,
        )

        if type(self.lap_difference) is not int:
            raise RaceSimulationError("Traffic lap difference must be an integer.")

        if self.ahead_driver_id is None:
            if self.gap_seconds is not None or self.lap_difference or self.loss_seconds:
                raise RaceSimulationError("Clean air cannot contain traffic losses.")

            return

        require_identifier("ahead_driver_id", self.ahead_driver_id)

        if self.ahead_driver_id == self.driver_id or self.gap_seconds is None:
            raise RaceSimulationError("Invalid timed traffic identity or gap.")

        validate_finite_number(
            "gap_seconds",
            self.gap_seconds,
            minimum=0.0,
        )

    @property
    def lapped_encounter(self) -> bool:
        return self.ahead_driver_id is not None and self.lap_difference != 0

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "ahead_driver_id": self.ahead_driver_id,
            "gap_seconds": self.gap_seconds,
            "lap_difference": self.lap_difference,
            "loss_seconds": self.loss_seconds,
            "lapped_encounter": self.lapped_encounter,
        }


def timed_traffic_exposure(
    driver_id: str,
    completed_laps: int,
    start_seconds: float,
    reference_lap_seconds: float,
    samples: tuple[TimedTrackSample, ...],
    configuration: SimulationTrafficConfig,
) -> TimedTrafficExposure:
    """Find the closest car ahead of the start/finish line, regardless of race order.

    In-flight lap fractions approximate physical position; sector-level timing
    and blue-flag compliance are not assumed to be historically calibrated.
    """

    require_identifier("driver_id", driver_id)

    validate_integer(
        "completed_laps",
        completed_laps,
    )

    validate_finite_number(
        "start_seconds",
        start_seconds,
        minimum=0.0,
    )

    validate_finite_number(
        "reference_lap_seconds",
        reference_lap_seconds,
        minimum=0.001,
    )

    identities = tuple(sample.driver_id for sample in samples)

    if len(identities) != len(set(identities)):
        raise RaceSimulationError("Duplicate timed traffic trajectory.")

    candidates: list[tuple[float, str, int]] = []

    for sample in samples:
        if sample.driver_id == driver_id:
            continue

        fraction = sample.fraction_at(start_seconds)

        if fraction is None or fraction <= 0.0:
            continue

        gap = fraction * reference_lap_seconds

        candidates.append(
            (
                gap,
                sample.driver_id,
                sample.completed_laps - completed_laps,
            )
        )

    if not candidates:
        return TimedTrafficExposure(driver_id)

    gap, ahead_id, lap_difference = min(candidates)

    fraction = max(
        0.0,
        1.0 - gap / configuration.following_threshold_seconds,
    )

    return TimedTrafficExposure(
        driver_id=driver_id,
        ahead_driver_id=ahead_id,
        gap_seconds=gap,
        lap_difference=lap_difference,
        loss_seconds=fraction * configuration.maximum_following_loss_seconds,
    )
