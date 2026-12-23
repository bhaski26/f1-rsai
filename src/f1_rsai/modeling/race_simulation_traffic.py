"""Shared-field traffic exposure and simultaneous pace adjustments."""

from dataclasses import dataclass

from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    RaceSimulationState,
    SimulationDriverStatus,
    require_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class SimulationTrafficConfig:
    following_threshold_seconds: float = 2.0
    maximum_following_loss_seconds: float = 0.8

    def __post_init__(self) -> None:
        validate_finite_number(
            "following_threshold_seconds",
            self.following_threshold_seconds,
            minimum=0.001,
        )

        validate_finite_number(
            "maximum_following_loss_seconds",
            self.maximum_following_loss_seconds,
            minimum=0.0,
            maximum=30.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "following_threshold_seconds": (self.following_threshold_seconds),
            "maximum_following_loss_seconds": (self.maximum_following_loss_seconds),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SimulationTrafficExposure:
    driver_id: str
    ahead_driver_id: str | None
    gap_seconds: float | None
    loss_seconds: float

    def __post_init__(self) -> None:
        require_identifier("driver_id", self.driver_id)

        validate_finite_number(
            "loss_seconds",
            self.loss_seconds,
            minimum=0.0,
        )

        if self.ahead_driver_id is None:
            if self.gap_seconds is not None or self.loss_seconds != 0.0:
                raise RaceSimulationError("Clean air cannot contain following losses.")

            return

        require_identifier(
            "ahead_driver_id",
            self.ahead_driver_id,
        )

        if self.ahead_driver_id == self.driver_id:
            raise RaceSimulationError("Driver cannot follow itself.")

        if self.gap_seconds is None:
            raise RaceSimulationError("Missing traffic gap.")

        validate_finite_number(
            "gap_seconds",
            self.gap_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "ahead_driver_id": self.ahead_driver_id,
            "gap_seconds": self.gap_seconds,
            "loss_seconds": self.loss_seconds,
        }


def calculate_traffic_exposures(
    state: RaceSimulationState,
    configuration: SimulationTrafficConfig,
) -> tuple[SimulationTrafficExposure, ...]:
    running = tuple(
        driver for driver in state.classification if driver.status == SimulationDriverStatus.RUNNING
    )

    exposures = []

    for index, driver in enumerate(running):
        ahead = running[index - 1] if index > 0 else None

        if (
            ahead is None
            or ahead.completed_laps != driver.completed_laps
            or driver.completed_laps == 0
        ):
            exposures.append(
                SimulationTrafficExposure(
                    driver.driver_id,
                    None,
                    None,
                    0.0,
                )
            )

            continue

        gap = driver.elapsed_time_seconds - ahead.elapsed_time_seconds

        fraction = max(
            0.0,
            1.0 - gap / configuration.following_threshold_seconds,
        )

        loss = fraction * configuration.maximum_following_loss_seconds

        exposures.append(
            SimulationTrafficExposure(
                driver.driver_id,
                ahead.driver_id,
                gap,
                loss,
            )
        )

    return tuple(
        sorted(
            exposures,
            key=lambda item: item.driver_id,
        )
    )


@dataclass(frozen=True, slots=True)
class SimulationTrafficResult:
    state: RaceSimulationState
    configuration: SimulationTrafficConfig
    exposures: tuple[SimulationTrafficExposure, ...]

    def __post_init__(self) -> None:
        expected = calculate_traffic_exposures(
            self.state,
            self.configuration,
        )

        if self.exposures != expected:
            raise RaceSimulationError("Traffic exposure accounting mismatch.")

    def exposure_for(
        self,
        driver_id: str,
    ) -> SimulationTrafficExposure:
        for exposure in self.exposures:
            if exposure.driver_id == driver_id:
                return exposure

        raise RaceSimulationError("Driver has no active traffic exposure.")

    def payload(self) -> dict[str, object]:
        return {
            "state": self.state.fingerprint(),
            "configuration": self.configuration.fingerprint(),
            "exposures": [exposure.payload() for exposure in self.exposures],
            "lapped_traffic_modeled": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class SimulationTrafficModel:
    def __init__(
        self,
        configuration: SimulationTrafficConfig | None = None,
    ) -> None:
        self.configuration = configuration or SimulationTrafficConfig()

    def evaluate(
        self,
        state: RaceSimulationState,
    ) -> SimulationTrafficResult:
        return SimulationTrafficResult(
            state,
            self.configuration,
            calculate_traffic_exposures(
                state,
                self.configuration,
            ),
        )
