"""Validated contracts for remaining-race time forecasting."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
    validate_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)

PIT_RACE_TIME_VERSION = "1.0.0"


class PitRaceTimeError(PitStrategyError):
    """Invalid or unsupported race-time forecast."""


@dataclass(frozen=True, slots=True)
class PitRaceTimeConfig:
    """Numerical domain and context assumptions for race forecasting."""

    minimum_lap_time_seconds: float = 30.0
    maximum_lap_time_seconds: float = 300.0
    maximum_absolute_tyre_change_seconds: float = 30.0
    maximum_absolute_context_change_seconds: float = 15.0

    fuel_burn_kg_per_lap: float = 1.8
    fuel_sensitivity_seconds_per_kg: float = 0.035
    track_evolution_seconds_per_lap: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            (
                "minimum_lap_time_seconds",
                self.minimum_lap_time_seconds,
            ),
            (
                "maximum_lap_time_seconds",
                self.maximum_lap_time_seconds,
            ),
            (
                "maximum_absolute_tyre_change_seconds",
                self.maximum_absolute_tyre_change_seconds,
            ),
            (
                "maximum_absolute_context_change_seconds",
                self.maximum_absolute_context_change_seconds,
            ),
        ):
            validate_finite_number(name, value, minimum=0.0)

            if value <= 0.0:
                raise PitRaceTimeError(f"{name} must be positive.")

        if self.minimum_lap_time_seconds >= self.maximum_lap_time_seconds:
            raise PitRaceTimeError("Invalid lap-time domain.")

        validate_finite_number(
            "fuel_burn_kg_per_lap",
            self.fuel_burn_kg_per_lap,
            minimum=0.0,
        )

        validate_finite_number(
            "fuel_sensitivity_seconds_per_kg",
            self.fuel_sensitivity_seconds_per_kg,
            minimum=0.0,
        )

        validate_finite_number(
            "track_evolution_seconds_per_lap",
            self.track_evolution_seconds_per_lap,
        )

    @property
    def fuel_effect_seconds_per_lap(self) -> float:
        return self.fuel_burn_kg_per_lap * self.fuel_sensitivity_seconds_per_kg

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_RACE_TIME_VERSION,
            "minimum_lap_time_seconds": self.minimum_lap_time_seconds,
            "maximum_lap_time_seconds": self.maximum_lap_time_seconds,
            "maximum_absolute_tyre_change_seconds": (self.maximum_absolute_tyre_change_seconds),
            "maximum_absolute_context_change_seconds": (
                self.maximum_absolute_context_change_seconds
            ),
            "fuel_burn_kg_per_lap": self.fuel_burn_kg_per_lap,
            "fuel_sensitivity_seconds_per_kg": (self.fuel_sensitivity_seconds_per_kg),
            "track_evolution_seconds_per_lap": (self.track_evolution_seconds_per_lap),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitPaceAnchor:
    """Known clean-air pace at an explicit race and tyre state."""

    driver_id: str
    circuit_id: str
    race_lap: int
    lap_time_seconds: float
    tyre_age_laps: int

    def __post_init__(self) -> None:
        validate_identifier("driver_id", self.driver_id)
        validate_identifier("circuit_id", self.circuit_id)

        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        validate_integer(
            "tyre_age_laps",
            self.tyre_age_laps,
            minimum=1,
        )

        validate_finite_number(
            "lap_time_seconds",
            self.lap_time_seconds,
            minimum=0.0,
        )

        if self.lap_time_seconds <= 0.0:
            raise PitRaceTimeError("Anchor pace must be positive.")

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "circuit_id": self.circuit_id,
            "race_lap": self.race_lap,
            "lap_time_seconds": self.lap_time_seconds,
            "tyre_age_laps": self.tyre_age_laps,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
