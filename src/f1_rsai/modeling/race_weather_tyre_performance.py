"""Assumption-based weather and tyre compatibility for race simulation."""

from dataclasses import dataclass

from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_simulation_events import SimulationWeather
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_finite_number,
)

WET_WEATHER_COMPOUNDS = frozenset(
    (
        TyreDegradationCompound.INTERMEDIATE,
        TyreDegradationCompound.WET,
    )
)

SIMULATION_TYRE_COMPOUNDS = frozenset(DRY_TYRE_COMPOUNDS) | WET_WEATHER_COMPOUNDS


@dataclass(frozen=True, slots=True)
class WeatherTyrePerformanceConfig:
    """Configurable, uncalibrated weather mismatch penalties."""

    slick_damp_penalty_seconds: float = 8.0
    slick_wet_penalty_seconds: float = 25.0

    intermediate_dry_penalty_seconds: float = 6.0
    intermediate_damp_penalty_seconds: float = 0.0
    intermediate_wet_penalty_seconds: float = 8.0

    wet_dry_penalty_seconds: float = 12.0
    wet_damp_penalty_seconds: float = 4.0
    wet_wet_penalty_seconds: float = 0.0

    intermediate_degradation_seconds_per_lap: float = 0.12
    wet_degradation_seconds_per_lap: float = 0.08

    minimum_switch_improvement_seconds: float = 2.0
    forecast_horizon_laps: int = 3

    def __post_init__(self) -> None:
        for value in (
            self.slick_damp_penalty_seconds,
            self.slick_wet_penalty_seconds,
            self.intermediate_dry_penalty_seconds,
            self.intermediate_damp_penalty_seconds,
            self.intermediate_wet_penalty_seconds,
            self.wet_dry_penalty_seconds,
            self.wet_damp_penalty_seconds,
            self.wet_wet_penalty_seconds,
            self.minimum_switch_improvement_seconds,
        ):
            validate_finite_number(
                "weather_tyre_penalty",
                value,
                minimum=0.0,
                maximum=120.0,
            )

        for value in (
            self.intermediate_degradation_seconds_per_lap,
            self.wet_degradation_seconds_per_lap,
        ):
            validate_finite_number(
                "wet_tyre_degradation_rate",
                value,
                minimum=0.0,
                maximum=5.0,
            )

        if (
            type(self.forecast_horizon_laps) is not int
            or not 1 <= self.forecast_horizon_laps <= 100
        ):
            raise RaceSimulationError("Invalid weather forecast horizon.")

    def penalty_for(
        self,
        compound: TyreDegradationCompound,
        weather: SimulationWeather,
    ) -> float:
        if not isinstance(weather, SimulationWeather):
            raise RaceSimulationError("Unsupported simulation weather.")

        if compound in DRY_TYRE_COMPOUNDS:
            return {
                SimulationWeather.DRY: 0.0,
                SimulationWeather.DAMP: (self.slick_damp_penalty_seconds),
                SimulationWeather.WET: (self.slick_wet_penalty_seconds),
            }[weather]

        if compound == TyreDegradationCompound.INTERMEDIATE:
            return {
                SimulationWeather.DRY: (self.intermediate_dry_penalty_seconds),
                SimulationWeather.DAMP: (self.intermediate_damp_penalty_seconds),
                SimulationWeather.WET: (self.intermediate_wet_penalty_seconds),
            }[weather]

        if compound == TyreDegradationCompound.WET:
            return {
                SimulationWeather.DRY: (self.wet_dry_penalty_seconds),
                SimulationWeather.DAMP: (self.wet_damp_penalty_seconds),
                SimulationWeather.WET: (self.wet_wet_penalty_seconds),
            }[weather]

        raise RaceSimulationError("Unsupported weather tyre compound.")

    def preferred_compounds(
        self,
        weather: SimulationWeather,
    ) -> tuple[TyreDegradationCompound, ...]:
        if not isinstance(weather, SimulationWeather):
            raise RaceSimulationError("Unsupported simulation weather.")

        return tuple(
            sorted(
                SIMULATION_TYRE_COMPOUNDS,
                key=lambda compound: (
                    self.penalty_for(compound, weather),
                    compound.value,
                ),
            )
        )

    def assumed_degradation(
        self,
        compound: TyreDegradationCompound,
        age_laps: int,
    ) -> float:
        if type(age_laps) is not int or age_laps < 0:
            raise RaceSimulationError("Invalid wet-weather tyre age.")

        if compound == TyreDegradationCompound.INTERMEDIATE:
            rate = self.intermediate_degradation_seconds_per_lap

        elif compound == TyreDegradationCompound.WET:
            rate = self.wet_degradation_seconds_per_lap

        else:
            raise RaceSimulationError(
                "Assumed wet degradation cannot replace " "the dry tyre degradation model."
            )

        return rate * age_laps

    @property
    def historically_calibrated(self) -> bool:
        return False

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "slick_damp_penalty_seconds": (self.slick_damp_penalty_seconds),
            "slick_wet_penalty_seconds": (self.slick_wet_penalty_seconds),
            "intermediate_dry_penalty_seconds": (self.intermediate_dry_penalty_seconds),
            "intermediate_damp_penalty_seconds": (self.intermediate_damp_penalty_seconds),
            "intermediate_wet_penalty_seconds": (self.intermediate_wet_penalty_seconds),
            "wet_dry_penalty_seconds": (self.wet_dry_penalty_seconds),
            "wet_damp_penalty_seconds": (self.wet_damp_penalty_seconds),
            "wet_wet_penalty_seconds": (self.wet_wet_penalty_seconds),
            "intermediate_degradation_seconds_per_lap": (
                self.intermediate_degradation_seconds_per_lap
            ),
            "wet_degradation_seconds_per_lap": (self.wet_degradation_seconds_per_lap),
            "minimum_switch_improvement_seconds": (self.minimum_switch_improvement_seconds),
            "forecast_horizon_laps": (self.forecast_horizon_laps),
            "performance_source": "assumed_weather_model",
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class WeatherTyreSwitchEstimate:
    """Estimate the benefit of changing compounds after a lap."""

    current_compound: TyreDegradationCompound
    replacement_compound: TyreDegradationCompound
    weather: SimulationWeather
    remaining_laps_after_stop: int
    pit_loss_seconds: float
    configuration: WeatherTyrePerformanceConfig

    def __post_init__(self) -> None:
        self.configuration.penalty_for(
            self.current_compound,
            self.weather,
        )

        self.configuration.penalty_for(
            self.replacement_compound,
            self.weather,
        )

        if type(self.remaining_laps_after_stop) is not int or self.remaining_laps_after_stop < 0:
            raise RaceSimulationError("Invalid remaining weather strategy distance.")

        validate_finite_number(
            "pit_loss_seconds",
            self.pit_loss_seconds,
            minimum=-180.0,
            maximum=180.0,
        )

    @property
    def evaluated_laps(self) -> int:
        return min(
            self.remaining_laps_after_stop,
            self.configuration.forecast_horizon_laps,
        )

    @property
    def current_penalty_seconds(self) -> float:
        return self.configuration.penalty_for(
            self.current_compound,
            self.weather,
        )

    @property
    def replacement_penalty_seconds(self) -> float:
        return self.configuration.penalty_for(
            self.replacement_compound,
            self.weather,
        )

    @property
    def gross_improvement_seconds(self) -> float:
        return (
            self.current_penalty_seconds - self.replacement_penalty_seconds
        ) * self.evaluated_laps

    @property
    def net_improvement_seconds(self) -> float:
        return self.gross_improvement_seconds - self.pit_loss_seconds

    @property
    def switch_recommended(self) -> bool:
        return (
            self.evaluated_laps > 0
            and self.current_compound != self.replacement_compound
            and self.replacement_penalty_seconds < self.current_penalty_seconds
            and self.net_improvement_seconds > 0.0
            and self.net_improvement_seconds
            >= self.configuration.minimum_switch_improvement_seconds
        )

    def payload(self) -> dict[str, object]:
        return {
            "current_compound": self.current_compound.value,
            "replacement_compound": (self.replacement_compound.value),
            "weather": self.weather.value,
            "remaining_laps_after_stop": (self.remaining_laps_after_stop),
            "evaluated_laps": self.evaluated_laps,
            "pit_loss_seconds": self.pit_loss_seconds,
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "gross_improvement_seconds": (self.gross_improvement_seconds),
            "net_improvement_seconds": (self.net_improvement_seconds),
            "switch_recommended": self.switch_recommended,
            "forecast_assumption": "persistent_current_weather",
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
