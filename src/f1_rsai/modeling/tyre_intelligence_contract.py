"""Contracts for unified tyre intelligence and competitive-life forecasting."""

from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.modeling.tyre_cliff_contract import TyreCliffPoint
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)
from f1_rsai.modeling.tyre_life_contract import TyreLifeConfig

TYRE_INTELLIGENCE_VERSION = 1


class TyreIntelligenceLimit(StrEnum):
    ADDITIONAL_DEGRADATION = "additional_degradation"
    TOTAL_DEGRADATION = "total_degradation"
    MARGINAL_DEGRADATION = "marginal_degradation"
    FORECAST_HORIZON = "forecast_horizon"
    RACE_DISTANCE = "race_distance"
    MODEL_DOMAIN = "model_domain"
    MAXIMUM_TYRE_AGE = "maximum_tyre_age"


@dataclass(frozen=True, slots=True)
class TyreIntelligenceRequest:
    compound: TyreDegradationCompound
    driver_id: str
    circuit_id: str
    current_age_laps: int
    reference_age_laps: int
    remaining_race_laps: int
    history: tuple[TyreCliffPoint, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.compound, TyreDegradationCompound)
            or self.compound not in DRY_TYRE_COMPOUNDS
        ):
            raise TyreDegradationError("Unified intelligence requires a dry tyre compound.")

        for name, value in (
            ("driver_id", self.driver_id),
            ("circuit_id", self.circuit_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise TyreDegradationError(f"{name} must be a nonempty string.")

        validate_integer(
            "current_age_laps",
            self.current_age_laps,
            minimum=1,
        )

        validate_integer(
            "reference_age_laps",
            self.reference_age_laps,
            minimum=1,
        )

        validate_integer(
            "remaining_race_laps",
            self.remaining_race_laps,
            minimum=0,
        )

        if self.reference_age_laps > self.current_age_laps:
            raise TyreDegradationError("Reference age exceeds current tyre age.")

        if not isinstance(self.history, tuple):
            raise TyreDegradationError("History must be an immutable tuple.")

        previous_age = 0

        for point in self.history:
            if not isinstance(point, TyreCliffPoint):
                raise TyreDegradationError("Invalid tyre history point.")

            if point.tyre_age_laps <= previous_age:
                raise TyreDegradationError("History must be strictly chronological.")

            if point.tyre_age_laps > self.current_age_laps:
                raise TyreDegradationError("Future tyre history is prohibited.")

            previous_age = point.tyre_age_laps

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "driver_id": self.driver_id,
            "circuit_id": self.circuit_id,
            "current_age_laps": self.current_age_laps,
            "reference_age_laps": self.reference_age_laps,
            "remaining_race_laps": self.remaining_race_laps,
            "history": [point.payload() for point in self.history],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreIntelligenceForecastPoint:
    additional_laps: int
    tyre_age_laps: int
    total_degradation_seconds: float
    additional_degradation_seconds: float
    marginal_rate_seconds_per_lap: float
    radius_seconds: float | None

    def __post_init__(self) -> None:
        validate_integer(
            "additional_laps",
            self.additional_laps,
            minimum=0,
        )

        validate_integer(
            "tyre_age_laps",
            self.tyre_age_laps,
            minimum=1,
        )

        for name, value in (
            (
                "total_degradation_seconds",
                self.total_degradation_seconds,
            ),
            (
                "additional_degradation_seconds",
                self.additional_degradation_seconds,
            ),
            (
                "marginal_rate_seconds_per_lap",
                self.marginal_rate_seconds_per_lap,
            ),
        ):
            validate_finite_number(
                name,
                value,
                minimum=0.0,
            )

        if self.additional_laps == 0 and self.additional_degradation_seconds != 0.0:
            raise TyreDegradationError("Current-age additional degradation must be zero.")

        if self.additional_degradation_seconds > self.total_degradation_seconds + 1e-12:
            raise TyreDegradationError("Additional degradation exceeds total degradation.")

        if self.radius_seconds is not None:
            validate_finite_number(
                "radius_seconds",
                self.radius_seconds,
                minimum=0.0,
            )

    def payload(self) -> dict[str, object]:
        return {
            "additional_laps": self.additional_laps,
            "tyre_age_laps": self.tyre_age_laps,
            "total_degradation_seconds": (self.total_degradation_seconds),
            "additional_degradation_seconds": (self.additional_degradation_seconds),
            "marginal_rate_seconds_per_lap": (self.marginal_rate_seconds_per_lap),
            "radius_seconds": self.radius_seconds,
        }


@dataclass(frozen=True, slots=True)
class TyreCompetitiveLife:
    remaining_competitive_laps: int
    first_threshold_crossing_laps: int | None
    censored: bool
    limiting_reasons: tuple[TyreIntelligenceLimit, ...]

    def __post_init__(self) -> None:
        validate_integer(
            "remaining_competitive_laps",
            self.remaining_competitive_laps,
            minimum=0,
        )

        if type(self.censored) is not bool:
            raise TyreDegradationError("Censoring flag must be boolean.")

        if not self.limiting_reasons:
            raise TyreDegradationError("Competitive life requires limiting reasons.")

        if len(set(self.limiting_reasons)) != len(self.limiting_reasons):
            raise TyreDegradationError("Duplicate limiting reasons.")

        if any(not isinstance(reason, TyreIntelligenceLimit) for reason in self.limiting_reasons):
            raise TyreDegradationError("Invalid limiting reason.")

        if self.censored:
            if self.first_threshold_crossing_laps is not None:
                raise TyreDegradationError("Censored life cannot claim a threshold crossing.")

        else:
            crossing = self.first_threshold_crossing_laps

            if crossing is None:
                raise TyreDegradationError("Uncensored life requires a threshold crossing.")

            validate_integer(
                "first_threshold_crossing_laps",
                crossing,
                minimum=0,
            )

            if self.remaining_competitive_laps != max(
                0,
                crossing - 1,
            ):
                raise TyreDegradationError("Inconsistent competitive-life crossing.")

    def payload(self) -> dict[str, object]:
        return {
            "remaining_competitive_laps": (self.remaining_competitive_laps),
            "first_threshold_crossing_laps": (self.first_threshold_crossing_laps),
            "censored": self.censored,
            "limiting_reasons": [reason.value for reason in self.limiting_reasons],
        }


def competitive_thresholds(
    configuration: TyreLifeConfig,
    *,
    total: float,
    additional: float,
    marginal: float,
) -> tuple[TyreIntelligenceLimit, ...]:
    reasons: list[TyreIntelligenceLimit] = []

    if additional + 1e-12 >= configuration.maximum_additional_degradation_seconds:
        reasons.append(TyreIntelligenceLimit.ADDITIONAL_DEGRADATION)

    if total + 1e-12 >= configuration.maximum_total_degradation_seconds:
        reasons.append(TyreIntelligenceLimit.TOTAL_DEGRADATION)

    if marginal + 1e-12 >= configuration.maximum_marginal_rate_seconds_per_lap:
        reasons.append(TyreIntelligenceLimit.MARGINAL_DEGRADATION)

    return tuple(reasons)
