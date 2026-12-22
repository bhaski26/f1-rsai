"""Contracts for remaining competitive tyre life estimation."""

from dataclasses import asdict, dataclass
from enum import StrEnum

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

TYRE_LIFE_VERSION = "1.0.0"


class TyreLifeStatus(StrEnum):
    THRESHOLD_REACHED = "threshold_reached"
    THRESHOLD_PREDICTED = "threshold_predicted"
    HORIZON_CENSORED = "horizon_censored"
    INSUFFICIENT_DOMAIN = "insufficient_domain"


class TyreLifeLimitReason(StrEnum):
    ADDITIONAL_DEGRADATION = "additional_degradation"
    TOTAL_DEGRADATION = "total_degradation"
    MARGINAL_DEGRADATION = "marginal_degradation"
    FORECAST_HORIZON = "forecast_horizon"
    OBSERVED_AGE_LIMIT = "observed_age_limit"
    MAXIMUM_TYRE_AGE = "maximum_tyre_age"


@dataclass(frozen=True, slots=True)
class TyreLifeConfig:
    maximum_additional_degradation_seconds: float = 2.0
    maximum_total_degradation_seconds: float = 4.0
    maximum_marginal_rate_seconds_per_lap: float = 0.35

    maximum_forecast_laps: int = 30
    maximum_tyre_age_laps: int = 80

    allow_extrapolation: bool = False

    def __post_init__(self) -> None:
        for name in (
            "maximum_additional_degradation_seconds",
            "maximum_total_degradation_seconds",
            "maximum_marginal_rate_seconds_per_lap",
        ):
            value = getattr(self, name)

            validate_finite_number(
                name,
                value,
                minimum=0.0,
            )

            if value == 0:
                raise TyreDegradationError(f"{name} must be positive.")

        validate_integer(
            "maximum_forecast_laps",
            self.maximum_forecast_laps,
            minimum=1,
        )

        validate_integer(
            "maximum_tyre_age_laps",
            self.maximum_tyre_age_laps,
            minimum=1,
        )

        if self.maximum_tyre_age_laps > 80:
            raise TyreDegradationError("Tyre life age exceeds supported model domain.")

        if self.maximum_forecast_laps > self.maximum_tyre_age_laps:
            raise TyreDegradationError("Forecast horizon exceeds maximum tyre age.")

        if self.maximum_additional_degradation_seconds > self.maximum_total_degradation_seconds:
            raise TyreDegradationError("Additional degradation budget exceeds total budget.")

        if type(self.allow_extrapolation) is not bool:
            raise TyreDegradationError("allow_extrapolation must be boolean.")

    def payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload["version"] = TYRE_LIFE_VERSION
        return payload

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreLifeForecastPoint:
    additional_laps: int
    tyre_age_laps: int

    additional_degradation_seconds: float
    total_degradation_seconds: float
    marginal_rate_seconds_per_lap: float

    extrapolated: bool

    limiting_reasons: tuple[TyreLifeLimitReason, ...]

    def __post_init__(self) -> None:
        validate_integer(
            "additional_laps",
            self.additional_laps,
        )

        validate_integer(
            "tyre_age_laps",
            self.tyre_age_laps,
        )

        for name in (
            "additional_degradation_seconds",
            "total_degradation_seconds",
            "marginal_rate_seconds_per_lap",
        ):
            validate_finite_number(
                name,
                getattr(self, name),
                minimum=0.0,
            )

        if self.additional_degradation_seconds > self.total_degradation_seconds + 1e-9:
            raise TyreDegradationError("Additional degradation exceeds total degradation.")

        if self.additional_laps == 0 and self.additional_degradation_seconds != 0:
            raise TyreDegradationError("Current-age additional degradation must be zero.")

        if type(self.extrapolated) is not bool:
            raise TyreDegradationError("Invalid extrapolation flag.")

        valid_reasons = {
            TyreLifeLimitReason.ADDITIONAL_DEGRADATION,
            TyreLifeLimitReason.TOTAL_DEGRADATION,
            TyreLifeLimitReason.MARGINAL_DEGRADATION,
        }

        if any(reason not in valid_reasons for reason in self.limiting_reasons):
            raise TyreDegradationError("Invalid forecast threshold reason.")

        if len(set(self.limiting_reasons)) != len(self.limiting_reasons):
            raise TyreDegradationError("Duplicate forecast threshold reasons.")

    @property
    def threshold_reached(self) -> bool:
        return bool(self.limiting_reasons)

    def payload(self) -> dict[str, object]:
        payload = asdict(self)

        payload["limiting_reasons"] = [reason.value for reason in self.limiting_reasons]

        return payload


@dataclass(frozen=True, slots=True)
class TyreLifeEstimate:
    configuration: TyreLifeConfig

    curve_fingerprint: str

    current_age_laps: int
    reference_age_laps: int

    observed_minimum_age_laps: int
    observed_maximum_age_laps: int

    status: TyreLifeStatus

    remaining_competitive_laps: int
    first_threshold_crossing_laps: int | None

    limiting_reasons: tuple[TyreLifeLimitReason, ...]

    forecast: tuple[TyreLifeForecastPoint, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "curve_fingerprint",
            self.curve_fingerprint,
        )

        for name in (
            "current_age_laps",
            "reference_age_laps",
            "observed_minimum_age_laps",
            "observed_maximum_age_laps",
            "remaining_competitive_laps",
        ):
            validate_integer(
                name,
                getattr(self, name),
            )

        if self.reference_age_laps > self.current_age_laps:
            raise TyreDegradationError("Reference age exceeds current age.")

        if self.observed_minimum_age_laps > self.observed_maximum_age_laps:
            raise TyreDegradationError("Invalid observed age domain.")

        if not isinstance(self.status, TyreLifeStatus):
            raise TyreDegradationError("Invalid tyre life status.")

        if not self.limiting_reasons:
            raise TyreDegradationError("Tyre life estimate requires limiting reasons.")

        if len(set(self.limiting_reasons)) != len(self.limiting_reasons):
            raise TyreDegradationError("Duplicate tyre life limiting reasons.")

        if self.first_threshold_crossing_laps is not None:
            validate_integer(
                "first_threshold_crossing_laps",
                self.first_threshold_crossing_laps,
            )

        for index, point in enumerate(self.forecast):
            if point.additional_laps != index:
                raise TyreDegradationError("Forecast offsets must be consecutive.")

            if point.tyre_age_laps != self.current_age_laps + index:
                raise TyreDegradationError("Forecast age inventory mismatch.")

            if point.tyre_age_laps > self.configuration.maximum_tyre_age_laps:
                raise TyreDegradationError("Forecast exceeds maximum tyre age.")

            if point.additional_laps > self.configuration.maximum_forecast_laps:
                raise TyreDegradationError("Forecast exceeds configured horizon.")

            if point.extrapolated and not self.configuration.allow_extrapolation:
                raise TyreDegradationError("Unauthorized forecast extrapolation.")

            expected_reasons = threshold_reasons(
                self.configuration,
                additional_degradation_seconds=(point.additional_degradation_seconds),
                total_degradation_seconds=(point.total_degradation_seconds),
                marginal_rate_seconds_per_lap=(point.marginal_rate_seconds_per_lap),
            )

            if point.limiting_reasons != expected_reasons:
                raise TyreDegradationError("Forecast threshold reasons do not reconcile.")

        crossings = tuple(point for point in self.forecast if point.threshold_reached)

        if self.status == TyreLifeStatus.INSUFFICIENT_DOMAIN:
            if (
                self.forecast
                or self.remaining_competitive_laps != 0
                or self.first_threshold_crossing_laps is not None
            ):
                raise TyreDegradationError("Invalid insufficient-domain estimate.")

        elif self.status == TyreLifeStatus.THRESHOLD_REACHED:
            if (
                len(self.forecast) != 1
                or len(crossings) != 1
                or self.first_threshold_crossing_laps != 0
                or self.remaining_competitive_laps != 0
            ):
                raise TyreDegradationError("Invalid current threshold crossing.")

        elif self.status == TyreLifeStatus.THRESHOLD_PREDICTED:
            crossing = self.first_threshold_crossing_laps

            if (
                crossing is None
                or crossing < 1
                or len(crossings) != 1
                or len(self.forecast) != crossing + 1
                or self.remaining_competitive_laps != crossing - 1
            ):
                raise TyreDegradationError("Invalid predicted threshold crossing.")

            if crossings[0] != self.forecast[-1]:
                raise TyreDegradationError("Forecast must stop at first threshold crossing.")

        else:
            if (
                not self.forecast
                or crossings
                or self.first_threshold_crossing_laps is not None
                or self.remaining_competitive_laps != len(self.forecast) - 1
            ):
                raise TyreDegradationError("Invalid censored tyre life estimate.")

        if crossings and (self.limiting_reasons != crossings[0].limiting_reasons):
            raise TyreDegradationError("Estimate threshold reasons do not reconcile.")

    @property
    def is_lower_bound(self) -> bool:
        return self.status == TyreLifeStatus.HORIZON_CENSORED

    @property
    def extrapolated(self) -> bool:
        return any(point.extrapolated for point in self.forecast)

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_LIFE_VERSION,
            "configuration": self.configuration.payload(),
            "curve_fingerprint": self.curve_fingerprint,
            "current_age_laps": self.current_age_laps,
            "reference_age_laps": self.reference_age_laps,
            "observed_minimum_age_laps": (self.observed_minimum_age_laps),
            "observed_maximum_age_laps": (self.observed_maximum_age_laps),
            "status": self.status.value,
            "remaining_competitive_laps": (self.remaining_competitive_laps),
            "first_threshold_crossing_laps": (self.first_threshold_crossing_laps),
            "limiting_reasons": [reason.value for reason in self.limiting_reasons],
            "forecast": [point.payload() for point in self.forecast],
            "is_lower_bound": self.is_lower_bound,
            "extrapolated": self.extrapolated,
            "physical_tyre_life_established": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def threshold_reasons(
    configuration: TyreLifeConfig,
    *,
    additional_degradation_seconds: float,
    total_degradation_seconds: float,
    marginal_rate_seconds_per_lap: float,
) -> tuple[TyreLifeLimitReason, ...]:
    """Identify every competitive threshold reached."""

    reasons: list[TyreLifeLimitReason] = []

    # Small tolerance protects exact mathematical crossings
    # from floating-point representation differences.
    tolerance = 1e-12

    if (
        additional_degradation_seconds + tolerance
        >= configuration.maximum_additional_degradation_seconds
    ):
        reasons.append(TyreLifeLimitReason.ADDITIONAL_DEGRADATION)

    if total_degradation_seconds + tolerance >= configuration.maximum_total_degradation_seconds:
        reasons.append(TyreLifeLimitReason.TOTAL_DEGRADATION)

    if (
        marginal_rate_seconds_per_lap + tolerance
        >= configuration.maximum_marginal_rate_seconds_per_lap
    ):
        reasons.append(TyreLifeLimitReason.MARGINAL_DEGRADATION)

    return tuple(reasons)
