from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

TYRE_LINEAR_VERSION = "1.0.0"


class TyreLinearFitMethod(StrEnum):
    LEAST_SQUARES = "least_squares"
    HUBER = "huber"


class TyreLinearExclusionReason(StrEnum):
    REFERENCE_OBSERVATION = "reference_observation"
    EXTREME_PACE_CHANGE = "extreme_pace_change"
    ABNORMAL_REFERENCE = "abnormal_reference"
    INSUFFICIENT_STINT_OBSERVATIONS = "insufficient_stint_observations"


@dataclass(frozen=True, slots=True)
class TyreLinearFitConfig:
    method: TyreLinearFitMethod = TyreLinearFitMethod.HUBER

    minimum_training_races: int = 3
    minimum_training_stints: int = 5
    minimum_training_observations: int = 30

    minimum_observations_per_stint: int = 3

    maximum_absolute_pace_change_seconds: float = 10.0
    maximum_reference_deviation_seconds: float = 10.0

    maximum_rate_seconds_per_lap: float = 2.0

    huber_delta_seconds: float = 1.0
    maximum_iterations: int = 200
    convergence_tolerance: float = 1e-10

    race_balanced_weights: bool = True
    stint_balanced_weights: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.method, TyreLinearFitMethod):
            raise TyreDegradationError("Invalid linear fitting method.")

        for name in (
            "minimum_training_races",
            "minimum_training_stints",
            "minimum_training_observations",
            "minimum_observations_per_stint",
            "maximum_iterations",
        ):
            validate_integer(
                name,
                getattr(self, name),
                minimum=1,
            )

        if self.minimum_training_stints < self.minimum_training_races:
            raise TyreDegradationError("Minimum stints cannot be fewer than races.")

        for name in (
            "maximum_absolute_pace_change_seconds",
            "maximum_reference_deviation_seconds",
            "maximum_rate_seconds_per_lap",
            "huber_delta_seconds",
            "convergence_tolerance",
        ):
            value = getattr(self, name)

            validate_finite_number(name, value)

            if value <= 0.0:
                raise TyreDegradationError(f"{name} must be positive.")

        for name in (
            "race_balanced_weights",
            "stint_balanced_weights",
        ):
            if type(getattr(self, name)) is not bool:
                raise TyreDegradationError(f"{name} must be boolean.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_LINEAR_VERSION,
            **asdict(self),
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreLinearExcludedObservation:
    row_key: tuple[int, int, str, int, int]
    reason: TyreLinearExclusionReason

    def __post_init__(self) -> None:
        if not isinstance(
            self.reason,
            TyreLinearExclusionReason,
        ):
            raise TyreDegradationError("Invalid linear exclusion reason.")

    def payload(self) -> dict[str, object]:
        return {
            "row_key": list(self.row_key),
            "reason": self.reason.value,
        }


@dataclass(frozen=True, slots=True)
class TyreLinearFitSummary:
    source_dataset_fingerprint: str
    adjusted_dataset_fingerprint: str
    configuration_fingerprint: str

    source_observations: int
    training_observations: int
    training_stints: int
    training_races: int

    minimum_observed_age_laps: int
    maximum_observed_age_laps: int

    weighted_mae_seconds: float
    weighted_rmse_seconds: float
    weighted_bias_seconds: float

    zero_baseline_rmse_seconds: float

    iterations: int
    converged: bool
    lower_bound_active: bool
    upper_bound_active: bool

    excluded: tuple[TyreLinearExcludedObservation, ...]

    def __post_init__(self) -> None:
        for name in (
            "source_dataset_fingerprint",
            "adjusted_dataset_fingerprint",
            "configuration_fingerprint",
        ):
            validate_digest(name, getattr(self, name))

        for name in (
            "source_observations",
            "training_observations",
            "training_stints",
            "training_races",
            "iterations",
        ):
            validate_integer(
                name,
                getattr(self, name),
                minimum=1,
            )

        for name in (
            "minimum_observed_age_laps",
            "maximum_observed_age_laps",
        ):
            validate_integer(
                name,
                getattr(self, name),
                minimum=0,
            )

        if self.minimum_observed_age_laps > self.maximum_observed_age_laps:
            raise TyreDegradationError("Invalid observed age range.")

        if self.training_observations + len(self.excluded) != self.source_observations:
            raise TyreDegradationError("Linear fitting inventory is inconsistent.")

        if not (self.training_races <= self.training_stints <= self.training_observations):
            raise TyreDegradationError("Invalid training inventory.")

        for name in (
            "weighted_mae_seconds",
            "weighted_rmse_seconds",
            "zero_baseline_rmse_seconds",
        ):
            validate_finite_number(
                name,
                getattr(self, name),
                minimum=0.0,
            )

        validate_finite_number(
            "weighted_bias_seconds",
            self.weighted_bias_seconds,
        )

        for name in (
            "converged",
            "lower_bound_active",
            "upper_bound_active",
        ):
            if type(getattr(self, name)) is not bool:
                raise TyreDegradationError(f"{name} must be boolean.")

        if self.lower_bound_active and self.upper_bound_active:
            raise TyreDegradationError("Both coefficient bounds cannot be active.")

        keys = tuple(row.row_key for row in self.excluded)

        if len(keys) != len(set(keys)):
            raise TyreDegradationError("Duplicate linear exclusion identity.")

    @property
    def excluded_observations(self) -> int:
        return len(self.excluded)

    @property
    def retention_fraction(self) -> float:
        return self.training_observations / self.source_observations

    @property
    def rmse_improvement_fraction(self) -> float | None:
        if self.zero_baseline_rmse_seconds == 0.0:
            return None

        return 1.0 - self.weighted_rmse_seconds / self.zero_baseline_rmse_seconds

    def payload(self) -> dict[str, object]:
        return {
            **asdict(self),
            "excluded": [row.payload() for row in self.excluded],
            "retention_fraction": self.retention_fraction,
            "rmse_improvement_fraction": (self.rmse_improvement_fraction),
            "metrics_scope": "training_only",
        }


@dataclass(frozen=True, slots=True)
class TyreLinearFitResult:
    configuration: TyreLinearFitConfig
    curve: TyreDegradationCurve
    summary: TyreLinearFitSummary

    def __post_init__(self) -> None:
        if self.curve.kind is not TyreDegradationModelKind.LINEAR:
            raise TyreDegradationError("Linear result requires a linear curve.")

        if self.summary.configuration_fingerprint != self.configuration.fingerprint:
            raise TyreDegradationError("Linear configuration fingerprint mismatch.")

        rate = self.curve.linear_rate_seconds_per_lap

        if rate > self.configuration.maximum_rate_seconds_per_lap:
            raise TyreDegradationError("Linear coefficient exceeds configured bound.")

        if self.summary.lower_bound_active != (rate == 0.0):
            raise TyreDegradationError("Lower coefficient bound is inconsistent.")

        if self.summary.upper_bound_active != (
            rate == self.configuration.maximum_rate_seconds_per_lap
        ):
            raise TyreDegradationError("Upper coefficient bound is inconsistent.")

        for actual, minimum in (
            (
                self.summary.training_races,
                self.configuration.minimum_training_races,
            ),
            (
                self.summary.training_stints,
                self.configuration.minimum_training_stints,
            ),
            (
                self.summary.training_observations,
                self.configuration.minimum_training_observations,
            ),
        ):
            if actual < minimum:
                raise TyreDegradationError("Insufficient linear training evidence.")

        if not self.summary.converged:
            raise TyreDegradationError("Nonconverged linear fit cannot be published.")

    @property
    def rate_seconds_per_lap(self) -> float:
        return self.curve.linear_rate_seconds_per_lap

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_LINEAR_VERSION,
            "configuration": self.configuration.payload(),
            "curve": self.curve.payload(),
            "summary": self.summary.payload(),
            "historically_validated": False,
            "physical_tyre_wear_measured": False,
            "deployment_authorized": False,
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
