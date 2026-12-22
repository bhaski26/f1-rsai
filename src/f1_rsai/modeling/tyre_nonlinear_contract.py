from __future__ import annotations

from dataclasses import dataclass, field

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearFitConfig,
    TyreLinearFitSummary,
)

TYRE_NONLINEAR_VERSION = "1.0.0"

NONLINEAR_MODEL_KINDS = (
    TyreDegradationModelKind.QUADRATIC,
    TyreDegradationModelKind.EXPONENTIAL,
    TyreDegradationModelKind.PIECEWISE,
)


@dataclass(frozen=True, slots=True)
class TyreNonlinearFitConfig:
    selection: TyreLinearFitConfig = field(default_factory=TyreLinearFitConfig)

    maximum_quadratic_rate: float = 0.05
    maximum_exponential_scale: float = 30.0
    minimum_exponential_growth: float = 0.001
    maximum_exponential_growth: float = 0.2
    maximum_cliff_rate: float = 2.0

    minimum_cliff_age_laps: int = 5
    maximum_cliff_age_laps: int = 50
    minimum_cliff_side_observations: int = 5

    exponential_grid_size: int = 25
    maximum_function_evaluations: int = 1000
    optimization_tolerance: float = 1e-9

    maximum_supported_age_laps: int = 80

    def __post_init__(self) -> None:
        if not isinstance(
            self.selection,
            TyreLinearFitConfig,
        ):
            raise TyreDegradationError("Invalid fitting selection configuration.")

        for name in (
            "maximum_quadratic_rate",
            "maximum_exponential_scale",
            "minimum_exponential_growth",
            "maximum_exponential_growth",
            "maximum_cliff_rate",
            "optimization_tolerance",
        ):
            value = getattr(self, name)

            validate_finite_number(name, value)

            if value <= 0.0:
                raise TyreDegradationError(f"{name} must be positive.")

        if self.minimum_exponential_growth >= self.maximum_exponential_growth:
            raise TyreDegradationError("Invalid exponential growth bounds.")

        for name in (
            "minimum_cliff_age_laps",
            "maximum_cliff_age_laps",
            "minimum_cliff_side_observations",
            "maximum_function_evaluations",
            "maximum_supported_age_laps",
        ):
            validate_integer(
                name,
                getattr(self, name),
                minimum=1,
            )

        validate_integer(
            "exponential_grid_size",
            self.exponential_grid_size,
            minimum=3,
        )

        if self.minimum_cliff_age_laps > self.maximum_cliff_age_laps:
            raise TyreDegradationError("Invalid cliff age bounds.")

        if self.maximum_cliff_age_laps > self.maximum_supported_age_laps:
            raise TyreDegradationError("Cliff age exceeds supported tyre age.")

        if self.maximum_exponential_growth * self.maximum_supported_age_laps > 100.0:
            raise TyreDegradationError("Exponential search domain is too large.")

        if not (1e-14 <= self.optimization_tolerance < 1.0):
            raise TyreDegradationError("Invalid optimization tolerance.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_NONLINEAR_VERSION,
            "selection": self.selection.payload(),
            "maximum_quadratic_rate": (self.maximum_quadratic_rate),
            "maximum_exponential_scale": (self.maximum_exponential_scale),
            "minimum_exponential_growth": (self.minimum_exponential_growth),
            "maximum_exponential_growth": (self.maximum_exponential_growth),
            "maximum_cliff_rate": self.maximum_cliff_rate,
            "minimum_cliff_age_laps": (self.minimum_cliff_age_laps),
            "maximum_cliff_age_laps": (self.maximum_cliff_age_laps),
            "minimum_cliff_side_observations": (self.minimum_cliff_side_observations),
            "exponential_grid_size": (self.exponential_grid_size),
            "maximum_function_evaluations": (self.maximum_function_evaluations),
            "optimization_tolerance": (self.optimization_tolerance),
            "maximum_supported_age_laps": (self.maximum_supported_age_laps),
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreNonlinearCandidate:
    curve: TyreDegradationCurve

    weighted_mae_seconds: float
    weighted_rmse_seconds: float
    weighted_bias_seconds: float
    weighted_objective: float

    function_evaluations: int
    successful_searches: int
    attempted_searches: int

    def __post_init__(self) -> None:
        if self.curve.kind not in NONLINEAR_MODEL_KINDS:
            raise TyreDegradationError("Invalid nonlinear candidate kind.")

        for name in (
            "weighted_mae_seconds",
            "weighted_rmse_seconds",
            "weighted_objective",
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
            "function_evaluations",
            "successful_searches",
            "attempted_searches",
        ):
            validate_integer(
                name,
                getattr(self, name),
                minimum=1,
            )

        if self.successful_searches > self.attempted_searches:
            raise TyreDegradationError("Invalid optimization search inventory.")

    @property
    def kind(self) -> TyreDegradationModelKind:
        return self.curve.kind

    def payload(self) -> dict[str, object]:
        return {
            "curve": self.curve.payload(),
            "weighted_mae_seconds": (self.weighted_mae_seconds),
            "weighted_rmse_seconds": (self.weighted_rmse_seconds),
            "weighted_bias_seconds": (self.weighted_bias_seconds),
            "weighted_objective": self.weighted_objective,
            "function_evaluations": (self.function_evaluations),
            "successful_searches": self.successful_searches,
            "attempted_searches": self.attempted_searches,
            "metrics_scope": "training_only",
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreNonlinearFitResult:
    configuration: TyreNonlinearFitConfig
    adjusted_dataset_fingerprint: str
    linear_model_fingerprint: str
    linear_summary: TyreLinearFitSummary

    candidates: tuple[TyreNonlinearCandidate, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "adjusted_dataset_fingerprint",
            self.adjusted_dataset_fingerprint,
        )

        validate_digest(
            "linear_model_fingerprint",
            self.linear_model_fingerprint,
        )

        if self.linear_summary.adjusted_dataset_fingerprint != self.adjusted_dataset_fingerprint:
            raise TyreDegradationError("Nonlinear source fingerprint mismatch.")

        if (
            self.linear_summary.configuration_fingerprint
            != self.configuration.selection.fingerprint
        ):
            raise TyreDegradationError("Nonlinear selection configuration mismatch.")

        kinds = tuple(candidate.kind for candidate in self.candidates)

        if kinds != NONLINEAR_MODEL_KINDS:
            raise TyreDegradationError("Invalid nonlinear candidate inventory.")

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    def candidate(
        self,
        kind: TyreDegradationModelKind,
    ) -> TyreNonlinearCandidate:
        for candidate in self.candidates:
            if candidate.kind is kind:
                return candidate

        raise TyreDegradationError(f"Nonlinear candidate unavailable: {kind}")

    @property
    def lowest_training_rmse(
        self,
    ) -> TyreNonlinearCandidate:
        return min(
            self.candidates,
            key=lambda candidate: (
                candidate.weighted_rmse_seconds,
                candidate.kind.value,
            ),
        )

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_NONLINEAR_VERSION,
            "configuration": self.configuration.payload(),
            "adjusted_dataset_fingerprint": (self.adjusted_dataset_fingerprint),
            "linear_model_fingerprint": (self.linear_model_fingerprint),
            "linear_summary": self.linear_summary.payload(),
            "candidates": [candidate.payload() for candidate in self.candidates],
            "lowest_training_rmse_kind": (self.lowest_training_rmse.kind.value),
            "champion_selected": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
