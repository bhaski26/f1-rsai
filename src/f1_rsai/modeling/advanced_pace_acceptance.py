from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import StrEnum

from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_diagnostics import (
    calculate_race_stability,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluationResult,
)


class AdvancedPaceEvidenceKind(StrEnum):
    SYNTHETIC = "synthetic"
    HISTORICAL = "historical"


class AdvancedPaceAcceptanceStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class AdvancedPaceAcceptanceConfig:
    minimum_training_races: int = 10
    minimum_calibration_races: int = 5
    minimum_test_races: int = 5
    minimum_test_seasons: int = 1

    maximum_test_macro_mae_seconds: float = 2.0
    maximum_test_macro_rmse_seconds: float = 4.0

    maximum_worst_race_mae_seconds: float = 5.0

    maximum_absolute_bias_seconds: float = 0.5

    minimum_baseline_improvement_percent: float = 5.0

    maximum_coverage_shortfall: float = 0.05

    maximum_mean_interval_width_seconds: float = 10.0

    def __post_init__(self) -> None:
        for name in (
            "minimum_training_races",
            "minimum_calibration_races",
            "minimum_test_races",
            "minimum_test_seasons",
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 1:
                raise AdvancedPaceModelError(f"{name} must be a positive integer.")

        for name in (
            "maximum_test_macro_mae_seconds",
            "maximum_test_macro_rmse_seconds",
            "maximum_worst_race_mae_seconds",
            "maximum_absolute_bias_seconds",
            "minimum_baseline_improvement_percent",
            "maximum_coverage_shortfall",
            "maximum_mean_interval_width_seconds",
        ):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise AdvancedPaceModelError(f"Invalid acceptance threshold: {name}.")

        if self.maximum_coverage_shortfall >= 1:
            raise AdvancedPaceModelError("Coverage shortfall must be less than one.")

        if self.minimum_baseline_improvement_percent > 100:
            raise AdvancedPaceModelError("Baseline improvement cannot exceed 100 percent.")

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvancedPaceAcceptanceCheck:
    name: str

    observed: float | int | str | None
    threshold: float | int | str

    comparison: str
    passed: bool

    evidence_requirement: bool = False

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvancedPaceAcceptanceReport:
    evaluation_fingerprint: str

    evidence_kind: AdvancedPaceEvidenceKind

    status: AdvancedPaceAcceptanceStatus

    configuration: AdvancedPaceAcceptanceConfig

    checks: tuple[AdvancedPaceAcceptanceCheck, ...]

    @property
    def accepted(self) -> bool:
        return self.status is AdvancedPaceAcceptanceStatus.ACCEPTED

    @property
    def failed_checks(
        self,
    ) -> tuple[AdvancedPaceAcceptanceCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)

    @property
    def passed_count(self) -> int:
        return sum(check.passed for check in self.checks)

    def payload(self) -> dict[str, object]:
        return {
            "evaluation_fingerprint": (self.evaluation_fingerprint),
            "evidence_kind": self.evidence_kind.value,
            "status": self.status.value,
            "accepted": self.accepted,
            "configuration": (self.configuration.payload()),
            "passed_count": self.passed_count,
            "check_count": len(self.checks),
            "checks": [check.payload() for check in self.checks],
            "failed_checks": [check.name for check in self.failed_checks],
        }


def _minimum(
    name: str,
    observed: float | None,
    threshold: float,
    *,
    evidence: bool = False,
) -> AdvancedPaceAcceptanceCheck:
    passed = observed is not None and math.isfinite(observed) and observed >= threshold

    return AdvancedPaceAcceptanceCheck(
        name=name,
        observed=observed,
        threshold=threshold,
        comparison=">=",
        passed=passed,
        evidence_requirement=evidence,
    )


def _maximum(
    name: str,
    observed: float,
    threshold: float,
) -> AdvancedPaceAcceptanceCheck:
    return AdvancedPaceAcceptanceCheck(
        name=name,
        observed=observed,
        threshold=threshold,
        comparison="<=",
        passed=(math.isfinite(observed) and observed <= threshold),
    )


class AdvancedPaceAcceptanceEvaluator:
    def __init__(
        self,
        config: AdvancedPaceAcceptanceConfig | None = None,
    ) -> None:
        self.config = AdvancedPaceAcceptanceConfig() if config is None else config

    def evaluate(
        self,
        result: AdvancedPaceFinalEvaluationResult,
        *,
        evidence_kind: AdvancedPaceEvidenceKind,
        training_races: int,
        calibration_races: int,
    ) -> AdvancedPaceAcceptanceReport:
        if not isinstance(
            evidence_kind,
            AdvancedPaceEvidenceKind,
        ):
            raise AdvancedPaceModelError("Invalid evaluation evidence kind.")

        for count in (
            training_races,
            calibration_races,
        ):
            if type(count) is not int or count < 1:
                raise AdvancedPaceModelError("Invalid evaluation race inventory.")

        champion = result.champion

        if calibration_races != champion.calibration.calibration_races:
            raise AdvancedPaceModelError(
                "Calibration race count does not match champion calibration provenance."
            )

        model = result.tuning.training.candidate(result.selection.champion_kind).model

        if training_races != model.fit_summary.training_races:
            raise AdvancedPaceModelError("Acceptance training inventory mismatch.")

        stability = calculate_race_stability(champion.point)

        config = self.config

        nominal_coverage = result.configuration.uncertainty.coverage

        coverage_threshold = max(
            0.0,
            nominal_coverage - config.maximum_coverage_shortfall,
        )

        improvements = [
            comparison.relative_improvement_percent
            for comparison in result.baseline_comparisons
            if (comparison.baseline_kind is not result.selection.champion_kind)
        ]

        minimum_improvement: float | None = None

        if improvements and all(value is not None for value in improvements):
            minimum_improvement = min(value for value in improvements if value is not None)

        checks = (
            AdvancedPaceAcceptanceCheck(
                name="historical_evidence",
                observed=evidence_kind.value,
                threshold=(AdvancedPaceEvidenceKind.HISTORICAL.value),
                comparison="==",
                passed=(evidence_kind is AdvancedPaceEvidenceKind.HISTORICAL),
                evidence_requirement=True,
            ),
            _minimum(
                "training_races",
                training_races,
                config.minimum_training_races,
                evidence=True,
            ),
            _minimum(
                "calibration_races",
                calibration_races,
                config.minimum_calibration_races,
                evidence=True,
            ),
            _minimum(
                "test_races",
                champion.point.race_count,
                config.minimum_test_races,
                evidence=True,
            ),
            _minimum(
                "test_seasons",
                len(champion.seasons),
                config.minimum_test_seasons,
                evidence=True,
            ),
            _maximum(
                "test_macro_mae",
                champion.point.macro_mae_seconds,
                config.maximum_test_macro_mae_seconds,
            ),
            _maximum(
                "test_macro_rmse",
                champion.point.macro_rmse_seconds,
                config.maximum_test_macro_rmse_seconds,
            ),
            _maximum(
                "worst_race_mae",
                stability.worst_race_mae_seconds,
                config.maximum_worst_race_mae_seconds,
            ),
            _maximum(
                "absolute_prediction_bias",
                abs(champion.point.overall.mean_error_seconds),
                config.maximum_absolute_bias_seconds,
            ),
            _minimum(
                "baseline_improvement",
                minimum_improvement,
                config.minimum_baseline_improvement_percent,
            ),
            _minimum(
                "independent_interval_coverage",
                champion.intervals.overall.empirical_coverage,
                coverage_threshold,
            ),
            _maximum(
                "mean_interval_width",
                champion.intervals.overall.mean_width_seconds,
                config.maximum_mean_interval_width_seconds,
            ),
        )

        if any(not check.passed and check.evidence_requirement for check in checks):
            status = AdvancedPaceAcceptanceStatus.INSUFFICIENT_EVIDENCE

        elif any(not check.passed for check in checks):
            status = AdvancedPaceAcceptanceStatus.REJECTED

        else:
            status = AdvancedPaceAcceptanceStatus.ACCEPTED

        return AdvancedPaceAcceptanceReport(
            evaluation_fingerprint=result.fingerprint,
            evidence_kind=evidence_kind,
            status=status,
            configuration=config,
            checks=checks,
        )
