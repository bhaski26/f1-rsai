"""Race-balanced metrics for held-out tyre degradation predictions."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import fsum, sqrt

from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreCalibrationObservation,
)


@dataclass(frozen=True, slots=True)
class TyreEvaluationMetrics:
    observations: int
    races: int

    mae_seconds: float
    rmse_seconds: float
    bias_seconds: float

    zero_baseline_rmse_seconds: float

    race_balanced_mae_seconds: float
    race_balanced_rmse_seconds: float
    race_balanced_bias_seconds: float

    race_balanced_zero_baseline_rmse_seconds: float

    @property
    def baseline_improvement_fraction(self) -> float | None:
        baseline = self.race_balanced_zero_baseline_rmse_seconds

        if baseline == 0.0:
            return None

        return 1.0 - self.race_balanced_rmse_seconds / baseline

    def payload(self) -> dict[str, object]:
        payload = asdict(self)

        payload["baseline_improvement_fraction"] = self.baseline_improvement_fraction

        return payload


def evaluation_metrics(
    rows: tuple[TyreCalibrationObservation, ...],
) -> TyreEvaluationMetrics:
    if not rows:
        raise TyreDegradationError("Evaluation requires at least one prediction.")

    keys = tuple(row.row_key for row in rows)

    if len(keys) != len(set(keys)):
        raise TyreDegradationError("Duplicate evaluation observations.")

    if len({row.model_fingerprint for row in rows}) != 1:
        raise TyreDegradationError("Evaluation observations contain mixed models.")

    grouped: dict[
        tuple[int, int],
        list[TyreCalibrationObservation],
    ] = defaultdict(list)

    for row in rows:
        grouped[row.race_key].append(row)

    residuals = tuple(
        row.predicted_degradation_seconds - row.observed_degradation_seconds for row in rows
    )

    count = len(rows)

    race_mae: list[float] = []
    race_mse: list[float] = []
    race_bias: list[float] = []
    race_baseline_mse: list[float] = []

    for key in sorted(grouped):
        race_rows = grouped[key]

        errors = tuple(
            row.predicted_degradation_seconds - row.observed_degradation_seconds
            for row in race_rows
        )

        race_count = len(race_rows)

        race_mae.append(fsum(abs(error) for error in errors) / race_count)

        race_mse.append(fsum(error**2 for error in errors) / race_count)

        race_bias.append(fsum(errors) / race_count)

        race_baseline_mse.append(
            fsum(row.observed_degradation_seconds**2 for row in race_rows) / race_count
        )

    races = len(grouped)

    result = TyreEvaluationMetrics(
        observations=count,
        races=races,
        mae_seconds=(fsum(abs(error) for error in residuals) / count),
        rmse_seconds=sqrt(fsum(error**2 for error in residuals) / count),
        bias_seconds=fsum(residuals) / count,
        zero_baseline_rmse_seconds=sqrt(
            fsum(row.observed_degradation_seconds**2 for row in rows) / count
        ),
        race_balanced_mae_seconds=(fsum(race_mae) / races),
        race_balanced_rmse_seconds=sqrt(fsum(race_mse) / races),
        race_balanced_bias_seconds=(fsum(race_bias) / races),
        race_balanced_zero_baseline_rmse_seconds=sqrt(fsum(race_baseline_mse) / races),
    )

    for value in (
        result.mae_seconds,
        result.rmse_seconds,
        result.bias_seconds,
        result.zero_baseline_rmse_seconds,
        result.race_balanced_mae_seconds,
        result.race_balanced_rmse_seconds,
        result.race_balanced_bias_seconds,
        result.race_balanced_zero_baseline_rmse_seconds,
    ):
        validate_finite_number(
            "evaluation_metric",
            value,
        )

    return result


@dataclass(frozen=True, slots=True)
class TyreCompoundEvaluation:
    compound: TyreDegradationCompound
    metrics: TyreEvaluationMetrics | None

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "metrics": (self.metrics.payload() if self.metrics is not None else None),
        }


def compound_evaluation_metrics(
    rows: tuple[TyreCalibrationObservation, ...],
) -> tuple[TyreCompoundEvaluation, ...]:
    results: list[TyreCompoundEvaluation] = []

    for compound in sorted(
        DRY_TYRE_COMPOUNDS,
        key=lambda item: item.value,
    ):
        selected = tuple(row for row in rows if row.compound == compound)

        results.append(
            TyreCompoundEvaluation(
                compound=compound,
                metrics=(evaluation_metrics(selected) if selected else None),
            )
        )

    return tuple(results)
