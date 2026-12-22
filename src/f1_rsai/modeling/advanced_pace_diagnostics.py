from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from f1_rsai.data.race_context_split import (
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_metrics import (
    AdvancedPaceEvaluation,
    evaluate_advanced_pace_partition,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)
from f1_rsai.modeling.advanced_pace_preprocessing import (
    FloatArray,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceResidualDiagnostics:
    row_count: int

    mean_error_seconds: float
    median_error_seconds: float
    standard_deviation_seconds: float

    mean_absolute_error_seconds: float

    absolute_error_p50_seconds: float
    absolute_error_p90_seconds: float
    absolute_error_p95_seconds: float
    absolute_error_p99_seconds: float

    minimum_error_seconds: float
    maximum_error_seconds: float

    underprediction_fraction: float
    overprediction_fraction: float
    exact_prediction_fraction: float

    error_above_one_second_fraction: float
    error_above_two_seconds_fraction: float
    error_above_five_seconds_fraction: float

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvancedPaceRaceStability:
    race_count: int

    macro_mae_seconds: float
    macro_rmse_seconds: float

    best_race_mae_seconds: float
    worst_race_mae_seconds: float

    median_race_mae_seconds: float
    race_mae_standard_deviation_seconds: float

    race_mae_p90_seconds: float

    worst_race_season: int
    worst_race_round_number: int

    best_race_season: int
    best_race_round_number: int

    worst_to_macro_mae_ratio: float | None

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvancedPaceDiagnostics:
    partition_name: str
    partition_fingerprint: str

    configuration_fingerprint: str
    training_partition_fingerprint: str

    residuals: AdvancedPaceResidualDiagnostics
    stability: AdvancedPaceRaceStability

    def payload(self) -> dict[str, object]:
        return {
            "partition_name": self.partition_name,
            "partition_fingerprint": (self.partition_fingerprint),
            "configuration_fingerprint": (self.configuration_fingerprint),
            "training_partition_fingerprint": (self.training_partition_fingerprint),
            "residuals": self.residuals.payload(),
            "stability": self.stability.payload(),
        }


def calculate_residual_diagnostics(
    actual: FloatArray,
    predicted: FloatArray,
) -> AdvancedPaceResidualDiagnostics:
    actual = np.asarray(actual, dtype=np.float64)

    predicted = np.asarray(
        predicted,
        dtype=np.float64,
    )

    if (
        actual.ndim != 1
        or predicted.ndim != 1
        or actual.shape != predicted.shape
        or actual.size == 0
    ):
        raise AdvancedPaceModelError("Invalid residual diagnostic inventory.")

    if (
        not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
        or np.any(actual <= 0)
        or np.any(predicted <= 0)
    ):
        raise AdvancedPaceModelError("Residual diagnostics require positive finite times.")

    with np.errstate(
        over="ignore",
        invalid="ignore",
    ):
        residuals = predicted - actual

        absolute = np.abs(residuals)

        result = AdvancedPaceResidualDiagnostics(
            row_count=int(actual.size),
            mean_error_seconds=float(np.mean(residuals)),
            median_error_seconds=float(np.median(residuals)),
            standard_deviation_seconds=float(np.std(residuals)),
            mean_absolute_error_seconds=float(np.mean(absolute)),
            absolute_error_p50_seconds=float(np.quantile(absolute, 0.50)),
            absolute_error_p90_seconds=float(np.quantile(absolute, 0.90)),
            absolute_error_p95_seconds=float(np.quantile(absolute, 0.95)),
            absolute_error_p99_seconds=float(np.quantile(absolute, 0.99)),
            minimum_error_seconds=float(np.min(residuals)),
            maximum_error_seconds=float(np.max(residuals)),
            underprediction_fraction=float(np.mean(residuals < 0)),
            overprediction_fraction=float(np.mean(residuals > 0)),
            exact_prediction_fraction=float(np.mean(residuals == 0)),
            error_above_one_second_fraction=float(np.mean(absolute > 1)),
            error_above_two_seconds_fraction=float(np.mean(absolute > 2)),
            error_above_five_seconds_fraction=float(np.mean(absolute > 5)),
        )

    for value in result.payload().values():
        if isinstance(value, float) and not np.isfinite(value):
            raise AdvancedPaceModelError("Residual diagnostic calculation overflow.")

    return result


def calculate_race_stability(
    evaluation: AdvancedPaceEvaluation,
) -> AdvancedPaceRaceStability:
    if not evaluation.races:
        raise AdvancedPaceModelError("Race stability requires race evaluations.")

    values = np.asarray(
        [race.metrics.mae_seconds for race in evaluation.races],
        dtype=np.float64,
    )

    if not np.isfinite(values).all() or np.any(values < 0):
        raise AdvancedPaceModelError("Invalid race stability metrics.")

    best = min(
        evaluation.races,
        key=lambda race: (
            race.metrics.mae_seconds,
            race.season,
            race.round_number,
        ),
    )

    worst = min(
        evaluation.races,
        key=lambda race: (
            -race.metrics.mae_seconds,
            race.season,
            race.round_number,
        ),
    )

    macro = evaluation.macro_mae_seconds

    ratio = worst.metrics.mae_seconds / macro if macro > 0 else None

    with np.errstate(
        over="ignore",
        invalid="ignore",
    ):
        result = AdvancedPaceRaceStability(
            race_count=evaluation.race_count,
            macro_mae_seconds=macro,
            macro_rmse_seconds=(evaluation.macro_rmse_seconds),
            best_race_mae_seconds=(best.metrics.mae_seconds),
            worst_race_mae_seconds=(worst.metrics.mae_seconds),
            median_race_mae_seconds=float(np.median(values)),
            race_mae_standard_deviation_seconds=float(np.std(values)),
            race_mae_p90_seconds=float(np.quantile(values, 0.90)),
            worst_race_season=worst.season,
            worst_race_round_number=(worst.round_number),
            best_race_season=best.season,
            best_race_round_number=(best.round_number),
            worst_to_macro_mae_ratio=ratio,
        )

    for value in result.payload().values():
        if isinstance(value, float) and not np.isfinite(value):
            raise AdvancedPaceModelError("Race stability calculation overflow.")

    return result


def diagnose_advanced_pace_model(
    model: AdvancedPaceModel,
    partition: RaceContextPartition,
) -> AdvancedPaceDiagnostics:
    if partition.name != "validation":
        raise AdvancedPaceModelError("Development diagnostics require validation data.")

    summary = model.fit_summary

    if summary.source_dataset_fingerprint != partition.dataset.source_dataset_fingerprint:
        raise AdvancedPaceModelError("Diagnostic source dataset mismatch.")

    if summary.training_partition_fingerprint == partition.fingerprint:
        raise AdvancedPaceModelError("Diagnostic partition matches training.")

    matrix = partition.matrix()

    predictions = model.predict(matrix.features)

    actual = np.asarray(
        matrix.target.to_numpy(),
        dtype=np.float64,
    )

    evaluation = evaluate_advanced_pace_partition(
        partition,
        predictions,
    )

    return AdvancedPaceDiagnostics(
        partition_name=partition.name,
        partition_fingerprint=partition.fingerprint,
        configuration_fingerprint=(model.config.fingerprint),
        training_partition_fingerprint=(summary.training_partition_fingerprint),
        residuals=calculate_residual_diagnostics(
            actual,
            predictions,
        ),
        stability=calculate_race_stability(evaluation),
    )
