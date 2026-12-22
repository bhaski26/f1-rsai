from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from f1_rsai.data.race_context_split import (
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_preprocessing import (
    FloatArray,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceMetrics:
    row_count: int
    mae_seconds: float
    rmse_seconds: float
    median_absolute_error_seconds: float
    mean_error_seconds: float
    maximum_absolute_error_seconds: float
    r2: float | None

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvancedRaceMetrics:
    season: int
    round_number: int
    metrics: AdvancedPaceMetrics

    def payload(self) -> dict[str, object]:
        return {
            "season": self.season,
            "round_number": self.round_number,
            "metrics": self.metrics.payload(),
        }


@dataclass(frozen=True, slots=True)
class AdvancedPaceEvaluation:
    partition_name: str
    partition_fingerprint: str
    overall: AdvancedPaceMetrics
    races: tuple[AdvancedRaceMetrics, ...]
    macro_mae_seconds: float
    macro_rmse_seconds: float

    @property
    def race_count(self) -> int:
        return len(self.races)

    def payload(self) -> dict[str, object]:
        return {
            "partition_name": self.partition_name,
            "partition_fingerprint": (self.partition_fingerprint),
            "race_count": self.race_count,
            "overall": self.overall.payload(),
            "macro_mae_seconds": self.macro_mae_seconds,
            "macro_rmse_seconds": self.macro_rmse_seconds,
            "races": [race.payload() for race in self.races],
        }


def calculate_advanced_pace_metrics(
    actual: FloatArray,
    predicted: FloatArray,
) -> AdvancedPaceMetrics:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    if (
        actual.ndim != 1
        or predicted.ndim != 1
        or actual.shape != predicted.shape
        or len(actual) == 0
    ):
        raise AdvancedPaceModelError("Invalid metric input dimensions.")

    if not (bool(np.isfinite(actual).all()) and bool(np.isfinite(predicted).all())):
        raise AdvancedPaceModelError("Metric inputs must be finite.")

    if bool((actual <= 0).any()) or bool((predicted <= 0).any()):
        raise AdvancedPaceModelError("Metric inputs must contain positive lap times.")

    with np.errstate(over="ignore", invalid="ignore"):
        residuals = predicted - actual
        absolute = np.abs(residuals)
        squared = np.square(residuals)

        total_variation = float(np.sum(np.square(actual - np.mean(actual))))

        squared_error = float(np.sum(squared))

        if not (math.isfinite(total_variation) and math.isfinite(squared_error)):
            raise AdvancedPaceModelError("Metric calculation overflow.")

        r2 = (
            1.0 - squared_error / total_variation
            if len(actual) > 1 and total_variation > 0
            else None
        )

        result = AdvancedPaceMetrics(
            row_count=len(actual),
            mae_seconds=float(np.mean(absolute)),
            rmse_seconds=float(np.sqrt(np.mean(squared))),
            median_absolute_error_seconds=float(np.median(absolute)),
            mean_error_seconds=float(np.mean(residuals)),
            maximum_absolute_error_seconds=float(np.max(absolute)),
            r2=r2,
        )

    for value in result.payload().values():
        if isinstance(value, float) and not math.isfinite(value):
            raise AdvancedPaceModelError("Metric calculation produced nonfinite values.")

    return result


def evaluate_advanced_pace_partition(
    partition: RaceContextPartition,
    predictions: FloatArray,
) -> AdvancedPaceEvaluation:
    matrix = partition.matrix()

    actual = np.asarray(matrix.target.to_numpy(), dtype=np.float64)

    predictions = np.asarray(
        predictions,
        dtype=np.float64,
    )

    overall = calculate_advanced_pace_metrics(
        actual,
        predictions,
    )

    seasons = matrix.identities["season"].to_numpy()
    rounds = matrix.identities["round_number"].to_numpy()

    race_metrics: list[AdvancedRaceMetrics] = []

    for season, round_number in partition.race_keys:
        mask = (seasons == season) & (rounds == round_number)

        metrics = calculate_advanced_pace_metrics(
            actual[mask],
            predictions[mask],
        )

        race_metrics.append(
            AdvancedRaceMetrics(
                season=season,
                round_number=round_number,
                metrics=metrics,
            )
        )

    if sum(race.metrics.row_count for race in race_metrics) != overall.row_count:
        raise AdvancedPaceModelError("Race metrics did not preserve all rows.")

    return AdvancedPaceEvaluation(
        partition_name=partition.name,
        partition_fingerprint=partition.fingerprint,
        overall=overall,
        races=tuple(race_metrics),
        macro_mae_seconds=float(np.mean([race.metrics.mae_seconds for race in race_metrics])),
        macro_rmse_seconds=float(np.mean([race.metrics.rmse_seconds for race in race_metrics])),
    )
