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
from f1_rsai.modeling.advanced_pace_uncertainty import (
    AdvancedPacePredictionIntervals,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceIntervalMetrics:
    row_count: int
    nominal_coverage: float
    empirical_coverage: float
    coverage_error: float

    covered_rows: int
    below_interval_rows: int
    above_interval_rows: int

    mean_width_seconds: float
    median_width_seconds: float
    maximum_width_seconds: float

    mean_interval_score: float

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvancedPaceRaceIntervalMetrics:
    season: int
    round_number: int

    metrics: AdvancedPaceIntervalMetrics

    @property
    def completely_covered(self) -> bool:
        return self.metrics.covered_rows == self.metrics.row_count

    def payload(self) -> dict[str, object]:
        return {
            "season": self.season,
            "round_number": self.round_number,
            "completely_covered": self.completely_covered,
            "metrics": self.metrics.payload(),
        }


@dataclass(frozen=True, slots=True)
class AdvancedPaceIntervalEvaluation:
    partition_name: str
    partition_fingerprint: str

    overall: AdvancedPaceIntervalMetrics

    races: tuple[AdvancedPaceRaceIntervalMetrics, ...]

    macro_coverage: float
    macro_mean_width_seconds: float
    complete_race_coverage: float

    @property
    def race_count(self) -> int:
        return len(self.races)

    def payload(self) -> dict[str, object]:
        return {
            "partition_name": self.partition_name,
            "partition_fingerprint": (self.partition_fingerprint),
            "race_count": self.race_count,
            "overall": self.overall.payload(),
            "macro_coverage": self.macro_coverage,
            "macro_mean_width_seconds": (self.macro_mean_width_seconds),
            "complete_race_coverage": (self.complete_race_coverage),
            "races": [race.payload() for race in self.races],
        }


def calculate_interval_metrics(
    actual: FloatArray,
    intervals: AdvancedPacePredictionIntervals,
) -> AdvancedPaceIntervalMetrics:
    actual = np.asarray(
        actual,
        dtype=np.float64,
    )

    if actual.ndim != 1 or len(actual) == 0 or actual.shape != intervals.point.shape:
        raise AdvancedPaceModelError("Invalid interval evaluation dimensions.")

    if not bool(np.isfinite(actual).all()) or bool((actual <= 0).any()):
        raise AdvancedPaceModelError("Invalid interval evaluation targets.")

    below = actual < intervals.lower

    above = actual > intervals.upper

    covered = ~(below | above)

    widths = intervals.widths

    alpha = 1.0 - intervals.nominal_coverage

    with np.errstate(
        over="ignore",
        invalid="ignore",
    ):
        penalties = (
            widths
            + (2.0 / alpha)
            * np.maximum(
                intervals.lower - actual,
                0.0,
            )
            + (2.0 / alpha)
            * np.maximum(
                actual - intervals.upper,
                0.0,
            )
        )

    if not bool(np.isfinite(penalties).all()):
        raise AdvancedPaceModelError("Interval score calculation overflow.")

    empirical_coverage = float(np.mean(covered))

    result = AdvancedPaceIntervalMetrics(
        row_count=len(actual),
        nominal_coverage=intervals.nominal_coverage,
        empirical_coverage=empirical_coverage,
        coverage_error=(empirical_coverage - intervals.nominal_coverage),
        covered_rows=int(np.sum(covered)),
        below_interval_rows=int(np.sum(below)),
        above_interval_rows=int(np.sum(above)),
        mean_width_seconds=float(np.mean(widths)),
        median_width_seconds=float(np.median(widths)),
        maximum_width_seconds=float(np.max(widths)),
        mean_interval_score=float(np.mean(penalties)),
    )

    for value in result.payload().values():
        if isinstance(value, float) and not math.isfinite(value):
            raise AdvancedPaceModelError("Nonfinite interval evaluation metric.")

    return result


def evaluate_interval_partition(
    partition: RaceContextPartition,
    intervals: AdvancedPacePredictionIntervals,
) -> AdvancedPaceIntervalEvaluation:
    matrix = partition.matrix()

    actual = np.asarray(
        matrix.target.to_numpy(),
        dtype=np.float64,
    )

    overall = calculate_interval_metrics(
        actual,
        intervals,
    )

    seasons = matrix.identities["season"].to_numpy()

    rounds = matrix.identities["round_number"].to_numpy()

    races: list[AdvancedPaceRaceIntervalMetrics] = []

    for season, round_number in partition.race_keys:
        mask = (seasons == season) & (rounds == round_number)

        selected = AdvancedPacePredictionIntervals(
            point=intervals.point[mask],
            lower=intervals.lower[mask],
            upper=intervals.upper[mask],
            nominal_coverage=(intervals.nominal_coverage),
        )

        metrics = calculate_interval_metrics(
            actual[mask],
            selected,
        )

        races.append(
            AdvancedPaceRaceIntervalMetrics(
                season=season,
                round_number=round_number,
                metrics=metrics,
            )
        )

    if sum(race.metrics.row_count for race in races) != overall.row_count:
        raise AdvancedPaceModelError("Interval evaluation row inventory mismatch.")

    return AdvancedPaceIntervalEvaluation(
        partition_name=partition.name,
        partition_fingerprint=partition.fingerprint,
        overall=overall,
        races=tuple(races),
        macro_coverage=float(np.mean([race.metrics.empirical_coverage for race in races])),
        macro_mean_width_seconds=float(
            np.mean([race.metrics.mean_width_seconds for race in races])
        ),
        complete_race_coverage=float(np.mean([race.completely_covered for race in races])),
    )
