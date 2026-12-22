from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from f1_rsai.data.race_context_split import (
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    group_evaluation_rows,
    make_evaluation_partition,
)
from f1_rsai.modeling.advanced_pace_interval_metrics import (
    AdvancedPaceIntervalEvaluation,
    evaluate_interval_partition,
)
from f1_rsai.modeling.advanced_pace_metrics import (
    AdvancedPaceEvaluation,
    evaluate_advanced_pace_partition,
)
from f1_rsai.modeling.advanced_pace_preprocessing import (
    FloatArray,
)
from f1_rsai.modeling.advanced_pace_uncertainty import (
    AdvancedPacePredictionIntervals,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceSeasonEvaluation:
    season: int

    point: AdvancedPaceEvaluation

    intervals: AdvancedPaceIntervalEvaluation

    @property
    def row_count(self) -> int:
        return self.point.overall.row_count

    @property
    def race_count(self) -> int:
        return self.point.race_count

    def payload(self) -> dict[str, object]:
        return {
            "season": self.season,
            "row_count": self.row_count,
            "race_count": self.race_count,
            "point": self.point.payload(),
            "intervals": self.intervals.payload(),
        }


def evaluate_seasons(
    partition: RaceContextPartition,
    predictions: FloatArray,
    intervals: AdvancedPacePredictionIntervals,
) -> tuple[AdvancedPaceSeasonEvaluation, ...]:
    predictions = np.asarray(
        predictions,
        dtype=np.float64,
    )

    if predictions.shape != (partition.row_count,):
        raise AdvancedPaceModelError("Season prediction inventory mismatch.")

    if not np.array_equal(
        predictions,
        intervals.point,
    ):
        raise AdvancedPaceModelError("Season point and interval predictions differ.")

    groups = group_evaluation_rows(partition.dataset)

    row_indices = {
        row.feature_row.row_key: index for index, row in enumerate(partition.dataset.rows)
    }

    results: list[AdvancedPaceSeasonEvaluation] = []

    for season in partition.seasons:
        keys = tuple(key for key in partition.race_keys if key[0] == season)

        subset = make_evaluation_partition(
            partition.name,
            keys,
            groups,
            partition.dataset,
        )

        indices = np.asarray(
            [row_indices[row.feature_row.row_key] for row in subset.dataset.rows],
            dtype=np.int64,
        )

        selected = predictions[indices]

        selected_intervals = AdvancedPacePredictionIntervals(
            point=intervals.point[indices],
            lower=intervals.lower[indices],
            upper=intervals.upper[indices],
            nominal_coverage=(intervals.nominal_coverage),
        )

        results.append(
            AdvancedPaceSeasonEvaluation(
                season=season,
                point=evaluate_advanced_pace_partition(
                    subset,
                    selected,
                ),
                intervals=evaluate_interval_partition(
                    subset,
                    selected_intervals,
                ),
            )
        )

    if sum(result.row_count for result in results) != partition.row_count:
        raise AdvancedPaceModelError("Season evaluation row inventory mismatch.")

    if sum(result.race_count for result in results) != partition.race_count:
        raise AdvancedPaceModelError("Season evaluation race inventory mismatch.")

    return tuple(results)
