from __future__ import annotations

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from f1_rsai.modeling.dataset import (
    ModelingDataset,
    ModelingDatasetError,
)


class BaselineKind(StrEnum):
    LAST_LAP = "last_lap"
    ROLLING_MEAN_3 = "rolling_mean_3"
    ROLLING_MEAN_5 = "rolling_mean_5"
    ROLLING_MEDIAN_5 = "rolling_median_5"
    PERSONAL_BEST = "personal_best"
    TRAINING_MEDIAN = "training_median"


_FEATURE_COLUMNS = {
    BaselineKind.LAST_LAP: "current_lap_time_seconds",
    BaselineKind.ROLLING_MEAN_3: "rolling_mean_3",
    BaselineKind.ROLLING_MEAN_5: "rolling_mean_5",
    BaselineKind.ROLLING_MEDIAN_5: "rolling_median_5",
    BaselineKind.PERSONAL_BEST: "personal_best_so_far",
}


class BaselineRacePaceModel:
    """Deterministic next-lap prediction benchmark."""

    def __init__(self, kind: BaselineKind) -> None:
        self.kind = BaselineKind(kind)
        self._fitted = False
        self._training_median: float | None = None
        self._feature_names: tuple[str, ...] | None = None
        self._schema_version: str | None = None

    def fit(self, dataset: ModelingDataset) -> BaselineRacePaceModel:
        if dataset.sample_count == 0:
            raise ModelingDatasetError("Cannot fit an empty dataset.")

        if dataset.y.shape != (dataset.sample_count,):
            raise ModelingDatasetError("Invalid training target dimensions.")

        if not np.all(np.isfinite(dataset.y)) or np.any(dataset.y <= 0):
            raise ModelingDatasetError("Training targets must be finite and positive.")

        self._validate_matrix(dataset)

        if self.kind != BaselineKind.TRAINING_MEDIAN:
            required = (
                "current_lap_time_seconds",
                _FEATURE_COLUMNS[self.kind],
            )

            if any(column not in dataset.feature_names for column in required):
                raise ModelingDatasetError("Required baseline feature is missing.")

        self._training_median = float(np.median(dataset.y))
        self._feature_names = dataset.feature_names
        self._schema_version = dataset.feature_schema_version
        self._fitted = True

        return self

    @staticmethod
    def _validate_matrix(dataset: ModelingDataset) -> None:
        if dataset.X.shape != (
            dataset.sample_count,
            dataset.feature_count,
        ):
            raise ModelingDatasetError("Invalid predictor matrix dimensions.")

        if len(set(dataset.feature_names)) != dataset.feature_count:
            raise ModelingDatasetError("Duplicate predictor names.")

    def predict(
        self,
        dataset: ModelingDataset,
    ) -> NDArray[np.float64]:
        if not self._fitted:
            raise RuntimeError("Baseline model has not been fitted.")

        self._validate_matrix(dataset)

        if (
            dataset.feature_names != self._feature_names
            or dataset.feature_schema_version != self._schema_version
        ):
            raise ModelingDatasetError("Prediction feature contract differs from training.")

        if self.kind == BaselineKind.TRAINING_MEDIAN:
            if self._training_median is None:
                raise RuntimeError("Training median is unavailable.")

            predictions = np.full(
                dataset.sample_count,
                self._training_median,
                dtype=np.float64,
            )

        else:
            current_index = dataset.feature_names.index("current_lap_time_seconds")

            feature_index = dataset.feature_names.index(_FEATURE_COLUMNS[self.kind])

            current = dataset.X[:, current_index]
            selected = dataset.X[:, feature_index]

            predictions = np.where(
                np.isnan(selected),
                current,
                selected,
            ).astype(np.float64)

        if not np.all(np.isfinite(predictions)):
            raise ModelingDatasetError("Predictions must be finite.")

        if np.any(predictions <= 0):
            raise ModelingDatasetError("Predictions must be positive.")

        return predictions
