from __future__ import annotations

from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from f1_rsai.features.schemas import (
    RACE_PACE_FEATURE_SCHEMA_VERSION,
    RACE_PACE_NUMERIC_FEATURE_COLUMNS,
)
from f1_rsai.modeling.dataset import (
    ModelingDataset,
    ModelingDatasetError,
)


class RegressionModelKind(StrEnum):
    RIDGE = "ridge"
    RANDOM_FOREST = "random_forest"
    HIST_GRADIENT_BOOSTING = "hist_gradient_boosting"


class RacePaceRegressor:
    """Train a next-lap race pace regression model."""

    def __init__(
        self,
        kind: RegressionModelKind,
        *,
        random_state: int = 42,
    ) -> None:
        self.kind = RegressionModelKind(kind)
        self.random_state = random_state
        self._estimator: Any = None
        self._fitted = False

    def _build_estimator(self) -> Any:
        if self.kind == RegressionModelKind.RIDGE:
            return Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True,
                        ),
                    ),
                    ("scaler", StandardScaler()),
                    ("regressor", Ridge(alpha=10.0)),
                ]
            )

        if self.kind == RegressionModelKind.RANDOM_FOREST:
            return Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True,
                        ),
                    ),
                    (
                        "regressor",
                        RandomForestRegressor(
                            n_estimators=200,
                            max_depth=8,
                            min_samples_leaf=5,
                            random_state=self.random_state,
                            n_jobs=1,
                        ),
                    ),
                ]
            )

        if self.kind == RegressionModelKind.HIST_GRADIENT_BOOSTING:
            return HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=15,
                min_samples_leaf=15,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=self.random_state,
            )

        raise ValueError(f"Unsupported model: {self.kind}")

    @staticmethod
    def _validate_features(dataset: ModelingDataset) -> None:
        if dataset.sample_count == 0:
            raise ModelingDatasetError("Dataset cannot be empty.")

        if dataset.feature_schema_version != RACE_PACE_FEATURE_SCHEMA_VERSION:
            raise ModelingDatasetError("Unsupported feature schema version.")

        if dataset.feature_names != RACE_PACE_NUMERIC_FEATURE_COLUMNS:
            raise ModelingDatasetError("Unexpected predictor contract.")

        if dataset.X.shape != (
            dataset.sample_count,
            dataset.feature_count,
        ):
            raise ModelingDatasetError("Invalid predictor matrix dimensions.")

        if np.any(np.isinf(dataset.X)):
            raise ModelingDatasetError("Predictors cannot contain infinity.")

    def fit(
        self,
        dataset: ModelingDataset,
    ) -> RacePaceRegressor:
        self._validate_features(dataset)

        if dataset.y.shape != (dataset.sample_count,):
            raise ModelingDatasetError("Invalid target dimensions.")

        if not np.all(np.isfinite(dataset.y)) or np.any(dataset.y <= 0):
            raise ModelingDatasetError("Targets must be finite and positive.")

        estimator = self._build_estimator()
        estimator.fit(dataset.X, dataset.y)

        self._estimator = estimator
        self._fitted = True

        return self

    def predict(
        self,
        dataset: ModelingDataset,
    ) -> NDArray[np.float64]:
        if not self._fitted or self._estimator is None:
            raise RuntimeError("Model has not been fitted.")

        self._validate_features(dataset)

        predictions = np.asarray(
            self._estimator.predict(dataset.X),
            dtype=np.float64,
        )

        if predictions.shape != (dataset.sample_count,):
            raise ModelingDatasetError("Invalid prediction dimensions.")

        if not np.all(np.isfinite(predictions)):
            raise ModelingDatasetError("Predictions must be finite.")

        return predictions
