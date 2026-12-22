from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Protocol, cast

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge

from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
)
from f1_rsai.data.race_context_matrix import (
    RaceContextTrainingMatrix,
)
from f1_rsai.data.race_context_split import (
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_preprocessing import (
    AdvancedPacePreprocessor,
    AdvancedPreprocessingState,
    FloatArray,
    validated_feature_array,
)


class _Regressor(Protocol):
    def fit(
        self,
        X: FloatArray,
        y: FloatArray,
        sample_weight: FloatArray | None = None,
    ) -> object: ...

    def predict(
        self,
        X: FloatArray,
    ) -> FloatArray: ...


_BASELINE_KINDS = {
    AdvancedPaceModelKind.LAST_LAP,
    AdvancedPaceModelKind.ROLLING_MEDIAN,
}


@dataclass(frozen=True, slots=True)
class AdvancedPaceFitSummary:
    model_kind: AdvancedPaceModelKind
    configuration_fingerprint: str
    training_partition_fingerprint: str
    source_dataset_fingerprint: str
    training_rows: int
    training_races: int
    feature_count: int
    transformed_feature_count: int
    race_balanced_weights: bool
    minimum_target_seconds: float
    maximum_target_seconds: float
    mean_target_seconds: float

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = asdict(self)

        payload["model_kind"] = self.model_kind.value

        return payload


def race_balanced_sample_weights(
    identities: pd.DataFrame,
) -> FloatArray:
    required = {"season", "round_number"}

    if not required.issubset(identities.columns):
        raise AdvancedPaceModelError("Race identity columns are missing.")

    if len(identities) == 0:
        raise AdvancedPaceModelError("Cannot weight an empty training dataset.")

    keys: list[tuple[int, int]] = []

    for season, round_number in zip(
        identities["season"],
        identities["round_number"],
        strict=True,
    ):
        try:
            season_value = int(season)
            round_value = int(round_number)

        except (ValueError, TypeError, OverflowError) as error:
            raise AdvancedPaceModelError("Invalid race identity.") from error

        if (
            isinstance(season, bool)
            or isinstance(round_number, bool)
            or season_value != season
            or round_value != round_number
            or season_value < 1950
            or round_value < 1
        ):
            raise AdvancedPaceModelError("Invalid race identity.")

        keys.append((season_value, round_value))

    counts = Counter(keys)

    total_rows = len(keys)
    total_races = len(counts)

    return np.asarray(
        [total_rows / (total_races * counts[key]) for key in keys],
        dtype=np.float64,
    )


def _validated_targets(
    matrix: RaceContextTrainingMatrix,
) -> FloatArray:
    if not (len(matrix.features) == len(matrix.target) == len(matrix.identities)):
        raise AdvancedPaceModelError("Training matrix row alignment mismatch.")

    if not (
        matrix.features.index.equals(matrix.target.index)
        and matrix.features.index.equals(matrix.identities.index)
    ):
        raise AdvancedPaceModelError("Training matrix index alignment mismatch.")

    targets = matrix.target.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    if targets.ndim != 1:
        raise AdvancedPaceModelError("Training targets must be one-dimensional.")

    if not bool(np.isfinite(targets).all()):
        raise AdvancedPaceModelError("Training targets contain nonfinite values.")

    if bool((targets <= 0).any()):
        raise AdvancedPaceModelError("Training targets must be positive.")

    return np.asarray(targets, dtype=np.float64)


def _create_regressor(
    config: AdvancedPaceModelConfig,
) -> _Regressor:
    kind = config.kind

    if kind is AdvancedPaceModelKind.RIDGE:
        return cast(
            _Regressor,
            Ridge(alpha=config.ridge_alpha),
        )

    if kind is AdvancedPaceModelKind.RANDOM_FOREST:
        return cast(
            _Regressor,
            RandomForestRegressor(
                n_estimators=config.n_estimators,
                max_depth=config.max_depth,
                min_samples_leaf=config.min_samples_leaf,
                random_state=config.random_state,
                n_jobs=1,
            ),
        )

    if kind is AdvancedPaceModelKind.EXTRA_TREES:
        return cast(
            _Regressor,
            ExtraTreesRegressor(
                n_estimators=config.n_estimators,
                max_depth=config.max_depth,
                min_samples_leaf=config.min_samples_leaf,
                random_state=config.random_state,
                n_jobs=1,
            ),
        )

    if kind is AdvancedPaceModelKind.HIST_GRADIENT_BOOSTING:
        return cast(
            _Regressor,
            HistGradientBoostingRegressor(
                learning_rate=config.learning_rate,
                max_iter=config.max_iter,
                max_leaf_nodes=config.max_leaf_nodes,
                max_depth=config.max_depth,
                min_samples_leaf=config.min_samples_leaf,
                l2_regularization=config.l2_regularization,
                random_state=config.random_state,
                early_stopping=False,
            ),
        )

    raise AdvancedPaceModelError(f"Unsupported learned model: {kind.value}.")


def _current_lap_times(
    values: FloatArray,
) -> FloatArray:
    index = RACE_CONTEXT_FEATURE_NAMES.index("current_lap_time_seconds")

    current = values[:, index]

    if not bool(np.isfinite(current).all()) or bool((current <= 0).any()):
        raise AdvancedPaceModelError("Invalid current lap timing values.")

    return current


class AdvancedPaceModel:
    """Train and predict next-lap pace."""

    def __init__(
        self,
        config: AdvancedPaceModelConfig,
    ) -> None:
        self.config = config

        self._preprocessor: AdvancedPacePreprocessor | None = None
        self._estimator: _Regressor | None = None
        self._fit_summary: AdvancedPaceFitSummary | None = None

    @property
    def fitted(self) -> bool:
        return self._fit_summary is not None

    @property
    def fit_summary(self) -> AdvancedPaceFitSummary:
        if self._fit_summary is None:
            raise AdvancedPaceModelError("Model has not been fitted.")

        return self._fit_summary

    @property
    def preprocessing_state(
        self,
    ) -> AdvancedPreprocessingState | None:
        if self._preprocessor is None:
            return None

        return self._preprocessor.state

    @property
    def is_baseline(self) -> bool:
        return self.config.kind in _BASELINE_KINDS

    def fit(
        self,
        partition: RaceContextPartition,
    ) -> AdvancedPaceModel:
        if self.fitted:
            raise AdvancedPaceModelError("Model is already fitted.")

        if partition.name != "train":
            raise AdvancedPaceModelError("Model fitting requires a training partition.")

        if partition.row_count < self.config.minimum_training_rows:
            raise AdvancedPaceModelError("Insufficient training rows.")

        matrix = partition.matrix()

        values = validated_feature_array(matrix.features)
        targets = _validated_targets(matrix)

        _current_lap_times(values)

        preprocessor = None
        estimator = None

        transformed_width = len(RACE_CONTEXT_FEATURE_NAMES)

        if not self.is_baseline:
            preprocessor = AdvancedPacePreprocessor(
                standardize=(self.config.kind is AdvancedPaceModelKind.RIDGE)
            )

            transformed = preprocessor.fit_transform(matrix.features)

            transformed_width = transformed.shape[1]

            weights = (
                race_balanced_sample_weights(matrix.identities)
                if self.config.race_balanced_weights
                else None
            )

            estimator = _create_regressor(self.config)

            estimator.fit(
                transformed,
                targets,
                sample_weight=weights,
            )

        summary = AdvancedPaceFitSummary(
            model_kind=self.config.kind,
            configuration_fingerprint=(self.config.fingerprint),
            training_partition_fingerprint=(partition.fingerprint),
            source_dataset_fingerprint=(partition.dataset.source_dataset_fingerprint),
            training_rows=partition.row_count,
            training_races=partition.race_count,
            feature_count=len(RACE_CONTEXT_FEATURE_NAMES),
            transformed_feature_count=transformed_width,
            race_balanced_weights=(self.config.race_balanced_weights and not self.is_baseline),
            minimum_target_seconds=float(np.min(targets)),
            maximum_target_seconds=float(np.max(targets)),
            mean_target_seconds=float(np.mean(targets)),
        )

        self._preprocessor = preprocessor
        self._estimator = estimator
        self._fit_summary = summary

        return self

    def _baseline_predictions(
        self,
        values: FloatArray,
    ) -> FloatArray:
        current = _current_lap_times(values)

        if self.config.kind is AdvancedPaceModelKind.LAST_LAP:
            return current.copy()

        median_index = RACE_CONTEXT_FEATURE_NAMES.index("rolling_median_5")

        medians = values[:, median_index]

        return np.where(
            np.isnan(medians),
            current,
            medians,
        )

    def predict(
        self,
        features: pd.DataFrame,
    ) -> FloatArray:
        if not self.fitted:
            raise AdvancedPaceModelError("Model has not been fitted.")

        values = validated_feature_array(features)

        if len(values) == 0:
            return np.empty(0, dtype=np.float64)

        _current_lap_times(values)

        if self.is_baseline:
            predictions = self._baseline_predictions(values)

        else:
            if self._preprocessor is None or self._estimator is None:
                raise AdvancedPaceModelError("Learned model state is incomplete.")

            transformed = self._preprocessor.transform(features)

            predictions = np.asarray(
                self._estimator.predict(transformed),
                dtype=np.float64,
            )

        if predictions.shape != (len(features),):
            raise AdvancedPaceModelError("Unexpected prediction dimensions.")

        if not bool(np.isfinite(predictions).all()):
            raise AdvancedPaceModelError("Model produced nonfinite predictions.")

        if bool((predictions <= 0).any()):
            raise AdvancedPaceModelError("Model produced nonpositive lap times.")

        return predictions

    def predict_partition(
        self,
        partition: RaceContextPartition,
    ) -> FloatArray:
        matrix = partition.matrix()

        return self.predict(matrix.features)
