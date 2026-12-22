from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)

FloatArray = npt.NDArray[np.float64]


def validated_feature_array(
    features: pd.DataFrame,
) -> FloatArray:
    if not isinstance(features, pd.DataFrame):
        raise AdvancedPaceModelError("Features must be a pandas DataFrame.")

    if tuple(features.columns) != RACE_CONTEXT_FEATURE_NAMES:
        raise AdvancedPaceModelError("Unexpected predictor schema or column order.")

    if features.columns.has_duplicates:
        raise AdvancedPaceModelError("Duplicate predictor columns.")

    try:
        values = features.to_numpy(
            dtype=np.float64,
            copy=True,
        )

    except (ValueError, TypeError) as error:
        raise AdvancedPaceModelError("Predictors must contain numeric values.") from error

    if bool(np.isinf(values).any()):
        raise AdvancedPaceModelError("Infinite predictor values are not permitted.")

    return values


@dataclass(frozen=True, slots=True)
class AdvancedPreprocessingState:
    feature_names: tuple[str, ...]
    medians: tuple[float, ...]
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    entirely_missing_features: tuple[str, ...]
    constant_features: tuple[str, ...]
    training_rows: int
    standardize: bool

    @property
    def input_width(self) -> int:
        return len(self.feature_names)

    @property
    def output_width(self) -> int:
        return self.input_width * 2

    @property
    def output_feature_names(self) -> tuple[str, ...]:
        return (
            *self.feature_names,
            *(f"{name}__missing" for name in self.feature_names),
        )


class AdvancedPacePreprocessor:
    """Learn preprocessing statistics exclusively from training rows."""

    def __init__(
        self,
        *,
        standardize: bool = False,
    ) -> None:
        if type(standardize) is not bool:
            raise AdvancedPaceModelError("standardize must be Boolean.")

        self.standardize = standardize
        self._state: AdvancedPreprocessingState | None = None

    @property
    def fitted(self) -> bool:
        return self._state is not None

    @property
    def state(self) -> AdvancedPreprocessingState:
        if self._state is None:
            raise AdvancedPaceModelError("Preprocessor has not been fitted.")

        return self._state

    def fit(
        self,
        features: pd.DataFrame,
    ) -> AdvancedPacePreprocessor:
        if self.fitted:
            raise AdvancedPaceModelError("Preprocessor is already fitted.")

        values = validated_feature_array(features)

        if len(values) == 0:
            raise AdvancedPaceModelError("Cannot fit preprocessing on empty data.")

        medians: list[float] = []
        entirely_missing: list[str] = []

        for index, name in enumerate(RACE_CONTEXT_FEATURE_NAMES):
            column = values[:, index]
            observed = column[~np.isnan(column)]

            if len(observed) == 0:
                medians.append(0.0)
                entirely_missing.append(name)

            else:
                medians.append(float(np.median(observed)))

        median_array = np.asarray(
            medians,
            dtype=np.float64,
        )

        imputed = np.where(
            np.isnan(values),
            median_array,
            values,
        )

        centers = np.mean(imputed, axis=0)
        raw_scales = np.std(imputed, axis=0)

        if not (bool(np.isfinite(centers).all()) and bool(np.isfinite(raw_scales).all())):
            raise AdvancedPaceModelError("Nonfinite preprocessing statistics.")

        constant_features = tuple(
            name for index, name in enumerate(RACE_CONTEXT_FEATURE_NAMES) if raw_scales[index] == 0
        )

        scales = np.where(
            raw_scales > 0,
            raw_scales,
            1.0,
        )

        self._state = AdvancedPreprocessingState(
            feature_names=RACE_CONTEXT_FEATURE_NAMES,
            medians=tuple(medians),
            centers=tuple(float(value) for value in centers),
            scales=tuple(float(value) for value in scales),
            entirely_missing_features=tuple(entirely_missing),
            constant_features=constant_features,
            training_rows=len(values),
            standardize=self.standardize,
        )

        return self

    def transform(
        self,
        features: pd.DataFrame,
    ) -> FloatArray:
        state = self.state

        values = validated_feature_array(features)
        missing = np.isnan(values)

        medians = np.asarray(
            state.medians,
            dtype=np.float64,
        )

        imputed = np.where(
            missing,
            medians,
            values,
        )

        if state.standardize:
            centers = np.asarray(
                state.centers,
                dtype=np.float64,
            )

            scales = np.asarray(
                state.scales,
                dtype=np.float64,
            )

            imputed = (imputed - centers) / scales

        # Predictors never observed during training cannot
        # acquire meaningful coefficients during inference.
        for name in state.entirely_missing_features:
            index = state.feature_names.index(name)

            imputed[:, index] = 0.0
            missing[:, index] = True

        transformed = np.concatenate(
            (
                imputed,
                missing.astype(np.float64),
            ),
            axis=1,
        )

        if not bool(np.isfinite(transformed).all()):
            raise AdvancedPaceModelError("Preprocessing produced nonfinite values.")

        return transformed

    def fit_transform(
        self,
        features: pd.DataFrame,
    ) -> FloatArray:
        self.fit(features)

        return self.transform(features)
