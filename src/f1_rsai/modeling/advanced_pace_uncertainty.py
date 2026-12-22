from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal

import numpy as np
import pandas as pd

from f1_rsai.data.race_context_split import (
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)
from f1_rsai.modeling.advanced_pace_preprocessing import (
    FloatArray,
)
from f1_rsai.modeling.advanced_pace_uncertainty_contract import (
    AdvancedPaceCalibrationMethod,
    AdvancedPaceCalibrationSummary,
    AdvancedPaceUncertaintyConfig,
)


def conformal_quantile_rank(
    score_count: int,
    coverage: float,
) -> int:
    if type(score_count) is not int or score_count < 1:
        raise AdvancedPaceModelError("At least one calibration score is required.")

    if (
        isinstance(coverage, bool)
        or not isinstance(coverage, (int, float))
        or not math.isfinite(coverage)
        or not 0 < coverage < 1
    ):
        raise AdvancedPaceModelError("Invalid nominal coverage.")

    rank = int(
        (Decimal(score_count + 1) * Decimal(str(coverage))).to_integral_value(
            rounding=ROUND_CEILING
        )
    )

    if rank > score_count:
        raise AdvancedPaceModelError(
            "Insufficient calibration scores for "
            f"coverage {coverage:.4f}: "
            f"rank {rank}, available {score_count}."
        )

    return rank


def conformal_absolute_quantile(
    scores: FloatArray,
    coverage: float,
) -> float:
    values = np.asarray(
        scores,
        dtype=np.float64,
    )

    if values.ndim != 1 or len(values) == 0:
        raise AdvancedPaceModelError("Calibration scores must be a nonempty vector.")

    if not bool(np.isfinite(values).all()) or bool((values < 0).any()):
        raise AdvancedPaceModelError("Calibration scores must be finite and nonnegative.")

    rank = conformal_quantile_rank(
        len(values),
        coverage,
    )

    ordered = np.sort(values)

    return float(ordered[rank - 1])


def absolute_residuals(
    actual: FloatArray,
    predicted: FloatArray,
) -> FloatArray:
    actual = np.asarray(actual, dtype=np.float64)

    predicted = np.asarray(
        predicted,
        dtype=np.float64,
    )

    if (
        actual.ndim != 1
        or predicted.ndim != 1
        or actual.shape != predicted.shape
        or len(actual) == 0
    ):
        raise AdvancedPaceModelError("Invalid residual input dimensions.")

    if not (bool(np.isfinite(actual).all()) and bool(np.isfinite(predicted).all())):
        raise AdvancedPaceModelError("Residual inputs must be finite.")

    if bool((actual <= 0).any()) or bool((predicted <= 0).any()):
        raise AdvancedPaceModelError("Residual inputs must contain positive lap times.")

    residuals = np.abs(actual - predicted)

    if not bool(np.isfinite(residuals).all()):
        raise AdvancedPaceModelError("Nonfinite absolute residuals.")

    return residuals


def race_maximum_scores(
    partition: RaceContextPartition,
    residuals: FloatArray,
) -> FloatArray:
    residuals = np.asarray(
        residuals,
        dtype=np.float64,
    )

    if residuals.shape != (partition.row_count,):
        raise AdvancedPaceModelError("Residual inventory does not match partition.")

    if not bool(np.isfinite(residuals).all()) or bool((residuals < 0).any()):
        raise AdvancedPaceModelError("Invalid race calibration residuals.")

    identities = partition.matrix().identities

    seasons = identities["season"].to_numpy()

    rounds = identities["round_number"].to_numpy()

    scores: list[float] = []

    counted_rows = 0

    for season, round_number in partition.race_keys:
        mask = (seasons == season) & (rounds == round_number)

        selected = residuals[mask]

        if len(selected) == 0:
            raise AdvancedPaceModelError("Race has no calibration residuals.")

        scores.append(float(np.max(selected)))

        counted_rows += len(selected)

    if counted_rows != partition.row_count:
        raise AdvancedPaceModelError("Race calibration row inventory mismatch.")

    return np.asarray(
        scores,
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class AdvancedPacePredictionIntervals:
    point: FloatArray
    lower: FloatArray
    upper: FloatArray
    nominal_coverage: float

    def __post_init__(self) -> None:
        if not (self.point.ndim == self.lower.ndim == self.upper.ndim == 1):
            raise AdvancedPaceModelError("Prediction intervals must be vectors.")

        if not (self.point.shape == self.lower.shape == self.upper.shape):
            raise AdvancedPaceModelError("Prediction interval shape mismatch.")

        if not all(
            bool(np.isfinite(values).all())
            for values in (
                self.point,
                self.lower,
                self.upper,
            )
        ):
            raise AdvancedPaceModelError("Prediction intervals must be finite.")

        if (
            bool((self.lower <= 0).any())
            or bool((self.lower > self.point).any())
            or bool((self.point > self.upper).any())
        ):
            raise AdvancedPaceModelError("Invalid prediction interval ordering.")

        if not (math.isfinite(self.nominal_coverage) and 0 < self.nominal_coverage < 1):
            raise AdvancedPaceModelError("Invalid interval nominal coverage.")

        for name in ("point", "lower", "upper"):
            values = np.array(
                getattr(self, name),
                dtype=np.float64,
                copy=True,
            )

            values.setflags(write=False)

            object.__setattr__(
                self,
                name,
                values,
            )

    @property
    def row_count(self) -> int:
        return len(self.point)

    @property
    def widths(self) -> FloatArray:
        return self.upper - self.lower


class AdvancedPaceCalibrator:
    """Calibrate a fixed model on a separate chronological partition."""

    def __init__(
        self,
        config: AdvancedPaceUncertaintyConfig | None = None,
    ) -> None:
        self.config = AdvancedPaceUncertaintyConfig() if config is None else config

        self._summary: AdvancedPaceCalibrationSummary | None = None

        self._model: AdvancedPaceModel | None = None

    @property
    def fitted(self) -> bool:
        return self._summary is not None

    @property
    def summary(self) -> AdvancedPaceCalibrationSummary:
        if self._summary is None:
            raise AdvancedPaceModelError("Uncertainty calibrator has not been fitted.")

        return self._summary

    def fit(
        self,
        model: AdvancedPaceModel,
        training: RaceContextPartition,
        calibration: RaceContextPartition,
    ) -> AdvancedPaceCalibrator:
        if self.fitted:
            raise AdvancedPaceModelError("Uncertainty calibrator is already fitted.")

        if not model.fitted:
            raise AdvancedPaceModelError("Calibration requires a fitted model.")

        if training.name != "train":
            raise AdvancedPaceModelError("Invalid calibration training partition.")

        if calibration.name not in (
            "validation",
            "calibration",
        ):
            raise AdvancedPaceModelError("Invalid calibration partition.")

        if model.fit_summary.training_partition_fingerprint != training.fingerprint:
            raise AdvancedPaceModelError("Model training provenance mismatch.")

        if model.fit_summary.configuration_fingerprint != model.config.fingerprint:
            raise AdvancedPaceModelError("Model configuration has changed.")

        if (
            training.dataset.source_dataset_fingerprint
            != calibration.dataset.source_dataset_fingerprint
        ):
            raise AdvancedPaceModelError("Calibration source dataset mismatch.")

        if training.dataset.feature_version != calibration.dataset.feature_version:
            raise AdvancedPaceModelError("Calibration feature version mismatch.")

        if set(training.race_keys).intersection(calibration.race_keys):
            raise AdvancedPaceModelError("Calibration race overlap.")

        if max(training.race_keys) >= min(calibration.race_keys):
            raise AdvancedPaceModelError("Calibration chronology violation.")

        if calibration.row_count < self.config.minimum_calibration_rows:
            raise AdvancedPaceModelError("Insufficient calibration rows.")

        if calibration.race_count < self.config.minimum_calibration_races:
            raise AdvancedPaceModelError("Insufficient calibration races.")

        predictions = model.predict_partition(calibration)

        actual = np.asarray(
            calibration.matrix().target.to_numpy(),
            dtype=np.float64,
        )

        residuals = absolute_residuals(
            actual,
            predictions,
        )

        if self.config.method is AdvancedPaceCalibrationMethod.RACE_MAXIMUM:
            scores = race_maximum_scores(
                calibration,
                residuals,
            )

        else:
            scores = residuals

        radius = conformal_absolute_quantile(
            scores,
            self.config.coverage,
        )

        summary = AdvancedPaceCalibrationSummary(
            configuration_fingerprint=(self.config.fingerprint),
            model_configuration_fingerprint=(model.config.fingerprint),
            model_training_partition_fingerprint=(training.fingerprint),
            calibration_partition_fingerprint=(calibration.fingerprint),
            source_dataset_fingerprint=(calibration.dataset.source_dataset_fingerprint),
            method=self.config.method,
            nominal_coverage=self.config.coverage,
            calibration_rows=calibration.row_count,
            calibration_races=calibration.race_count,
            calibration_score_count=len(scores),
            quantile_rank=conformal_quantile_rank(
                len(scores),
                self.config.coverage,
            ),
            interval_radius_seconds=radius,
            mean_absolute_residual_seconds=float(np.mean(residuals)),
            median_absolute_residual_seconds=float(np.median(residuals)),
            maximum_absolute_residual_seconds=float(np.max(residuals)),
        )

        self._summary = summary
        self._model = model

        return self

    def _validate_model(
        self,
        model: AdvancedPaceModel,
    ) -> None:
        summary = self.summary

        if model is not self._model:
            raise AdvancedPaceModelError("Calibration belongs to a different model instance.")

        if not model.fitted:
            raise AdvancedPaceModelError("Prediction requires a fitted model.")

        if self.config.fingerprint != summary.configuration_fingerprint:
            raise AdvancedPaceModelError("Uncertainty configuration has changed.")

        if model.config.fingerprint != summary.model_configuration_fingerprint:
            raise AdvancedPaceModelError("Calibrated model configuration mismatch.")

        if (
            model.fit_summary.training_partition_fingerprint
            != summary.model_training_partition_fingerprint
        ):
            raise AdvancedPaceModelError("Calibrated model training provenance mismatch.")

    def predict(
        self,
        model: AdvancedPaceModel,
        features: pd.DataFrame,
    ) -> AdvancedPacePredictionIntervals:
        self._validate_model(model)

        point = model.predict(features)

        radius = self.summary.interval_radius_seconds

        floor = np.minimum(
            point,
            self.config.minimum_lap_time_seconds,
        )

        lower = np.maximum(
            point - radius,
            floor,
        )

        with np.errstate(over="ignore"):
            upper = point + radius

        return AdvancedPacePredictionIntervals(
            point=point,
            lower=lower,
            upper=upper,
            nominal_coverage=(self.summary.nominal_coverage),
        )

    def predict_partition(
        self,
        model: AdvancedPaceModel,
        partition: RaceContextPartition,
    ) -> AdvancedPacePredictionIntervals:
        return self.predict(
            model,
            partition.matrix().features,
        )
