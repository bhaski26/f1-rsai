from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    sample_count: int
    mae: float
    rmse: float
    median_absolute_error: float
    r2: float | None
    mean_error: float
    maximum_absolute_error: float


def evaluate_regression(
    actual: NDArray[np.float64],
    predicted: NDArray[np.float64],
) -> RegressionMetrics:
    """Evaluate next-lap regression predictions in seconds."""

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Actual and predicted values must be one-dimensional.")

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted shapes must match.")

    if actual.size == 0:
        raise ValueError("Evaluation arrays cannot be empty.")

    if not np.all(np.isfinite(actual)):
        raise ValueError("Actual values must be finite.")

    if not np.all(np.isfinite(predicted)):
        raise ValueError("Predictions must be finite.")

    if np.any(actual <= 0):
        raise ValueError("Actual lap times must be positive.")

    errors = predicted - actual
    absolute_errors = np.abs(errors)
    squared_errors = np.square(errors)

    mae = float(np.mean(absolute_errors))
    rmse = math.sqrt(float(np.mean(squared_errors)))
    median_absolute_error = float(np.median(absolute_errors))
    mean_error = float(np.mean(errors))
    maximum_absolute_error = float(np.max(absolute_errors))

    residual_sum = float(np.sum(squared_errors))

    total_sum = float(np.sum(np.square(actual - np.mean(actual))))

    r2: float | None = None

    if actual.size >= 2 and total_sum > 0:
        r2 = 1.0 - residual_sum / total_sum

    return RegressionMetrics(
        sample_count=int(actual.size),
        mae=mae,
        rmse=rmse,
        median_absolute_error=median_absolute_error,
        r2=r2,
        mean_error=mean_error,
        maximum_absolute_error=maximum_absolute_error,
    )


def calculate_mae_improvement(
    baseline_mae: float,
    model_mae: float,
) -> float | None:
    """Return percentage improvement relative to a reference MAE."""

    if (
        not math.isfinite(baseline_mae)
        or not math.isfinite(model_mae)
        or baseline_mae < 0
        or model_mae < 0
    ):
        raise ValueError("MAE values must be finite and non-negative.")

    if baseline_mae == 0:
        return None

    return (baseline_mae - model_mae) / baseline_mae * 100.0
