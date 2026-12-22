from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum

from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)

ADVANCED_PACE_UNCERTAINTY_VERSION = "1.0.0"


class AdvancedPaceCalibrationMethod(StrEnum):
    ROW_ABSOLUTE = "row_absolute"
    RACE_MAXIMUM = "race_maximum"


@dataclass(frozen=True, slots=True)
class AdvancedPaceUncertaintyConfig:
    coverage: float = 0.90

    method: AdvancedPaceCalibrationMethod = AdvancedPaceCalibrationMethod.ROW_ABSOLUTE

    minimum_calibration_rows: int = 30
    minimum_calibration_races: int = 1
    minimum_lap_time_seconds: float = 0.001

    def __post_init__(self) -> None:
        if (
            isinstance(self.coverage, bool)
            or not isinstance(self.coverage, (int, float))
            or not math.isfinite(self.coverage)
            or not 0 < self.coverage < 1
        ):
            raise AdvancedPaceModelError("Coverage must be finite and between zero and one.")

        if not isinstance(
            self.method,
            AdvancedPaceCalibrationMethod,
        ):
            raise AdvancedPaceModelError("Invalid calibration method.")

        for name in (
            "minimum_calibration_rows",
            "minimum_calibration_races",
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 1:
                raise AdvancedPaceModelError(f"{name} must be a positive integer.")

        value = self.minimum_lap_time_seconds

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise AdvancedPaceModelError("Minimum lap time must be finite and positive.")

    @property
    def alpha(self) -> float:
        return 1.0 - self.coverage

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = asdict(self)

        payload["method"] = self.method.value

        payload["uncertainty_version"] = ADVANCED_PACE_UNCERTAINTY_VERSION

        return payload

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.payload(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class AdvancedPaceCalibrationSummary:
    configuration_fingerprint: str
    model_configuration_fingerprint: str
    model_training_partition_fingerprint: str
    calibration_partition_fingerprint: str
    source_dataset_fingerprint: str

    method: AdvancedPaceCalibrationMethod

    nominal_coverage: float

    calibration_rows: int
    calibration_races: int
    calibration_score_count: int

    quantile_rank: int

    interval_radius_seconds: float

    mean_absolute_residual_seconds: float
    median_absolute_residual_seconds: float
    maximum_absolute_residual_seconds: float

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = asdict(self)

        payload["method"] = self.method.value

        return payload
