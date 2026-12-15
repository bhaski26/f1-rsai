from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from f1_rsai.features.schemas import (
    RACE_PACE_FEATURE_SCHEMA_VERSION,
    RACE_PACE_NUMERIC_FEATURE_COLUMNS,
    RacePaceTrainingRecord,
)


class ModelingDatasetError(ValueError):
    """Raised when a modeling dataset violates its contract."""


@dataclass(frozen=True, slots=True)
class SampleIdentity:
    season: int
    round: int
    driver_id: str
    lap_number: int
    target_lap_number: int


@dataclass(frozen=True, slots=True)
class ModelingDataset:
    X: NDArray[np.float64]
    y: NDArray[np.float64]
    identities: tuple[SampleIdentity, ...]
    feature_names: tuple[str, ...]
    feature_schema_version: str

    @property
    def sample_count(self) -> int:
        return len(self.identities)

    @property
    def feature_count(self) -> int:
        return len(self.feature_names)


class RacePaceDatasetBuilder:
    """Convert supervised feature records into model-ready arrays."""

    def build(
        self,
        records: Sequence[RacePaceTrainingRecord],
    ) -> ModelingDataset:
        if not records:
            raise ModelingDatasetError("Training records cannot be empty.")

        ordered = sorted(
            records,
            key=lambda row: (
                row.features.season,
                row.features.round,
                row.features.driver_id,
                row.features.lap_number,
            ),
        )

        feature_rows: list[list[float]] = []
        targets: list[float] = []
        identities: list[SampleIdentity] = []
        seen: set[tuple[int, int, str, int]] = set()

        for row in ordered:
            features = row.features
            target = row.target

            if features.feature_schema_version != RACE_PACE_FEATURE_SCHEMA_VERSION:
                raise ModelingDatasetError("Unsupported feature schema version.")

            key = (
                features.season,
                features.round,
                features.driver_id,
                features.lap_number,
            )

            if key in seen:
                raise ModelingDatasetError(f"Duplicate training sample: {key}")

            seen.add(key)

            if (
                target.season,
                target.round,
                target.driver_id,
                target.target_lap_number,
            ) != (
                features.season,
                features.round,
                features.driver_id,
                features.lap_number + 1,
            ):
                raise ModelingDatasetError(f"Invalid target alignment: {key}")

            values: list[float] = []

            for column in RACE_PACE_NUMERIC_FEATURE_COLUMNS:
                value = getattr(features, column)

                if value is None:
                    values.append(float("nan"))
                    continue

                if type(value) not in (int, float):
                    raise ModelingDatasetError(f"Non-numerical feature: {column}")

                numeric_value = float(value)

                if not math.isfinite(numeric_value):
                    raise ModelingDatasetError(f"Non-finite feature: {column}")

                values.append(numeric_value)

            target_value = float(target.target_lap_time_seconds)

            if not math.isfinite(target_value) or target_value <= 0:
                raise ModelingDatasetError(f"Invalid target value: {key}")

            feature_rows.append(values)
            targets.append(target_value)

            identities.append(
                SampleIdentity(
                    season=features.season,
                    round=features.round,
                    driver_id=features.driver_id,
                    lap_number=features.lap_number,
                    target_lap_number=target.target_lap_number,
                )
            )

        X = np.asarray(feature_rows, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)

        X.setflags(write=False)
        y.setflags(write=False)

        return ModelingDataset(
            X=X,
            y=y,
            identities=tuple(identities),
            feature_names=RACE_PACE_NUMERIC_FEATURE_COLUMNS,
            feature_schema_version=RACE_PACE_FEATURE_SCHEMA_VERSION,
        )
