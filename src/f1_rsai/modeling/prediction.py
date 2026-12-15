from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from f1_rsai.features.schemas import (
    RACE_PACE_FEATURE_SCHEMA_VERSION,
    RACE_PACE_NUMERIC_FEATURE_COLUMNS,
    RacePaceFeatureRecord,
)
from f1_rsai.modeling.baselines import BaselineRacePaceModel
from f1_rsai.modeling.dataset import (
    ModelingDataset,
    ModelingDatasetError,
    SampleIdentity,
)
from f1_rsai.modeling.training import RacePaceRegressor


@dataclass(frozen=True, slots=True)
class RacePacePrediction:
    season: int
    round: int
    driver_id: str
    current_lap_number: int
    target_lap_number: int
    predicted_lap_time_seconds: float
    model_name: str


class RacePacePredictor:
    """Generate next-lap predictions without observed future targets."""

    def __init__(
        self,
        model: BaselineRacePaceModel | RacePaceRegressor,
    ) -> None:
        self.model = model

    def predict(
        self,
        records: Sequence[RacePaceFeatureRecord],
    ) -> list[RacePacePrediction]:
        if not records:
            return []

        rows: list[list[float]] = []
        identities: list[SampleIdentity] = []
        seen: set[tuple[int, int, str, int]] = set()

        for record in records:
            if record.feature_schema_version != RACE_PACE_FEATURE_SCHEMA_VERSION:
                raise ModelingDatasetError("Unsupported feature schema version.")

            key = (
                record.season,
                record.round,
                record.driver_id,
                record.lap_number,
            )

            if key in seen:
                raise ModelingDatasetError(f"Duplicate inference sample: {key}")

            seen.add(key)

            values: list[float] = []

            for column in RACE_PACE_NUMERIC_FEATURE_COLUMNS:
                value = getattr(record, column)

                if value is None:
                    values.append(float("nan"))
                    continue

                if type(value) not in (int, float):
                    raise ModelingDatasetError(f"Non-numerical predictor: {column}")

                numeric = float(value)

                if not math.isfinite(numeric):
                    raise ModelingDatasetError(f"Non-finite predictor: {column}")

                values.append(numeric)

            rows.append(values)

            identities.append(
                SampleIdentity(
                    season=record.season,
                    round=record.round,
                    driver_id=record.driver_id,
                    lap_number=record.lap_number,
                    target_lap_number=record.lap_number + 1,
                )
            )

        X = np.asarray(rows, dtype=np.float64)

        # Internal adapter for the existing model interface.
        # Prediction methods consume X, not y.
        y = np.full(len(records), np.nan, dtype=np.float64)

        X.setflags(write=False)
        y.setflags(write=False)

        dataset = ModelingDataset(
            X=X,
            y=y,
            identities=tuple(identities),
            feature_names=RACE_PACE_NUMERIC_FEATURE_COLUMNS,
            feature_schema_version=RACE_PACE_FEATURE_SCHEMA_VERSION,
        )

        predictions = self.model.predict(dataset)

        if predictions.shape != (len(records),):
            raise ModelingDatasetError("Invalid inference prediction dimensions.")

        if not np.all(np.isfinite(predictions)) or np.any(predictions <= 0):
            raise ModelingDatasetError("Predicted lap times must be finite and positive.")

        return [
            RacePacePrediction(
                season=identity.season,
                round=identity.round,
                driver_id=identity.driver_id,
                current_lap_number=identity.lap_number,
                target_lap_number=identity.target_lap_number,
                predicted_lap_time_seconds=float(prediction),
                model_name=self.model.kind.value,
            )
            for identity, prediction in zip(
                identities,
                predictions,
                strict=True,
            )
        ]
