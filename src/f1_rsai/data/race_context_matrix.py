from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
    RaceContextFeatureDataset,
    RaceContextFeatureRow,
    RaceContextTrainingDataset,
)

RACE_CONTEXT_TARGET_NAME = "target_lap_time_seconds"

RACE_CONTEXT_IDENTITY_COLUMNS = (
    "session_key",
    "season",
    "round_number",
    "driver_id",
    "feature_lap_number",
    "target_lap_number",
    "prediction_at_seconds",
)


@dataclass(frozen=True, slots=True)
class RaceContextInferenceMatrix:
    features: pd.DataFrame
    identities: pd.DataFrame


@dataclass(frozen=True, slots=True)
class RaceContextTrainingMatrix:
    features: pd.DataFrame
    target: pd.Series[float]
    identities: pd.DataFrame


def _feature_frame(
    rows: tuple[RaceContextFeatureRow, ...],
) -> pd.DataFrame:
    return pd.DataFrame(
        [row.features.as_numeric_features() for row in rows],
        columns=list(RACE_CONTEXT_FEATURE_NAMES),
        dtype="float64",
    )


def _identity_frame(
    rows: tuple[RaceContextFeatureRow, ...],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "session_key": row.session.session_key,
                "season": row.session.race.season,
                "round_number": (row.session.race.round_number),
                "driver_id": row.driver_id,
                "feature_lap_number": (row.feature_lap_number),
                "target_lap_number": (row.target_lap_number),
                "prediction_at_seconds": (row.prediction_at_seconds),
            }
            for row in rows
        ],
        columns=list(RACE_CONTEXT_IDENTITY_COLUMNS),
    )


def build_inference_matrix(
    dataset: RaceContextFeatureDataset,
) -> RaceContextInferenceMatrix:
    return RaceContextInferenceMatrix(
        features=_feature_frame(dataset.rows),
        identities=_identity_frame(dataset.rows),
    )


def build_training_matrix(
    dataset: RaceContextTrainingDataset,
) -> RaceContextTrainingMatrix:
    rows = tuple(row.feature_row for row in dataset.rows)

    target = pd.Series(
        [row.target_lap_time_seconds for row in dataset.rows],
        name=RACE_CONTEXT_TARGET_NAME,
        dtype="float64",
    )

    return RaceContextTrainingMatrix(
        features=_feature_frame(rows),
        target=target,
        identities=_identity_frame(rows),
    )
