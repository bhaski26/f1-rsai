from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from f1_rsai.data.canonical_race_quality import (
    CanonicalRaceQualityValidator,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
    RaceContextFeatureDataset,
    RaceContextTrainingDataset,
)
from f1_rsai.data.race_context_features import (
    RaceContextFeatureBuilder,
)
from f1_rsai.data.race_context_matrix import (
    build_inference_matrix,
    build_training_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_DIR = PROJECT_ROOT / "data" / "processed" / "fastf1" / "canonical"

DATASET_FINGERPRINT = "00f463636a1722e1864ae081282994be6403115e4812f377f7a2f7ed1af4a31b"


def main() -> None:
    print("=" * 70)
    print("RACE-CONTEXT FEATURE ENGINEERING")
    print("=" * 70)

    print("Execution mode: offline")
    print("Authentication required: no")

    store = CanonicalRaceStore(CANONICAL_DIR)

    dataset = store.load(DATASET_FINGERPRINT)

    quality = CanonicalRaceQualityValidator().validate(dataset)

    builder = RaceContextFeatureBuilder()

    features = builder.build_features(dataset)
    training = builder.build_training(dataset)

    inference_matrix = build_inference_matrix(features)

    training_matrix = build_training_matrix(training)

    print()
    print("DATASET")
    print("-" * 70)

    print(f"Session: {dataset.session.session_key}")
    print(f"Source laps: {dataset.lap_count}")
    print(f"Drivers: {dataset.driver_count}")

    print(f"Clean timed pairs: " f"{quality.clean_timed_pairs}")

    print()
    print("FEATURE COVERAGE")
    print("-" * 70)

    print(f"Inference rows: " f"{features.row_count}")

    print(f"Training rows: " f"{training.row_count}")

    print(f"Predictor count: " f"{len(RACE_CONTEXT_FEATURE_NAMES)}")

    print(f"Inference matrix: " f"{inference_matrix.features.shape}")

    print(f"Training matrix: " f"{training_matrix.features.shape}")

    missing_counts = training_matrix.features.isna().sum().to_dict()

    print()
    print("MISSING PREDICTORS")
    print("-" * 70)

    print(
        json.dumps(
            {str(name): int(count) for name, count in missing_counts.items()},
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("TARGET DISTRIBUTION")
    print("-" * 70)

    print(training_matrix.target.describe())

    print()
    print("TEMPORAL LEAKAGE VERIFICATION")
    print("-" * 70)

    cutoff = 25

    prefix = dataset.model_copy(
        update={"laps": tuple(lap for lap in dataset.laps if lap.lap_number <= cutoff)}
    )

    prefix_features = builder.build_features(prefix)

    expected_prefix = tuple(row for row in features.rows if row.feature_lap_number <= cutoff)

    numeric = training_matrix.features.to_numpy(dtype=float)

    feature_lookup = {row.row_key: row for row in features.rows}

    checks = {
        "source fingerprint": (features.source_dataset_fingerprint == DATASET_FINGERPRINT),
        "feature schema width": (
            inference_matrix.features.shape[1] == len(RACE_CONTEXT_FEATURE_NAMES)
        ),
        "training schema width": (
            training_matrix.features.shape[1] == len(RACE_CONTEXT_FEATURE_NAMES)
        ),
        "training candidate preservation": (training.row_count == quality.clean_timed_pairs),
        "training rows available": (training.row_count > 0),
        "target strictly after prediction": all(
            row.target_completed_at_seconds > row.feature_row.prediction_at_seconds
            for row in training.rows
        ),
        "next consecutive lap targets": all(
            row.feature_row.target_lap_number == row.feature_row.feature_lap_number + 1
            for row in training.rows
        ),
        "no infinite predictors": (not bool(np.isinf(numeric).any())),
        "finite positive targets": (
            bool(np.isfinite(training_matrix.target.to_numpy()).all())
            and bool((training_matrix.target > 0).all())
        ),
        "target excluded from predictors": (
            "target_lap_time_seconds" not in training_matrix.features.columns
        ),
        "weather alignment is backward only": all(
            row.features.weather_age_seconds is None
            or (0 <= row.features.weather_age_seconds <= 180)
            for row in features.rows
        ),
        "historical prefix invariance": (prefix_features.rows == expected_prefix),
        "training inference feature parity": all(
            feature_lookup[row.feature_row.row_key] == row.feature_row for row in training.rows
        ),
        "feature serialization": (
            RaceContextFeatureDataset.model_validate_json(features.model_dump_json()) == features
        ),
        "training serialization": (
            RaceContextTrainingDataset.model_validate_json(training.model_dump_json()) == training
        ),
        "deterministic reconstruction": (builder.build_training(dataset) == training),
    }

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"

        print(f"{status} | {name}")

    print("-" * 70)

    print(f"Passed: " f"{sum(checks.values())}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)

    print("RACE-CONTEXT FEATURE ENGINEERING: PASS")


if __name__ == "__main__":
    main()
