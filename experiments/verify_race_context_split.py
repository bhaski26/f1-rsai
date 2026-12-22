from __future__ import annotations

import json
from pathlib import Path

from f1_rsai.data.canonical_race import (
    RaceIdentity,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
    RaceContextFeatureRow,
    RaceContextFeatures,
    RaceContextTrainingDataset,
    RaceContextTrainingRow,
)
from f1_rsai.data.race_context_features import (
    RaceContextFeatureBuilder,
)
from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplitter,
    RaceContextExpandingWindowSplitter,
    RaceContextSplitError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_DIR = PROJECT_ROOT / "data" / "processed" / "fastf1" / "canonical"

DATASET_FINGERPRINT = "00f463636a1722e1864ae081282994be6403115e4812f377f7a2f7ed1af4a31b"


def make_synthetic_inventory() -> RaceContextTrainingDataset:
    rows: list[RaceContextTrainingRow] = []

    inventory = (
        (2023, 22),
        (2024, 24),
    )

    for season, race_count in inventory:
        for round_number in range(
            1,
            race_count + 1,
        ):
            session = SessionIdentity(
                race=RaceIdentity(
                    season=season,
                    round_number=round_number,
                )
            )

            for lap_number in range(1, 11):
                elapsed = float(lap_number * 90)

                features = RaceContextFeatures(
                    lap_number=lap_number,
                    current_lap_time_seconds=90.0,
                    personal_best_so_far=90.0,
                    delta_to_person_best=0.0,
                    consecutive_history_laps=lap_number,
                    compound=TyreCompound.MEDIUM,
                    current_pit_lap=False,
                    observed_pit_entries=0,
                    track_status_green=True,
                    track_status_yellow=False,
                    track_status_safety_car=False,
                    track_status_virtual_safety_car=False,
                    track_status_red=False,
                    track_status_unknown=False,
                    session_elapsed_seconds=elapsed,
                )

                feature_row = RaceContextFeatureRow(
                    session=session,
                    driver_id="synthetic_driver",
                    feature_lap_number=lap_number,
                    target_lap_number=lap_number + 1,
                    prediction_at_seconds=elapsed,
                    features=features,
                )

                rows.append(
                    RaceContextTrainingRow(
                        feature_row=feature_row,
                        target_lap_time_seconds=91.0,
                        target_completed_at_seconds=(elapsed + 91),
                    )
                )

    return RaceContextTrainingDataset(
        source_dataset_fingerprint="0" * 64,
        rows=tuple(rows),
    )


def main() -> None:
    print("=" * 70)
    print("RACE-LEVEL CHRONOLOGICAL SPLITTING")
    print("=" * 70)

    print("Execution mode: offline")
    print("Authentication required: no")

    splitter = RaceContextChronologicalSplitter()

    store = CanonicalRaceStore(CANONICAL_DIR)

    real_race = store.load(DATASET_FINGERPRINT)

    real_training = RaceContextFeatureBuilder().build_training(real_race)

    print()
    print("REAL DATASET COVERAGE")
    print("-" * 70)

    print(f"Real training rows: " f"{real_training.row_count}")

    print("Available real races: 1")

    insufficient_rejected = False

    try:
        splitter.split(real_training)

    except RaceContextSplitError as error:
        insufficient_rejected = "Insufficient historical races" in str(error)

        print(f"Expected rejection: {error}")

    print()
    print("SYNTHETIC INFRASTRUCTURE VERIFICATION")
    print("-" * 70)

    print("Synthetic rows are used only to test " "partitioning behavior.")

    print("No synthetic model performance " "or historical coverage is claimed.")

    synthetic = make_synthetic_inventory()

    holdout = splitter.split(synthetic)

    folds = RaceContextExpandingWindowSplitter().split(holdout)

    print()
    print("CHRONOLOGICAL HOLDOUT")
    print("-" * 70)

    print(
        json.dumps(
            holdout.summary(),
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("EXPANDING-WINDOW CROSS-VALIDATION")
    print("-" * 70)

    for fold in folds:
        print(
            f"Fold {fold.fold_number:02d} | "
            f"train races={fold.train.race_count:02d} | "
            f"validation races="
            f"{fold.validation.race_count:02d} | "
            f"validation race="
            f"{fold.validation.race_keys[0]}"
        )

    train_keys = set(holdout.train.race_keys)

    validation_keys = set(holdout.validation.race_keys)

    test_keys = set(holdout.test.race_keys)

    forbidden_cv_keys = validation_keys | test_keys

    original_row_keys = {row.feature_row.row_key for row in synthetic.rows}

    partition_row_keys = {
        row.feature_row.row_key
        for partition in holdout.partitions
        for row in partition.dataset.rows
    }

    matrices = [partition.matrix() for partition in holdout.partitions]

    reversed_dataset = synthetic.model_copy(update={"rows": tuple(reversed(synthetic.rows))})

    checks = {
        "real single-race dataset rejected": (insufficient_rejected),
        "synthetic race inventory preserved": (holdout.race_count == 46),
        "synthetic row inventory preserved": (holdout.row_count == 460),
        "training race allocation": (holdout.train.race_count == 34),
        "validation race allocation": (holdout.validation.race_count == 6),
        "test race allocation": (holdout.test.race_count == 6),
        "complete race isolation": (
            train_keys.isdisjoint(validation_keys)
            and train_keys.isdisjoint(test_keys)
            and validation_keys.isdisjoint(test_keys)
        ),
        "strict chronological ordering": (
            holdout.train.race_keys[-1] < holdout.validation.race_keys[0]
            and holdout.validation.race_keys[-1] < holdout.test.race_keys[0]
        ),
        "complete row identity preservation": (original_row_keys == partition_row_keys),
        "matrix predictor schema": all(
            tuple(matrix.features.columns) == RACE_CONTEXT_FEATURE_NAMES for matrix in matrices
        ),
        "matrix row alignment": all(
            len(matrix.features) == len(matrix.target) == len(matrix.identities)
            for matrix in matrices
        ),
        "cross-validation fold count": (len(folds) == 31),
        "cross-validation heldout isolation": all(
            forbidden_cv_keys.isdisjoint(fold.train.race_keys)
            and forbidden_cv_keys.isdisjoint(fold.validation.race_keys)
            for fold in folds
        ),
        "cross-validation chronology": all(
            fold.train.race_keys[-1] < fold.validation.race_keys[0] for fold in folds
        ),
        "deterministic split fingerprint": (
            splitter.split(synthetic).fingerprint == holdout.fingerprint
        ),
        "input ordering independence": (
            splitter.split(reversed_dataset).fingerprint == holdout.fingerprint
        ),
    }

    print()
    print("VERIFICATION")
    print("-" * 70)

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"

        print(f"{status} | {name}")

    print("-" * 70)

    print(f"Passed: " f"{sum(checks.values())}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)

    print("CHRONOLOGICAL SPLITTING: PASS")

    print()
    print("Real cross-race model evaluation remains " "pending historical acquisition.")


if __name__ == "__main__":
    main()
