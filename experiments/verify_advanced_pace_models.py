from __future__ import annotations

import json
from pathlib import Path

import numpy as np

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
from f1_rsai.data.race_context_matrix import (
    build_training_matrix,
)
from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplitter,
    RaceContextSplitError,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_preprocessing import (
    AdvancedPacePreprocessor,
)
from f1_rsai.modeling.advanced_pace_training import (
    AdvancedPaceTrainer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_DIR = PROJECT_ROOT / "data" / "processed" / "fastf1" / "canonical"

DATASET_FINGERPRINT = "00f463636a1722e1864ae081282994be6403115e4812f377f7a2f7ed1af4a31b"


def make_synthetic_dataset() -> RaceContextTrainingDataset:
    rows: list[RaceContextTrainingRow] = []

    for race_index in range(10):
        session = SessionIdentity(
            race=RaceIdentity(
                season=2023 + race_index // 5,
                round_number=race_index % 5 + 1,
            )
        )

        for driver in range(1, 4):
            elapsed = 0.0

            for lap in range(1, 26):
                pace = 90.0 + race_index * 0.3 + driver * 0.2 + lap * 0.09

                elapsed += pace

                features = RaceContextFeatures(
                    lap_number=lap,
                    current_lap_time_seconds=pace,
                    rolling_median_5=(pace - 0.18 if lap >= 5 else None),
                    personal_best_so_far=(pace - (lap - 1) * 0.09),
                    delta_to_person_best=((lap - 1) * 0.09),
                    consecutive_history_laps=lap,
                    current_position=driver,
                    stint_number=1,
                    tyre_age_laps=lap,
                    observed_stint_laps=lap,
                    compound=TyreCompound.MEDIUM,
                    current_pit_lap=False,
                    observed_pit_entries=0,
                    track_status_green=True,
                    track_status_yellow=False,
                    track_status_safety_car=False,
                    track_status_virtual_safety_car=False,
                    track_status_red=False,
                    track_status_unknown=False,
                    air_temperature_celsius=(20.0 + race_index),
                    track_temperature_celsius=(35.0 + race_index),
                    session_elapsed_seconds=elapsed,
                )

                feature_row = RaceContextFeatureRow(
                    session=session,
                    driver_id=f"synthetic_{driver}",
                    feature_lap_number=lap,
                    target_lap_number=lap + 1,
                    prediction_at_seconds=elapsed,
                    features=features,
                )

                target = pace + 0.09

                rows.append(
                    RaceContextTrainingRow(
                        feature_row=feature_row,
                        target_lap_time_seconds=target,
                        target_completed_at_seconds=(elapsed + target),
                    )
                )

    return RaceContextTrainingDataset(
        source_dataset_fingerprint="0" * 64,
        rows=tuple(rows),
    )


def main() -> None:
    print("=" * 70)
    print("ADVANCED PACE MODEL VERIFICATION")
    print("=" * 70)

    print("Execution mode: offline")
    print("Authentication required: no")

    store = CanonicalRaceStore(CANONICAL_DIR)

    race = store.load(DATASET_FINGERPRINT)

    real_training = RaceContextFeatureBuilder().build_training(race)

    real_matrix = build_training_matrix(real_training)

    width = len(RACE_CONTEXT_FEATURE_NAMES)

    print()
    print("REAL PREDICTOR COMPATIBILITY")
    print("-" * 70)

    print(f"Real training candidates: " f"{real_training.row_count}")

    print(f"Original predictors: " f"{real_matrix.features.shape}")

    diagnostic_processor = AdvancedPacePreprocessor(standardize=True)

    diagnostic_values = diagnostic_processor.fit_transform(real_matrix.features)

    print(f"Diagnostic transformed matrix: " f"{diagnostic_values.shape}")

    print(
        "Entirely missing predictors: "
        + ", ".join(diagnostic_processor.state.entirely_missing_features)
    )

    print("Constant predictors: " + ", ".join(diagnostic_processor.state.constant_features))

    print("Diagnostic preprocessing is not a " "trained or deployable race model.")

    splitter = RaceContextChronologicalSplitter()

    real_rejected = False

    try:
        splitter.split(real_training)

    except RaceContextSplitError as error:
        real_rejected = "Insufficient historical races" in str(error)

        print(f"Expected rejection: {error}")

    print()
    print("SYNTHETIC MODEL INFRASTRUCTURE")
    print("-" * 70)

    synthetic = make_synthetic_dataset()

    holdout = splitter.split(synthetic)

    print(f"Synthetic rows: {synthetic.row_count}")
    print(f"Training rows: {holdout.train.row_count}")
    print(f"Validation rows: {holdout.validation.row_count}")
    print(f"Reserved test rows: {holdout.test.row_count}")

    configs = tuple(
        AdvancedPaceModelConfig(
            kind=kind,
            n_estimators=50,
            max_iter=50,
            max_depth=8,
            min_samples_leaf=3,
        )
        for kind in AdvancedPaceModelKind
    )

    result = AdvancedPaceTrainer(configs).fit(holdout)

    print()
    print("SYNTHETIC VALIDATION RESULTS")
    print("-" * 70)

    for candidate in result.validation_ranking():
        evaluation = candidate.validation

        print(
            f"{candidate.kind.value:28s} | "
            f"MAE={evaluation.overall.mae_seconds:.6f} | "
            f"RMSE={evaluation.overall.rmse_seconds:.6f} | "
            f"macro MAE={evaluation.macro_mae_seconds:.6f}"
        )

    print()
    print(
        "Synthetic metrics verify execution only. "
        "They are not evidence of real predictive accuracy."
    )

    learned = [candidate for candidate in result.candidates if not candidate.model.is_baseline]

    baseline = result.candidate(AdvancedPaceModelKind.LAST_LAP)

    validation_matrix = holdout.validation.matrix()

    baseline_predictions = baseline.model.predict(validation_matrix.features)

    preprocessing_valid = True

    for candidate in learned:
        state = candidate.model.preprocessing_state

        if state is None or state.training_rows != holdout.train.row_count:
            preprocessing_valid = False

    predictions_valid = True

    for candidate in result.candidates:
        predictions = candidate.model.predict_partition(holdout.validation)

        if (
            predictions.shape != (holdout.validation.row_count,)
            or not bool(np.isfinite(predictions).all())
            or not bool((predictions > 0).all())
        ):
            predictions_valid = False

    diagnostic_original = diagnostic_processor.transform(real_matrix.features)

    modified_features = real_matrix.features.copy()

    modified_features["scheduled_race_progress"] = 0.5

    diagnostic_modified = diagnostic_processor.transform(modified_features)

    checks = {
        "real source rows preserved": (real_training.row_count == 723),
        "real predictor width": (real_matrix.features.shape[1] == width),
        "real diagnostic preprocessing width": (diagnostic_values.shape == (723, width * 2)),
        "real preprocessing finite": (bool(np.isfinite(diagnostic_values).all())),
        "entirely missing predictor supported": (
            "scheduled_race_progress" in diagnostic_processor.state.entirely_missing_features
        ),
        "unseen predictor remains inactive": (
            bool(
                np.array_equal(
                    diagnostic_original,
                    diagnostic_modified,
                )
            )
        ),
        "real insufficient race coverage rejected": (real_rejected),
        "all six candidates trained": (result.candidate_count == 6),
        "four learned candidates": (len(learned) == 4),
        "training partition provenance": all(
            candidate.model.fit_summary.training_partition_fingerprint == holdout.train.fingerprint
            for candidate in result.candidates
        ),
        "validation partition provenance": all(
            candidate.validation.partition_fingerprint == holdout.validation.fingerprint
            for candidate in result.candidates
        ),
        "training-only preprocessing": (preprocessing_valid),
        "learned predictor width": all(
            candidate.model.fit_summary.transformed_feature_count == width * 2
            for candidate in learned
        ),
        "baseline prediction correctness": (
            bool(
                np.array_equal(
                    baseline_predictions,
                    validation_matrix.features["current_lap_time_seconds"].to_numpy(),
                )
            )
        ),
        "positive finite predictions": predictions_valid,
        "final test not evaluated": (result.payload()["test_evaluated"] is False),
        "validation ranking complete": (len(result.validation_ranking()) == 6),
    }

    print()
    print("VERIFICATION")
    print("-" * 70)

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"

        print(f"{status} | {name}")

    print("-" * 70)

    print(f"Passed: {sum(checks.values())}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)

    print()
    print("TRAINING SUMMARY")
    print("-" * 70)

    print(
        json.dumps(
            {
                "candidate_count": result.candidate_count,
                "split_fingerprint": result.split_fingerprint,
                "training_races": holdout.train.race_count,
                "validation_races": holdout.validation.race_count,
                "reserved_test_races": holdout.test.race_count,
                "real_model_performance_verified": False,
            },
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("ADVANCED PACE MODELS: PASS")


if __name__ == "__main__":
    main()
