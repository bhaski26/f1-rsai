from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_feature_contract import (
    TYRE_FEATURE_NAMES,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

EXTRACTION_DIGEST = "e29d804f079fa81ba6fbb2ec90bba755" "5b9eff4ec3d467a0836b930ce085a650"


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    store = CanonicalRaceStore(root / "data/processed/fastf1/canonical")

    canonical = store.load(CANONICAL_DIGEST)

    extracted = TyreStintExtractor().extract(canonical)

    builder = TyreFeatureBuilder()

    result = builder.build(extracted)
    repeated = builder.build(extracted)

    feature_index = {row.row_key: row for row in result.feature_rows}

    expected_pairs = sum(
        current.lap_number == previous.lap_number + 1
        for stint in extracted.stints
        for previous, current in pairwise(stint.observations)
    )

    prefix_matches = True

    for stint in extracted.stints:
        for index in range(len(stint.observations)):
            history = stint.observations[: index + 1]

            prefix = builder.build_from_history(history)

            if feature_index.get(prefix.row_key) != prefix:
                prefix_matches = False

    forbidden_predictors = {
        "last_lap",
        "final_tyre_age_laps",
        "remaining_stint_laps",
        "final_stint_length",
        "target_lap_time_seconds",
        "target_completed_at_seconds",
    }

    checks = {
        "pinned extraction fingerprint": (extracted.fingerprint == EXTRACTION_DIGEST),
        "historical observation inventory": (result.observation_count == 747),
        "historical feature inventory": (result.feature_count == 747),
        "retained stint inventory": (result.stint_count == 48),
        "historical race inventory": (result.race_count == 1),
        "exact consecutive training pair inventory": (result.training_count == expected_pairs),
        "nonempty training dataset": (result.training_count > 0),
        "reference observation inventory": (
            sum(row.age_since_reference == 0 for row in result.observations) == 48
        ),
        "reference pace changes are zero": all(
            row.observed_pace_change_seconds == 0
            for row in result.observations
            if row.age_since_reference == 0
        ),
        "negative observed pace changes preserved": any(
            row.observed_pace_change_seconds < 0 for row in result.observations
        ),
        "positive observed pace changes preserved": any(
            row.observed_pace_change_seconds > 0 for row in result.observations
        ),
        "absolute tyre age progression": all(
            row.tyre_age_laps - row.reference_age_laps == row.race_lap - row.reference_race_lap
            for row in result.observations
        ),
        "feature schema consistency": all(
            tuple(row.features.predictors()) == TYRE_FEATURE_NAMES for row in result.feature_rows
        ),
        "predictor values finite or missing": all(
            value is None or math.isfinite(value)
            for row in result.feature_rows
            for value in row.features.predictors().values()
        ),
        "target lap progression": all(
            row.feature_row.features.target_race_lap
            == row.feature_row.features.current_race_lap + 1
            for row in result.training_rows
        ),
        "target tyre age progression": all(
            row.feature_row.features.target_tyre_age_laps
            == row.feature_row.features.current_tyre_age_laps + 1
            for row in result.training_rows
        ),
        "target completion after cutoff": all(
            row.target_completed_at_seconds > row.feature_row.prediction_at_seconds
            for row in result.training_rows
        ),
        "reference completion before cutoff": all(
            row.reference_completed_at_seconds <= row.prediction_at_seconds
            for row in result.feature_rows
        ),
        "rolling history resets after gaps": all(
            row.features.previous_lap_time_seconds is None
            for row in result.feature_rows
            if row.features.consecutive_history_laps == 1
        ),
        "no retrospective terminal predictors": all(
            forbidden_predictors.isdisjoint(row.features.predictors())
            for row in result.feature_rows
        ),
        "prefix-only feature reproducibility": prefix_matches,
        "source provenance preserved": (
            result.source_dataset_fingerprint == extracted.source_dataset_fingerprint
        ),
        "extraction provenance preserved": (result.extraction_fingerprint == extracted.fingerprint),
        "deterministic feature dataset": (result == repeated),
        "deterministic feature fingerprint": (result.fingerprint == repeated.fingerprint),
    }

    print("=" * 90)
    print("F1-RSAI HISTORICAL TYRE FEATURE ENGINEERING")
    print("=" * 90)
    print("Race: 2024 Japanese Grand Prix")
    print("Execution: offline")
    print("Historical model fitting: not performed")
    print()

    print("FEATURE SUMMARY")
    print("-" * 90)

    print(
        json.dumps(
            result.summary(),
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("SAMPLE HISTORICAL TRAINING ROWS")
    print("-" * 90)

    print(
        f"{'Driver':<18}"
        f"{'Lap':>6}"
        f"{'Age':>6}"
        f"{'Ref age':>9}"
        f"{'Current':>11}"
        f"{'Target':>11}"
        f"{'Change':>11}"
    )

    for row in result.training_rows[:15]:
        feature = row.feature_row
        values = feature.features

        print(
            f"{feature.identity.driver_id:<18}"
            f"{values.current_race_lap:>6}"
            f"{values.current_tyre_age_laps:>6}"
            f"{values.reference_tyre_age_laps:>9}"
            f"{values.current_lap_time_seconds:>11.3f}"
            f"{row.target_lap_time_seconds:>11.3f}"
            f"{row.target_pace_change_seconds:>11.3f}"
        )

    print()
    print("PROVENANCE")
    print("-" * 90)

    print(
        json.dumps(
            {
                "source_dataset_fingerprint": (result.source_dataset_fingerprint),
                "extraction_fingerprint": (result.extraction_fingerprint),
                "configuration_fingerprint": (result.configuration_fingerprint),
                "feature_dataset_fingerprint": result.fingerprint,
                "historical_model_fitted": False,
                "deployment_authorized": False,
            },
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("VERIFICATION RESULTS")
    print("-" * 90)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("-" * 90)

    print(f"Passed: {sum(checks.values())}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)

    print("HISTORICAL TYRE FEATURE ENGINEERING: PASS")


if __name__ == "__main__":
    main()
