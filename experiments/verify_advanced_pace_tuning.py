from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from verify_advanced_pace_models import (
    make_synthetic_dataset,
)

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.data.race_context_features import (
    RaceContextFeatureBuilder,
)
from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplitter,
    RaceContextExpandingWindowSplitter,
    RaceContextSplitError,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_search import (
    LEARNED_MODEL_KINDS,
    AdvancedPaceSearchConfig,
    build_default_search_space,
    validate_search_budget,
)
from f1_rsai.modeling.advanced_pace_tuning import (
    AdvancedPaceTuner,
    AdvancedPaceTuningConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_DIR = PROJECT_ROOT / "data" / "processed" / "fastf1" / "canonical"

DATASET_FINGERPRINT = "00f463636a1722e1864ae081282994be6403115e4812f377f7a2f7ed1af4a31b"


def verification_candidates() -> tuple[AdvancedPaceModelConfig, ...]:
    candidates: list[AdvancedPaceModelConfig] = []

    for kind in LEARNED_MODEL_KINDS:
        base = AdvancedPaceModelConfig(
            kind=kind,
            n_estimators=20,
            max_iter=30,
            max_depth=6,
            min_samples_leaf=3,
        )

        if kind is AdvancedPaceModelKind.RIDGE:
            candidates.extend(
                replace(
                    base,
                    ridge_alpha=alpha,
                )
                for alpha in (
                    0.1,
                    1.0,
                    10.0,
                )
            )

        elif kind in (
            AdvancedPaceModelKind.RANDOM_FOREST,
            AdvancedPaceModelKind.EXTRA_TREES,
        ):
            candidates.extend(
                replace(
                    base,
                    max_depth=depth,
                )
                for depth in (
                    3,
                    6,
                    10,
                )
            )

        else:
            candidates.extend(
                replace(
                    base,
                    learning_rate=rate,
                )
                for rate in (
                    0.03,
                    0.05,
                    0.1,
                )
            )

    return tuple(candidates)


def main() -> None:
    started = perf_counter()

    print("=" * 70)
    print("ADVANCED PACE HYPERPARAMETER OPTIMIZATION")
    print("=" * 70)

    print("Execution mode: offline")
    print("Authentication required: no")

    print()
    print("REAL HISTORICAL COVERAGE")
    print("-" * 70)

    store = CanonicalRaceStore(CANONICAL_DIR)

    race = store.load(DATASET_FINGERPRINT)

    real_training = RaceContextFeatureBuilder().build_training(race)

    splitter = RaceContextChronologicalSplitter()

    real_rejected = False

    try:
        splitter.split(real_training)

    except RaceContextSplitError as error:
        real_rejected = "Insufficient historical races" in str(error)

        print(f"Expected rejection: {error}")

    print(f"Available real training rows: " f"{real_training.row_count}")

    print()
    print("DEFAULT PRODUCTION SEARCH INVENTORY")
    print("-" * 70)

    default_config = AdvancedPaceSearchConfig()

    default_candidates = build_default_search_space(default_config)

    default_fit_count = validate_search_budget(
        candidate_count=len(default_candidates),
        fold_count=default_config.maximum_folds,
        config=default_config,
    )

    for kind in LEARNED_MODEL_KINDS:
        count = sum(candidate.kind is kind for candidate in default_candidates)

        print(
            f"{kind.value:28s} | "
            f"candidates={count:2d} | "
            f"CV fits={count * default_config.maximum_folds:3d}"
        )

    print(f"Total default candidates: " f"{len(default_candidates)}")

    print(f"Default maximum CV fits: " f"{default_fit_count}")

    print()
    print("SYNTHETIC OPTIMIZATION VERIFICATION")
    print("-" * 70)

    synthetic = make_synthetic_dataset()

    holdout = splitter.split(synthetic)

    candidates = verification_candidates()

    config = AdvancedPaceTuningConfig(
        search=AdvancedPaceSearchConfig(
            maximum_candidates_per_model=3,
            maximum_folds=3,
            minimum_folds=2,
            maximum_total_fits=36,
        ),
    )

    print(f"Synthetic rows: {synthetic.row_count}")

    print(f"Training races: " f"{holdout.train.race_count}")

    print(f"Validation races: " f"{holdout.validation.race_count}")

    print(f"Reserved test races: " f"{holdout.test.race_count}")

    print(f"Verification candidates: " f"{len(candidates)}")

    print("Running 36 cross-validation fits " "and four learned-model refits...")

    result = AdvancedPaceTuner(config).fit(
        holdout,
        candidates=candidates,
    )

    print()
    print("CROSS-VALIDATION RESULTS")
    print("-" * 70)

    for kind in LEARNED_MODEL_KINDS:
        score = result.optimization.best_for_kind(kind)

        print(
            f"{kind.value:28s} | "
            f"macro MAE="
            f"{score.mean_macro_mae_seconds:.6f} | "
            f"macro RMSE="
            f"{score.mean_macro_rmse_seconds:.6f}"
        )

        print(
            "  Selected configuration: "
            + json.dumps(
                score.configuration.payload(),
                sort_keys=True,
            )
        )

    print()
    print("REFITTED MODEL VALIDATION")
    print("-" * 70)

    for candidate in result.training.validation_ranking():
        evaluation = candidate.validation

        print(
            f"{candidate.kind.value:28s} | "
            f"MAE="
            f"{evaluation.overall.mae_seconds:.6f} | "
            f"RMSE="
            f"{evaluation.overall.rmse_seconds:.6f}"
        )

    print()
    print("Synthetic scores verify infrastructure only. " "No real model accuracy is claimed.")

    source_folds = RaceContextExpandingWindowSplitter().split(holdout)

    selected_folds = source_folds[-3:]

    allowed_training_races = set(holdout.train.race_keys)

    reserved_races = set(holdout.validation.race_keys) | set(holdout.test.race_keys)

    fold_isolation = all(
        set(fold.train.race_keys).issubset(allowed_training_races)
        and set(fold.validation.race_keys).issubset(allowed_training_races)
        and not set(fold.train.race_keys).intersection(reserved_races)
        and not set(fold.validation.race_keys).intersection(reserved_races)
        for fold in selected_folds
    )

    provenance_valid = all(
        len(score.folds) == len(selected_folds)
        and all(
            recorded.training_partition_fingerprint == source.train.fingerprint
            and recorded.validation_partition_fingerprint == source.validation.fingerprint
            for recorded, source in zip(
                score.folds,
                selected_folds,
                strict=True,
            )
        )
        for score in result.optimization.scores
    )

    predictions_valid = True

    for candidate in result.training.candidates:
        predictions = candidate.model.predict_partition(holdout.validation)

        if (
            predictions.shape != (holdout.validation.row_count,)
            or not bool(np.isfinite(predictions).all())
            or not bool((predictions > 0).all())
        ):
            predictions_valid = False

    selected_configs = {
        config.kind: config.fingerprint
        for config in (result.optimization.selected_configurations())
    }

    refitted_configs = {
        candidate.kind: (candidate.model.config.fingerprint)
        for candidate in result.training.candidates
        if not candidate.model.is_baseline
    }

    checks = {
        "real historical coverage protection": (real_rejected),
        "real training rows preserved": (real_training.row_count == 723),
        "default search candidate count": (len(default_candidates) == 42),
        "default search fit budget": (default_fit_count == 210),
        "synthetic row inventory": (synthetic.row_count == 750),
        "verification candidate inventory": (len(candidates) == 12),
        "available chronological folds": (result.available_fold_count == 5),
        "selected chronological folds": (result.selected_fold_count == 3),
        "original selected fold numbers": (result.selected_fold_numbers == (3, 4, 5)),
        "completed cross-validation fits": (result.optimization_fit_count == 36),
        "complete candidate score inventory": (result.optimization.candidate_count == 12),
        "cross-validation race isolation": (fold_isolation),
        "cross-validation chronology": all(
            max(fold.train.race_keys) < min(fold.validation.race_keys) for fold in selected_folds
        ),
        "fold-level provenance": (provenance_valid),
        "four optimized model families": (len(selected_configs) == 4),
        "selected configurations refitted": (selected_configs == refitted_configs),
        "six final model candidates": (result.refitted_model_count == 6),
        "full training partition refit": all(
            candidate.model.fit_summary.training_partition_fingerprint == holdout.train.fingerprint
            for candidate in result.training.candidates
        ),
        "outer validation provenance": all(
            candidate.validation.partition_fingerprint == holdout.validation.fingerprint
            for candidate in result.training.candidates
        ),
        "positive finite validation predictions": (predictions_valid),
        "final test not evaluated": (result.payload()["test_evaluated"] is False),
        "total learned fit inventory": (result.total_learned_fit_count == 40),
        "tuning result fingerprint": (len(result.fingerprint) == 64),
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

    print()
    print("OPTIMIZATION SUMMARY")
    print("-" * 70)

    print(
        json.dumps(
            {
                "tuning_fingerprint": (result.fingerprint),
                "available_folds": (result.available_fold_count),
                "selected_folds": (result.selected_fold_count),
                "selected_fold_numbers": list(result.selected_fold_numbers),
                "optimization_candidates": (result.optimization.candidate_count),
                "optimization_fits": (result.optimization_fit_count),
                "learned_refits": (result.learned_refit_count),
                "total_learned_fits": (result.total_learned_fit_count),
                "final_model_candidates": (result.refitted_model_count),
                "test_evaluated": False,
                "real_model_performance_verified": False,
                "elapsed_seconds": round(
                    perf_counter() - started,
                    3,
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("HYPERPARAMETER OPTIMIZATION: PASS")


if __name__ == "__main__":
    main()
