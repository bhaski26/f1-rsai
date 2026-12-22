from __future__ import annotations

import json
from time import perf_counter

import numpy as np
from verify_advanced_pace_final_evaluation import (
    make_extended_dataset,
)
from verify_advanced_pace_tuning import (
    verification_candidates,
)

from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceAcceptanceStatus,
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_diagnostics_pipeline import (
    AdvancedPaceDiagnosticsConfig,
    AdvancedPaceDiagnosticsPipeline,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplitter,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluationConfig,
    AdvancedPaceFinalEvaluator,
)
from f1_rsai.modeling.advanced_pace_importance import (
    AdvancedPaceImportanceConfig,
)
from f1_rsai.modeling.advanced_pace_search import (
    AdvancedPaceSearchConfig,
)
from f1_rsai.modeling.advanced_pace_tuning import (
    AdvancedPaceTuningConfig,
)


def main() -> None:
    started = perf_counter()

    print("=" * 70)
    print("ADVANCED PACE MODEL DIAGNOSTICS")
    print("=" * 70)

    print("Execution mode: offline")
    print("Authentication required: no")
    print("Evidence: synthetic infrastructure verification")

    dataset = make_extended_dataset()

    test_season = max(row.feature_row.session.race.season for row in dataset.rows)

    split = AdvancedPaceEvaluationSplitter().split(
        dataset,
        test_season=test_season,
    )

    evaluation_config = AdvancedPaceFinalEvaluationConfig(
        tuning=AdvancedPaceTuningConfig(
            search=AdvancedPaceSearchConfig(
                maximum_candidates_per_model=3,
                maximum_folds=3,
                minimum_folds=2,
                maximum_total_fits=36,
            )
        )
    )

    evaluation = AdvancedPaceFinalEvaluator(evaluation_config).evaluate(
        split,
        candidates=verification_candidates(),
    )

    original_selection = evaluation.selection

    model = evaluation.tuning.training.candidate(original_selection.champion_kind).model

    original_predictions = model.predict_partition(split.validation)

    config = AdvancedPaceDiagnosticsConfig(
        importance=AdvancedPaceImportanceConfig(
            repeats=5,
            random_state=42,
        )
    )

    print()
    print("Running 225 validation feature permutations...")

    result = AdvancedPaceDiagnosticsPipeline(config).evaluate(
        split,
        evaluation,
        evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
    )

    diagnostics = result.diagnostics

    residuals = diagnostics.residuals

    stability = diagnostics.stability

    importance = result.importance

    acceptance = result.acceptance

    print()
    print("CHAMPION")
    print("-" * 70)

    print(f"Model: {result.champion_kind}")

    print()
    print("VALIDATION RESIDUAL DIAGNOSTICS")
    print("-" * 70)

    print(
        json.dumps(
            residuals.payload(),
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("VALIDATION RACE STABILITY")
    print("-" * 70)

    print(
        json.dumps(
            stability.payload(),
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("TOP 15 PERMUTATION FEATURE IMPORTANCES")
    print("-" * 70)

    for rank, feature in enumerate(
        importance.ranking()[:15],
        start=1,
    ):
        print(
            f"{rank:2d}. "
            f"{feature.feature_name:32s} | "
            f"importance="
            f"{feature.mean_importance_seconds:+.6f}s | "
            f"std="
            f"{feature.standard_deviation_seconds:.6f}s"
        )

    print()
    print("CHAMPION ACCEPTANCE CHECKS")
    print("-" * 70)

    for check in acceptance.checks:
        status = "PASS" if check.passed else "FAIL"

        print(
            f"{status} | "
            f"{check.name:32s} | "
            f"{check.observed} "
            f"{check.comparison} "
            f"{check.threshold}"
        )

    print()
    print("Acceptance status: " + acceptance.status.value)

    print("Synthetic results cannot authorize deployment.")

    repeated_predictions = model.predict_partition(split.validation)

    checks = {
        "synthetic dataset inventory": (dataset.row_count == 2250),
        "champion selection preserved": (evaluation.selection == original_selection),
        "champion configuration preserved": (
            diagnostics.configuration_fingerprint == original_selection.configuration_fingerprint
        ),
        "training provenance": (
            diagnostics.training_partition_fingerprint == split.train.fingerprint
        ),
        "validation diagnostic provenance": (
            diagnostics.partition_fingerprint == split.validation.fingerprint
        ),
        "residual row inventory": (residuals.row_count == split.validation.row_count),
        "finite residual statistics": all(
            np.isfinite(value) for value in residuals.payload().values() if isinstance(value, float)
        ),
        "residual direction inventory": bool(
            np.isclose(
                residuals.underprediction_fraction
                + residuals.overprediction_fraction
                + residuals.exact_prediction_fraction,
                1.0,
            )
        ),
        "absolute error quantile ordering": (
            residuals.absolute_error_p50_seconds
            <= residuals.absolute_error_p90_seconds
            <= residuals.absolute_error_p95_seconds
            <= residuals.absolute_error_p99_seconds
        ),
        "race stability inventory": (stability.race_count == split.validation.race_count),
        "race stability ordering": (
            stability.best_race_mae_seconds
            <= stability.macro_mae_seconds
            <= stability.worst_race_mae_seconds
        ),
        "feature importance inventory": (importance.feature_count == 45),
        "permutation execution inventory": (importance.permutation_count == 225),
        "feature importance provenance": (
            importance.partition_fingerprint == split.validation.fingerprint
        ),
        "finite feature importance": all(
            np.isfinite(feature.mean_importance_seconds)
            and np.isfinite(feature.standard_deviation_seconds)
            for feature in importance.features
        ),
        "feature importance repeat inventory": all(
            len(feature.repeat_importances_seconds) == 5 for feature in importance.features
        ),
        "model predictions unchanged": bool(
            np.array_equal(
                original_predictions,
                repeated_predictions,
            )
        ),
        "acceptance check inventory": (len(acceptance.checks) == 12),
        "synthetic deployment protection": (
            acceptance.status is AdvancedPaceAcceptanceStatus.INSUFFICIENT_EVIDENCE
        ),
        "acceptance evaluation provenance": (
            acceptance.evaluation_fingerprint == evaluation.fingerprint
        ),
        "independent coverage gate present": any(
            check.name == ("independent_interval_coverage") for check in acceptance.checks
        ),
        "test excluded from feature importance": (
            result.payload()["test_used_for_feature_importance"] is False
        ),
        "deployment not authorized": (result.payload()["deployment_authorized"] is False),
        "diagnostics fingerprint": (len(result.fingerprint) == 64),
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
    print("DIAGNOSTICS SUMMARY")
    print("-" * 70)

    print(
        json.dumps(
            {
                "champion": result.champion_kind,
                "diagnostic_rows": (residuals.row_count),
                "diagnostic_races": (stability.race_count),
                "feature_count": (importance.feature_count),
                "permutation_count": (importance.permutation_count),
                "acceptance_status": (acceptance.status.value),
                "acceptance_checks": (len(acceptance.checks)),
                "acceptance_passed_checks": (acceptance.passed_count),
                "failed_acceptance_checks": [check.name for check in acceptance.failed_checks],
                "diagnostics_fingerprint": (result.fingerprint),
                "real_model_performance_verified": False,
                "deployment_authorized": False,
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
    print("ADVANCED PACE MODEL DIAGNOSTICS: PASS")


if __name__ == "__main__":
    main()
