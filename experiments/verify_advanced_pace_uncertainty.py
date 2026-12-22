from __future__ import annotations

import json
from time import perf_counter

import numpy as np
from verify_advanced_pace_models import (
    make_synthetic_dataset,
)
from verify_advanced_pace_tuning import (
    verification_candidates,
)

from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplitter,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_residuals import (
    AdvancedPaceResidualCollector,
)
from f1_rsai.modeling.advanced_pace_search import (
    AdvancedPaceSearchConfig,
)
from f1_rsai.modeling.advanced_pace_tuning import (
    AdvancedPaceTuner,
    AdvancedPaceTuningConfig,
)
from f1_rsai.modeling.advanced_pace_uncertainty import (
    AdvancedPaceCalibrator,
    conformal_quantile_rank,
)
from f1_rsai.modeling.advanced_pace_uncertainty_contract import (
    AdvancedPaceCalibrationMethod,
    AdvancedPaceUncertaintyConfig,
)
from f1_rsai.modeling.advanced_pace_uncertainty_pipeline import (
    AdvancedPaceUncertaintyPipeline,
)


def main() -> None:
    started = perf_counter()

    print("=" * 70)
    print("ADVANCED PACE UNCERTAINTY VERIFICATION")
    print("=" * 70)

    print("Execution mode: offline")
    print("Authentication required: no")
    print("Dataset: synthetic infrastructure verification")

    dataset = make_synthetic_dataset()

    holdout = RaceContextChronologicalSplitter().split(dataset)

    print()
    print("TRAINING AND CALIBRATION INVENTORY")
    print("-" * 70)

    print(f"Total rows: {dataset.row_count}")
    print(f"Training rows: {holdout.train.row_count}")
    print(f"Calibration rows: {holdout.validation.row_count}")
    print(f"Reserved test rows: {holdout.test.row_count}")

    tuning_config = AdvancedPaceTuningConfig(
        search=AdvancedPaceSearchConfig(
            maximum_candidates_per_model=3,
            maximum_folds=3,
            minimum_folds=2,
            maximum_total_fits=36,
        ),
    )

    tuning = AdvancedPaceTuner(tuning_config).fit(
        holdout,
        candidates=verification_candidates(),
    )

    uncertainty_config = AdvancedPaceUncertaintyConfig(
        coverage=0.90,
    )

    uncertainty = AdvancedPaceUncertaintyPipeline(uncertainty_config).fit(
        holdout,
        tuning.training,
    )

    print()
    print("CALIBRATION DIAGNOSTICS")
    print("-" * 70)

    print("These are in-calibration diagnostics, " "not independent coverage measurements.")

    valid_intervals = True

    preserved_points = True

    for candidate in uncertainty.candidates:
        summary = candidate.calibrator.summary

        metrics = candidate.calibration_diagnostics.overall

        intervals = candidate.calibrator.predict_partition(
            candidate.candidate.model,
            holdout.validation,
        )

        expected_points = candidate.candidate.model.predict_partition(holdout.validation)

        if not np.array_equal(
            intervals.point,
            expected_points,
        ):
            preserved_points = False

        if not (
            bool(np.isfinite(intervals.lower).all())
            and bool(np.isfinite(intervals.upper).all())
            and bool((intervals.lower > 0).all())
            and bool((intervals.lower <= intervals.point).all())
            and bool((intervals.point <= intervals.upper).all())
        ):
            valid_intervals = False

        print(
            f"{candidate.kind.value:28s} | "
            f"radius={summary.interval_radius_seconds:.6f}s | "
            f"coverage={metrics.empirical_coverage:.4f} | "
            f"width={metrics.mean_width_seconds:.6f}s"
        )

    print()
    print("OUT-OF-FOLD RESIDUAL DIAGNOSTICS")
    print("-" * 70)

    residual_results = []

    for candidate in tuning.training.candidates:
        residuals = AdvancedPaceResidualCollector(
            maximum_folds=3,
        ).collect(
            holdout,
            candidate.model.config,
        )

        residual_results.append(residuals)

        print(
            f"{candidate.kind.value:28s} | "
            f"folds={residuals.fold_count} | "
            f"rows={residuals.row_count} | "
            f"MAE={np.mean(residuals.residuals):.6f}s"
        )

    ridge = uncertainty.candidate(AdvancedPaceModelKind.RIDGE)

    unsupported_race_coverage_rejected = False

    try:
        AdvancedPaceCalibrator(
            AdvancedPaceUncertaintyConfig(
                coverage=0.90,
                method=(AdvancedPaceCalibrationMethod.RACE_MAXIMUM),
            )
        ).fit(
            ridge.candidate.model,
            holdout.train,
            holdout.validation,
        )

    except AdvancedPaceModelError as error:
        unsupported_race_coverage_rejected = "Insufficient calibration scores" in str(error)

        print()
        print(f"Expected race-level rejection: {error}")

    race_calibrator = AdvancedPaceCalibrator(
        AdvancedPaceUncertaintyConfig(
            coverage=0.50,
            method=(AdvancedPaceCalibrationMethod.RACE_MAXIMUM),
        )
    ).fit(
        ridge.candidate.model,
        holdout.train,
        holdout.validation,
    )

    residual_isolation = all(
        {
            (
                record.season,
                record.round_number,
            )
            for record in result.records
        }.issubset(holdout.train.race_keys)
        for result in residual_results
    )

    checks = {
        "all six candidates calibrated": (uncertainty.candidate_count == 6),
        "calibration row inventory": all(
            candidate.calibrator.summary.calibration_rows == holdout.validation.row_count
            for candidate in uncertainty.candidates
        ),
        "calibration race inventory": all(
            candidate.calibrator.summary.calibration_races == holdout.validation.race_count
            for candidate in uncertainty.candidates
        ),
        "model training provenance": all(
            candidate.calibrator.summary.model_training_partition_fingerprint
            == holdout.train.fingerprint
            for candidate in uncertainty.candidates
        ),
        "calibration partition provenance": all(
            candidate.calibrator.summary.calibration_partition_fingerprint
            == holdout.validation.fingerprint
            for candidate in uncertainty.candidates
        ),
        "finite sample quantile rank": (conformal_quantile_rank(75, 0.90) == 69),
        "candidate quantile ranks": all(
            candidate.calibrator.summary.quantile_rank == 69 for candidate in uncertainty.candidates
        ),
        "finite positive ordered intervals": (valid_intervals),
        "point predictions preserved": (preserved_points),
        "calibration diagnostic coverage": all(
            candidate.calibration_diagnostics.overall.empirical_coverage >= 0.90
            for candidate in uncertainty.candidates
        ),
        "out-of-fold residual inventory": all(
            result.row_count == 225 for result in residual_results
        ),
        "out-of-fold chronological isolation": (residual_isolation),
        "out-of-fold residual uniqueness": all(
            len({record.row_key for record in result.records}) == result.row_count
            for result in residual_results
        ),
        "finite out-of-fold residuals": all(
            bool(np.isfinite(result.residuals).all()) for result in residual_results
        ),
        "unsupported race coverage rejected": (unsupported_race_coverage_rejected),
        "race maximum calibration supported": (
            race_calibrator.summary.calibration_score_count == 1
            and race_calibrator.summary.interval_radius_seconds
            == race_calibrator.summary.maximum_absolute_residual_seconds
        ),
        "independent coverage not claimed": (
            uncertainty.payload()["independent_coverage_evaluation"] is False
        ),
        "final test not evaluated": (uncertainty.payload()["test_evaluated"] is False),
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
    print("UNCERTAINTY SUMMARY")
    print("-" * 70)

    print(
        json.dumps(
            {
                "calibrated_candidates": (uncertainty.candidate_count),
                "nominal_coverage": (uncertainty_config.coverage),
                "calibration_rows": (holdout.validation.row_count),
                "calibration_races": (holdout.validation.race_count),
                "residual_rows_per_candidate": 225,
                "independent_coverage_verified": False,
                "real_model_performance_verified": False,
                "test_evaluated": False,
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
    print("PREDICTIVE UNCERTAINTY: PASS")


if __name__ == "__main__":
    main()
