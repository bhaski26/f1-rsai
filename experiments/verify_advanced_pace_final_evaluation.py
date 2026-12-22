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

from f1_rsai.data.race_context_contract import (
    RaceContextTrainingDataset,
    RaceContextTrainingRow,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplit,
    AdvancedPaceEvaluationSplitConfig,
    AdvancedPaceEvaluationSplitter,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluationConfig,
    AdvancedPaceFinalEvaluationResult,
    AdvancedPaceFinalEvaluator,
)
from f1_rsai.modeling.advanced_pace_search import (
    AdvancedPaceSearchConfig,
)
from f1_rsai.modeling.advanced_pace_tuning import (
    AdvancedPaceTuningConfig,
)


def make_extended_dataset() -> RaceContextTrainingDataset:
    source = make_synthetic_dataset()

    rows: list[RaceContextTrainingRow] = []

    for offset in (0, 2, 4):
        for row in source.rows:
            feature = row.feature_row

            race = feature.session.race

            new_race = race.model_copy(update={"season": race.season + offset})

            session = feature.session.model_copy(update={"race": new_race})

            new_feature = feature.model_copy(update={"session": session})

            rows.append(row.model_copy(update={"feature_row": new_feature}))

    return RaceContextTrainingDataset(
        source_dataset_fingerprint="1" * 64,
        rows=tuple(rows),
    )


def print_split(
    split: AdvancedPaceEvaluationSplit,
) -> None:
    print()
    print("INDEPENDENT PARTITION INVENTORY")
    print("-" * 70)

    for partition in split.partitions:
        print(
            f"{partition.name:14s} | "
            f"races={partition.race_count:2d} | "
            f"rows={partition.row_count:4d} | "
            f"seasons={partition.seasons}"
        )


def print_result(
    result: AdvancedPaceFinalEvaluationResult,
) -> None:
    print()
    print("VALIDATION-SELECTED CHAMPION")
    print("-" * 70)

    print("Champion: " + result.selection.champion_kind.value)

    print("Validation macro MAE: " f"{result.selection.validation_macro_mae_seconds:.6f}s")

    print()
    print("INDEPENDENT TEST RESULTS")
    print("-" * 70)

    for candidate in result.candidates:
        print(
            f"{candidate.kind.value:28s} | "
            f"MAE={candidate.point.overall.mae_seconds:.6f}s | "
            f"RMSE={candidate.point.overall.rmse_seconds:.6f}s"
        )

        print(f"  Macro MAE: " f"{candidate.point.macro_mae_seconds:.6f}s")

        print(f"  Interval coverage: " f"{candidate.intervals.overall.empirical_coverage:.4f}")

        print(f"  Mean interval width: " f"{candidate.intervals.overall.mean_width_seconds:.6f}s")

        for season in candidate.seasons:
            print(
                f"  Season {season.season} | "
                f"races={season.race_count} | "
                f"MAE={season.point.overall.mae_seconds:.6f}s"
            )

    print()
    print("BASELINE COMPARISONS")
    print("-" * 70)

    for comparison in result.baseline_comparisons:
        relative = comparison.relative_improvement_percent

        formatted = f"{relative:.4f}%" if relative is not None else "undefined"

        print(f"{comparison.baseline_kind.value:20s} | " f"improvement={formatted}")


def main() -> None:
    started = perf_counter()

    print("=" * 70)
    print("CROSS-RACE AND CROSS-SEASON EVALUATION")
    print("=" * 70)

    print("Execution mode: offline")
    print("Authentication required: no")
    print("Dataset: synthetic infrastructure verification")

    dataset = make_extended_dataset()

    splitter = AdvancedPaceEvaluationSplitter()

    chronological = splitter.split(dataset)

    test_season = max(row.feature_row.session.race.season for row in dataset.rows)

    seasonal = AdvancedPaceEvaluationSplitter(
        AdvancedPaceEvaluationSplitConfig(
            minimum_train_races=5,
        )
    ).split(
        dataset,
        test_season=test_season,
    )

    print_split(seasonal)

    config = AdvancedPaceFinalEvaluationConfig(
        tuning=AdvancedPaceTuningConfig(
            search=AdvancedPaceSearchConfig(
                maximum_candidates_per_model=3,
                maximum_folds=3,
                minimum_folds=2,
                maximum_total_fits=36,
            )
        )
    )

    result = AdvancedPaceFinalEvaluator(config).evaluate(
        seasonal,
        candidates=verification_candidates(),
    )

    print_result(result)

    seen_races = set()

    isolated = True

    for partition in seasonal.partitions:
        if seen_races.intersection(partition.race_keys):
            isolated = False

        seen_races.update(partition.race_keys)

    chronology = all(
        max(earlier.race_keys) < min(later.race_keys)
        for earlier, later in zip(
            seasonal.partitions[:-1],
            seasonal.partitions[1:],
            strict=True,
        )
    )

    expected_champion = result.tuning.training.validation_ranking()[0]

    checks = {
        "extended synthetic row inventory": (dataset.row_count == 2250),
        "chronological race inventory": (chronological.race_count == 30),
        "chronological row inventory": (chronological.row_count == dataset.row_count),
        "seasonal race inventory": (seasonal.race_count == 30),
        "seasonal row inventory": (seasonal.row_count == dataset.row_count),
        "complete season holdout": (
            seasonal.test.seasons == (test_season,) and seasonal.test.race_count == 5
        ),
        "no test season in development": all(
            season < test_season
            for partition in seasonal.partitions[:-1]
            for season in partition.seasons
        ),
        "four independent partitions": (len(seasonal.partitions) == 4),
        "race isolation": isolated,
        "strict chronology": chronology,
        "all six development candidates": (result.tuning.training.candidate_count == 6),
        "complete optimization budget": (result.tuning.optimization_fit_count == 36),
        "champion selected on validation": (
            result.selection.champion_kind is expected_champion.kind
        ),
        "champion configuration preserved": (
            result.champion.configuration_fingerprint == result.selection.configuration_fingerprint
        ),
        "independent calibration provenance": all(
            candidate.calibration.calibration_partition_fingerprint
            == seasonal.calibration.fingerprint
            for candidate in result.candidates
        ),
        "independent test provenance": all(
            candidate.point.partition_fingerprint == seasonal.test.fingerprint
            for candidate in result.candidates
        ),
        "test row inventory": all(
            candidate.point.overall.row_count == seasonal.test.row_count
            for candidate in result.candidates
        ),
        "test race inventory": all(
            candidate.point.race_count == seasonal.test.race_count
            for candidate in result.candidates
        ),
        "season evaluation inventory": all(
            sum(season.row_count for season in candidate.seasons) == seasonal.test.row_count
            for candidate in result.candidates
        ),
        "finite test point metrics": all(
            np.isfinite(candidate.point.overall.mae_seconds)
            and np.isfinite(candidate.point.overall.rmse_seconds)
            for candidate in result.candidates
        ),
        "valid independent coverage": all(
            0 <= candidate.intervals.overall.empirical_coverage <= 1
            for candidate in result.candidates
        ),
        "finite interval widths": all(
            np.isfinite(candidate.intervals.overall.mean_width_seconds)
            for candidate in result.candidates
        ),
        "reference baseline inventory": (len(result.baseline_comparisons) == 2),
        "only champion and baselines tested": (
            {candidate.kind for candidate in result.candidates}
            == {
                result.selection.champion_kind,
                AdvancedPaceModelKind.LAST_LAP,
                AdvancedPaceModelKind.ROLLING_MEDIAN,
            }
        ),
        "test not used for selection": (result.payload()["test_used_for_selection"] is False),
        "evaluation fingerprint": (len(result.fingerprint) == 64),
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
    print("FINAL EVALUATION SUMMARY")
    print("-" * 70)

    print(
        json.dumps(
            {
                "evaluation_fingerprint": (result.fingerprint),
                "champion": (result.selection.champion_kind.value),
                "training_races": (seasonal.train.race_count),
                "validation_races": (seasonal.validation.race_count),
                "calibration_races": (seasonal.calibration.race_count),
                "test_races": seasonal.test.race_count,
                "test_season": test_season,
                "evaluated_candidates": (result.candidate_count),
                "champion_test_macro_mae": (result.champion.point.macro_mae_seconds),
                "champion_test_interval_coverage": (
                    result.champion.intervals.overall.empirical_coverage
                ),
                "test_evaluated": True,
                "test_used_for_selection": False,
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
    print("Synthetic season replication verifies " "evaluation infrastructure only.")

    print("CROSS-RACE AND CROSS-SEASON EVALUATION: PASS")


if __name__ == "__main__":
    main()
