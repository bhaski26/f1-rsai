from dataclasses import replace

import numpy as np
import pytest
from test_advanced_pace_tuning import (
    changed_targets,
    make_dataset,
)

from f1_rsai.data.race_context_split import (
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplit,
    AdvancedPaceEvaluationSplitConfig,
    AdvancedPaceEvaluationSplitter,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluationConfig,
    AdvancedPaceFinalEvaluator,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)
from f1_rsai.modeling.advanced_pace_search import (
    AdvancedPaceSearchConfig,
)
from f1_rsai.modeling.advanced_pace_selection import (
    compare_baseline,
)
from f1_rsai.modeling.advanced_pace_tuning import (
    AdvancedPaceTuningConfig,
)
from f1_rsai.modeling.advanced_pace_uncertainty import (
    AdvancedPaceCalibrator,
)


def make_config():
    return AdvancedPaceFinalEvaluationConfig(
        tuning=AdvancedPaceTuningConfig(
            search=AdvancedPaceSearchConfig(
                maximum_candidates_per_model=2,
                maximum_folds=2,
                minimum_folds=2,
                maximum_total_fits=4,
            )
        )
    )


def make_candidates():
    return (
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            ridge_alpha=0.1,
        ),
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            ridge_alpha=10.0,
        ),
    )


@pytest.fixture(scope="module")
def dataset():
    return make_dataset()


@pytest.fixture(scope="module")
def split(dataset):
    return AdvancedPaceEvaluationSplitter().split(dataset)


@pytest.fixture(scope="module")
def result(split):
    return AdvancedPaceFinalEvaluator(make_config()).evaluate(
        split,
        candidates=make_candidates(),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"validation_fraction": 0},
        {"calibration_fraction": 1},
        {"test_fraction": True},
        {"test_fraction": float("nan")},
        {"minimum_train_races": 0},
        {"minimum_calibration_races": True},
        {
            "validation_fraction": 0.5,
            "calibration_fraction": 0.5,
        },
    ],
)
def test_invalid_split_config(changes):
    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceEvaluationSplitConfig(**changes)


def test_split_inventory(dataset, split):
    assert split.row_count == dataset.row_count
    assert split.race_count == 10

    assert split.train.race_count == 7
    assert split.validation.race_count == 1
    assert split.calibration.race_count == 1
    assert split.test.race_count == 1


def test_partition_names(split):
    assert tuple(partition.name for partition in split.partitions) == (
        "train",
        "validation",
        "calibration",
        "test",
    )


def test_chronology(split):
    for earlier, later in zip(
        split.partitions[:-1],
        split.partitions[1:],
        strict=True,
    ):
        assert max(earlier.race_keys) < min(later.race_keys)


def test_race_isolation(split):
    seen = set()

    for partition in split.partitions:
        assert not seen.intersection(partition.race_keys)

        seen.update(partition.race_keys)


def test_split_fingerprint(dataset, split):
    repeated = AdvancedPaceEvaluationSplitter().split(dataset)

    assert len(split.fingerprint) == 64

    assert repeated.fingerprint == split.fingerprint


def test_insufficient_races(dataset):
    config = AdvancedPaceEvaluationSplitConfig(
        minimum_train_races=20,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="Insufficient races",
    ):
        AdvancedPaceEvaluationSplitter(config).split(dataset)


def test_explicit_season_holdout(dataset):
    config = AdvancedPaceEvaluationSplitConfig(
        minimum_train_races=3,
    )

    result = AdvancedPaceEvaluationSplitter(config).split(
        dataset,
        test_season=2024,
    )

    assert result.test.seasons == (2024,)
    assert result.test.race_count == 5

    assert result.train.seasons == (2023,)
    assert result.validation.seasons == (2023,)
    assert result.calibration.seasons == (2023,)

    assert result.row_count == dataset.row_count


def test_future_season_rejected(dataset):
    with pytest.raises(
        AdvancedPaceModelError,
        match="after the test season",
    ):
        AdvancedPaceEvaluationSplitter().split(
            dataset,
            test_season=2023,
        )


def test_missing_season_rejected(dataset):
    with pytest.raises(
        AdvancedPaceModelError,
        match="requested test season",
    ):
        AdvancedPaceEvaluationSplitter().split(
            dataset,
            test_season=2025,
        )


def test_calibration_overlap_rejected(split):
    overlapping = RaceContextPartition(
        name="calibration",
        race_keys=split.validation.race_keys,
        dataset=split.validation.dataset,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="race overlap",
    ):
        AdvancedPaceEvaluationSplit(
            train=split.train,
            validation=split.validation,
            calibration=overlapping,
            test=split.test,
        )


def test_development_adapter(split):
    development = split.development_split()

    assert development.train == split.train
    assert development.validation == split.validation

    assert development.test.race_keys == split.calibration.race_keys

    assert not set(development.test.race_keys).intersection(split.test.race_keys)


def test_baselines_required():
    tuning = replace(
        make_config().tuning,
        include_baselines=False,
    )

    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceFinalEvaluationConfig(tuning=tuning)


def test_champion_selection(result):
    expected = result.tuning.training.validation_ranking()[0]

    assert result.selection.champion_kind is expected.kind

    assert result.selection.configuration_fingerprint == expected.model.config.fingerprint


def test_champion_validation_provenance(
    split,
    result,
):
    assert result.selection.validation_partition_fingerprint == split.validation.fingerprint


def test_final_candidate_inventory(result):
    kinds = {candidate.kind for candidate in result.candidates}

    assert kinds == {
        result.selection.champion_kind,
        AdvancedPaceModelKind.LAST_LAP,
        AdvancedPaceModelKind.ROLLING_MEDIAN,
    }


def test_independent_calibration(split, result):
    for candidate in result.candidates:
        assert (
            candidate.calibration.calibration_partition_fingerprint == split.calibration.fingerprint
        )

        assert (
            candidate.calibration.calibration_partition_fingerprint != split.validation.fingerprint
        )

        assert candidate.calibration.calibration_partition_fingerprint != split.test.fingerprint


def test_test_evaluation_provenance(split, result):
    for candidate in result.candidates:
        assert candidate.point.partition_fingerprint == split.test.fingerprint

        assert candidate.intervals.partition_fingerprint == split.test.fingerprint


def test_test_row_inventory(split, result):
    for candidate in result.candidates:
        assert candidate.point.overall.row_count == split.test.row_count

        assert candidate.intervals.overall.row_count == split.test.row_count


def test_season_metrics(split, result):
    for candidate in result.candidates:
        assert sum(season.row_count for season in candidate.seasons) == split.test.row_count

        assert sum(season.race_count for season in candidate.seasons) == split.test.race_count


def test_independent_coverage_bounds(result):
    for candidate in result.candidates:
        coverage = candidate.intervals.overall.empirical_coverage

        assert 0 <= coverage <= 1

        assert np.isfinite(candidate.intervals.overall.mean_interval_score)


def test_baseline_comparison():
    comparison = compare_baseline(
        baseline_kind=AdvancedPaceModelKind.LAST_LAP,
        champion_mae=1.0,
        baseline_mae=2.0,
    )

    assert comparison.absolute_improvement_seconds == 1

    assert comparison.relative_improvement_percent == 50

    assert comparison.champion_outperforms_baseline


def test_negative_improvement():
    comparison = compare_baseline(
        baseline_kind=AdvancedPaceModelKind.LAST_LAP,
        champion_mae=3.0,
        baseline_mae=2.0,
    )

    assert comparison.relative_improvement_percent == -50

    assert not comparison.champion_outperforms_baseline


def test_zero_baseline_error():
    comparison = compare_baseline(
        baseline_kind=AdvancedPaceModelKind.LAST_LAP,
        champion_mae=1.0,
        baseline_mae=0.0,
    )

    assert comparison.relative_improvement_percent is None


def test_baseline_comparison_inventory(result):
    assert len(result.baseline_comparisons) == 2


def test_test_targets_do_not_change_selection(
    split,
    result,
):
    modified = AdvancedPaceEvaluationSplit(
        train=split.train,
        validation=split.validation,
        calibration=split.calibration,
        test=changed_targets(
            split.test,
            20.0,
        ),
    )

    changed = AdvancedPaceFinalEvaluator(make_config()).evaluate(
        modified,
        candidates=make_candidates(),
    )

    assert changed.selection == result.selection

    assert changed.tuning.optimization.payload() == result.tuning.optimization.payload()

    assert changed.champion.calibration == result.champion.calibration

    assert changed.champion.point.overall.mae_seconds != result.champion.point.overall.mae_seconds


def test_calibration_targets_do_not_change_selection(
    split,
    result,
):
    modified = AdvancedPaceEvaluationSplit(
        train=split.train,
        validation=split.validation,
        calibration=changed_targets(
            split.calibration,
            20.0,
        ),
        test=split.test,
    )

    changed = AdvancedPaceFinalEvaluator(make_config()).evaluate(
        modified,
        candidates=make_candidates(),
    )

    assert changed.selection == result.selection

    assert changed.tuning.optimization.payload() == result.tuning.optimization.payload()

    assert changed.champion.point.payload() == result.champion.point.payload()

    assert (
        changed.champion.calibration.interval_radius_seconds
        != result.champion.calibration.interval_radius_seconds
    )


def test_training_excludes_reserved_partitions(
    split,
    monkeypatch,
):
    original = AdvancedPaceModel.fit

    allowed = set(split.train.race_keys)

    def guarded_fit(model, partition):
        assert set(partition.race_keys).issubset(allowed)

        return original(model, partition)

    monkeypatch.setattr(
        AdvancedPaceModel,
        "fit",
        guarded_fit,
    )

    AdvancedPaceFinalEvaluator(make_config()).evaluate(
        split,
        candidates=make_candidates(),
    )


def test_calibration_precedes_test(
    split,
    monkeypatch,
):
    original_fit = AdvancedPaceCalibrator.fit

    original_predict = AdvancedPaceCalibrator.predict_partition

    events = []

    def recorded_fit(
        calibrator,
        model,
        training,
        calibration,
    ):
        assert calibration.name == "calibration"

        events.append("calibrate")

        return original_fit(
            calibrator,
            model,
            training,
            calibration,
        )

    def recorded_predict(
        calibrator,
        model,
        partition,
    ):
        if partition.name == "test":
            events.append("test")

        return original_predict(
            calibrator,
            model,
            partition,
        )

    monkeypatch.setattr(
        AdvancedPaceCalibrator,
        "fit",
        recorded_fit,
    )

    monkeypatch.setattr(
        AdvancedPaceCalibrator,
        "predict_partition",
        recorded_predict,
    )

    result = AdvancedPaceFinalEvaluator(make_config()).evaluate(
        split,
        candidates=make_candidates(),
    )

    assert events == (["calibrate"] * result.candidate_count + ["test"] * result.candidate_count)


def test_result_payload(result):
    payload = result.payload()

    assert payload["test_evaluated"] is True

    assert payload["test_used_for_selection"] is False

    assert payload["independent_calibration_partition"] is True


def test_result_fingerprint(result):
    assert len(result.fingerprint) == 64

    assert result.fingerprint == result.fingerprint
