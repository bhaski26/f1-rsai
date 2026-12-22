from dataclasses import replace

import numpy as np
import pytest
from test_advanced_pace_tuning import (
    make_dataset,
)

from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplitter,
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_interval_metrics import (
    calculate_interval_metrics,
    evaluate_interval_partition,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)
from f1_rsai.modeling.advanced_pace_residuals import (
    AdvancedPaceResidualCollector,
)
from f1_rsai.modeling.advanced_pace_training import (
    AdvancedPaceTrainer,
)
from f1_rsai.modeling.advanced_pace_uncertainty import (
    AdvancedPaceCalibrator,
    AdvancedPacePredictionIntervals,
    absolute_residuals,
    conformal_absolute_quantile,
    conformal_quantile_rank,
    race_maximum_scores,
)
from f1_rsai.modeling.advanced_pace_uncertainty_contract import (
    AdvancedPaceCalibrationMethod,
    AdvancedPaceUncertaintyConfig,
)
from f1_rsai.modeling.advanced_pace_uncertainty_pipeline import (
    AdvancedPaceUncertaintyPipeline,
)


@pytest.fixture(scope="module")
def holdout():
    return RaceContextChronologicalSplitter().split(make_dataset())


@pytest.fixture(scope="module")
def model(holdout):
    return AdvancedPaceModel(
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            ridge_alpha=1.0,
        )
    ).fit(holdout.train)


@pytest.fixture(scope="module")
def calibrator(holdout, model):
    return AdvancedPaceCalibrator().fit(
        model,
        holdout.train,
        holdout.validation,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"coverage": 0},
        {"coverage": 1},
        {"coverage": True},
        {"coverage": float("nan")},
        {"coverage": float("inf")},
        {"minimum_calibration_rows": 0},
        {"minimum_calibration_races": 0},
        {"minimum_lap_time_seconds": 0},
        {"minimum_lap_time_seconds": float("inf")},
        {"method": "invalid"},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceUncertaintyConfig(**changes)


def test_configuration_fingerprint():
    config = AdvancedPaceUncertaintyConfig()

    changed = replace(
        config,
        coverage=0.80,
    )

    assert config.fingerprint != changed.fingerprint


@pytest.mark.parametrize(
    ("count", "coverage", "expected"),
    [
        (9, 0.90, 9),
        (19, 0.95, 19),
        (99, 0.99, 99),
        (10, 0.50, 6),
        (30, 0.90, 28),
    ],
)
def test_conformal_rank(
    count,
    coverage,
    expected,
):
    assert (
        conformal_quantile_rank(
            count,
            coverage,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("count", "coverage"),
    [
        (1, 0.90),
        (8, 0.90),
        (18, 0.95),
        (0, 0.90),
        (10, 1.0),
    ],
)
def test_unsupported_conformal_rank(
    count,
    coverage,
):
    with pytest.raises(AdvancedPaceModelError):
        conformal_quantile_rank(
            count,
            coverage,
        )


def test_conformal_quantile():
    scores = np.asarray([5.0, 1.0, 4.0, 2.0, 3.0])

    assert (
        conformal_absolute_quantile(
            scores,
            0.50,
        )
        == 3.0
    )


@pytest.mark.parametrize(
    "scores",
    [
        [],
        [-1.0, 1.0],
        [float("nan")],
        [float("inf")],
        [[1.0, 2.0]],
    ],
)
def test_invalid_calibration_scores(scores):
    with pytest.raises(AdvancedPaceModelError):
        conformal_absolute_quantile(
            np.asarray(scores),
            0.50,
        )


def test_absolute_residuals():
    actual = np.asarray([90.0, 91.0, 92.0])

    predicted = np.asarray([91.0, 89.0, 92.0])

    np.testing.assert_array_equal(
        absolute_residuals(actual, predicted),
        [1.0, 2.0, 0.0],
    )


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        ([], []),
        ([90], [90, 91]),
        ([0], [90]),
        ([90], [-1]),
        ([float("nan")], [90]),
        ([90], [float("inf")]),
    ],
)
def test_invalid_residuals(actual, predicted):
    with pytest.raises(AdvancedPaceModelError):
        absolute_residuals(
            np.asarray(actual),
            np.asarray(predicted),
        )


def test_calibration_provenance(
    holdout,
    model,
    calibrator,
):
    summary = calibrator.summary

    assert summary.model_configuration_fingerprint == model.config.fingerprint

    assert summary.model_training_partition_fingerprint == holdout.train.fingerprint

    assert summary.calibration_partition_fingerprint == holdout.validation.fingerprint


def test_calibration_inventory(
    holdout,
    calibrator,
):
    summary = calibrator.summary

    assert summary.calibration_rows == holdout.validation.row_count

    assert summary.calibration_races == holdout.validation.race_count

    assert summary.calibration_score_count == 30

    assert summary.quantile_rank == 28


def test_positive_ordered_intervals(
    holdout,
    model,
    calibrator,
):
    intervals = calibrator.predict_partition(
        model,
        holdout.validation,
    )

    assert intervals.row_count == 30

    assert np.isfinite(intervals.point).all()
    assert np.isfinite(intervals.lower).all()
    assert np.isfinite(intervals.upper).all()

    assert (intervals.lower > 0).all()

    assert (intervals.lower <= intervals.point).all()

    assert (intervals.point <= intervals.upper).all()


def test_point_predictions_preserved(
    holdout,
    model,
    calibrator,
):
    intervals = calibrator.predict_partition(
        model,
        holdout.validation,
    )

    np.testing.assert_array_equal(
        intervals.point,
        model.predict_partition(holdout.validation),
    )


def test_interval_arrays_read_only(
    holdout,
    model,
    calibrator,
):
    intervals = calibrator.predict_partition(
        model,
        holdout.validation,
    )

    assert not intervals.point.flags.writeable
    assert not intervals.lower.flags.writeable
    assert not intervals.upper.flags.writeable


def test_interval_width(
    holdout,
    model,
    calibrator,
):
    intervals = calibrator.predict_partition(
        model,
        holdout.validation,
    )

    np.testing.assert_allclose(
        intervals.widths,
        2 * calibrator.summary.interval_radius_seconds,
    )


def test_calibration_coverage_diagnostics(
    holdout,
    model,
    calibrator,
):
    intervals = calibrator.predict_partition(
        model,
        holdout.validation,
    )

    result = evaluate_interval_partition(
        holdout.validation,
        intervals,
    )

    assert result.overall.empirical_coverage >= 0.90

    assert result.race_count == 1

    assert result.macro_coverage == result.overall.empirical_coverage


def test_unfitted_calibrator(
    holdout,
    model,
):
    with pytest.raises(
        AdvancedPaceModelError,
        match="not been fitted",
    ):
        AdvancedPaceCalibrator().predict_partition(
            model,
            holdout.validation,
        )


def test_refit_rejected(
    holdout,
    model,
    calibrator,
):
    with pytest.raises(
        AdvancedPaceModelError,
        match="already fitted",
    ):
        calibrator.fit(
            model,
            holdout.train,
            holdout.validation,
        )


def test_test_calibration_rejected(
    holdout,
    model,
):
    with pytest.raises(
        AdvancedPaceModelError,
        match="Invalid calibration partition",
    ):
        AdvancedPaceCalibrator().fit(
            model,
            holdout.train,
            holdout.test,
        )


def test_calibration_overlap_rejected(
    holdout,
    model,
):
    overlapping = RaceContextPartition(
        name="calibration",
        race_keys=holdout.train.race_keys,
        dataset=holdout.train.dataset,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="race overlap",
    ):
        AdvancedPaceCalibrator().fit(
            model,
            holdout.train,
            overlapping,
        )


def test_insufficient_calibration_rows(
    holdout,
    model,
):
    config = AdvancedPaceUncertaintyConfig(
        minimum_calibration_rows=1000,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="Insufficient calibration rows",
    ):
        AdvancedPaceCalibrator(config).fit(
            model,
            holdout.train,
            holdout.validation,
        )


def test_insufficient_calibration_races(
    holdout,
    model,
):
    config = AdvancedPaceUncertaintyConfig(
        minimum_calibration_races=2,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="Insufficient calibration races",
    ):
        AdvancedPaceCalibrator(config).fit(
            model,
            holdout.train,
            holdout.validation,
        )


def test_race_maximum_scores(holdout):
    residuals = np.arange(
        holdout.validation.row_count,
        dtype=np.float64,
    )

    scores = race_maximum_scores(
        holdout.validation,
        residuals,
    )

    np.testing.assert_array_equal(
        scores,
        [29.0],
    )


def test_race_maximum_insufficient_scores(
    holdout,
    model,
):
    config = AdvancedPaceUncertaintyConfig(
        method=AdvancedPaceCalibrationMethod.RACE_MAXIMUM,
        coverage=0.90,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="Insufficient calibration scores",
    ):
        AdvancedPaceCalibrator(config).fit(
            model,
            holdout.train,
            holdout.validation,
        )


def test_race_maximum_supported_coverage(
    holdout,
    model,
):
    config = AdvancedPaceUncertaintyConfig(
        method=AdvancedPaceCalibrationMethod.RACE_MAXIMUM,
        coverage=0.50,
    )

    calibrated = AdvancedPaceCalibrator(config).fit(
        model,
        holdout.train,
        holdout.validation,
    )

    assert calibrated.summary.calibration_score_count == 1

    assert (
        calibrated.summary.interval_radius_seconds
        == calibrated.summary.maximum_absolute_residual_seconds
    )


def test_different_model_rejected(
    holdout,
    model,
    calibrator,
):
    different = AdvancedPaceModel(model.config).fit(holdout.train)

    with pytest.raises(
        AdvancedPaceModelError,
        match="different model instance",
    ):
        calibrator.predict_partition(
            different,
            holdout.validation,
        )


def test_empty_prediction_intervals(
    holdout,
    model,
    calibrator,
):
    features = holdout.validation.matrix().features.iloc[:0]

    intervals = calibrator.predict(
        model,
        features,
    )

    assert intervals.row_count == 0


def test_interval_metric_calculation():
    intervals = AdvancedPacePredictionIntervals(
        point=np.asarray([90.0, 90.0, 90.0]),
        lower=np.asarray([89.0, 89.0, 89.0]),
        upper=np.asarray([91.0, 91.0, 91.0]),
        nominal_coverage=0.80,
    )

    metrics = calculate_interval_metrics(
        np.asarray([90.0, 88.0, 92.0]),
        intervals,
    )

    assert metrics.covered_rows == 1
    assert metrics.below_interval_rows == 1
    assert metrics.above_interval_rows == 1

    assert metrics.empirical_coverage == pytest.approx(1 / 3)

    assert metrics.mean_width_seconds == 2.0

    assert metrics.mean_interval_score == pytest.approx(26 / 3)


def test_interval_boundary_inclusion():
    intervals = AdvancedPacePredictionIntervals(
        point=np.asarray([90.0, 90.0]),
        lower=np.asarray([89.0, 89.0]),
        upper=np.asarray([91.0, 91.0]),
        nominal_coverage=0.90,
    )

    metrics = calculate_interval_metrics(
        np.asarray([89.0, 91.0]),
        intervals,
    )

    assert metrics.empirical_coverage == 1.0


def test_residual_collection(holdout, model):
    result = AdvancedPaceResidualCollector(maximum_folds=2).collect(
        holdout,
        model.config,
    )

    assert result.fold_count == 2
    assert result.row_count == 60

    assert np.isfinite(result.residuals).all()

    assert result.training_partition_fingerprint == holdout.train.fingerprint

    assert len({record.row_key for record in result.records}) == result.row_count

    assert result.payload()["test_evaluated"] is False


def test_residual_race_isolation(
    holdout,
    model,
):
    result = AdvancedPaceResidualCollector(maximum_folds=3).collect(
        holdout,
        model.config,
    )

    observed = {
        (
            record.season,
            record.round_number,
        )
        for record in result.records
    }

    assert observed.issubset(holdout.train.race_keys)

    assert not observed.intersection(holdout.validation.race_keys)

    assert not observed.intersection(holdout.test.race_keys)


def test_integrated_uncertainty_pipeline(
    holdout,
):
    configs = tuple(
        AdvancedPaceModelConfig(
            kind=kind,
            n_estimators=8,
            max_iter=10,
            max_depth=4,
            min_samples_leaf=3,
        )
        for kind in AdvancedPaceModelKind
    )

    training = AdvancedPaceTrainer(configs).fit(holdout)

    result = AdvancedPaceUncertaintyPipeline().fit(
        holdout,
        training,
    )

    assert result.candidate_count == 6

    assert result.payload()["test_evaluated"] is False

    for candidate in result.candidates:
        assert (
            candidate.calibrator.summary.calibration_partition_fingerprint
            == holdout.validation.fingerprint
        )

        assert candidate.calibration_diagnostics.overall.empirical_coverage >= 0.90


def test_pipeline_does_not_score_test(
    holdout,
    monkeypatch,
):
    training = AdvancedPaceTrainer(
        (
            AdvancedPaceModelConfig(
                kind=AdvancedPaceModelKind.RIDGE,
            ),
        )
    ).fit(holdout)

    original = AdvancedPaceModel.predict_partition

    def guarded_predict(model, partition):
        assert partition.name != "test"

        return original(model, partition)

    monkeypatch.setattr(
        AdvancedPaceModel,
        "predict_partition",
        guarded_predict,
    )

    result = AdvancedPaceUncertaintyPipeline().fit(
        holdout,
        training,
    )

    assert result.candidate_count == 1
