from dataclasses import replace

import pytest
from test_tyre_compound_nonlinear_model import (
    make_mixed_dataset,
)
from test_tyre_uncertainty import (
    HARD,
    make_calibration_dataset,
)

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_historical_evaluation import (
    CANDIDATE_KINDS,
    TyreHistoricalEvaluator,
    evaluate_interval_coverage,
    select_validation_candidate,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreUncertaintyStatus,
)
from f1_rsai.modeling.tyre_validation_metrics import (
    compound_evaluation_metrics,
    evaluation_metrics,
)
from f1_rsai.modeling.tyre_validation_split import (
    TyreValidationPartition,
    partition_dataset,
)


@pytest.fixture(scope="module")
def dataset():
    return make_mixed_dataset(
        kind=TyreDegradationModelKind.LINEAR,
        races=24,
        laps=22,
    )


@pytest.fixture(scope="module")
def result(dataset):
    return TyreHistoricalEvaluator().evaluate(dataset)


def test_exact_metrics():
    source = make_calibration_dataset(
        races=1,
        observations_per_race=2,
    )

    rows = (
        replace(
            source.observations[0],
            observed_degradation_seconds=0.0,
            predicted_degradation_seconds=1.0,
        ),
        replace(
            source.observations[1],
            observed_degradation_seconds=2.0,
            predicted_degradation_seconds=0.0,
        ),
    )

    metrics = evaluation_metrics(rows)

    assert metrics.mae_seconds == pytest.approx(1.5)

    assert metrics.rmse_seconds == pytest.approx(2.5**0.5)

    assert metrics.bias_seconds == pytest.approx(-0.5)


def test_race_balancing():
    source = make_calibration_dataset(
        races=2,
        observations_per_race=3,
    )

    rows = (
        *(
            replace(
                row,
                observed_degradation_seconds=0.0,
                predicted_degradation_seconds=0.0,
            )
            for row in source.observations[:3]
        ),
        replace(
            source.observations[-1],
            observed_degradation_seconds=2.0,
            predicted_degradation_seconds=0.0,
        ),
    )

    metrics = evaluation_metrics(rows)

    assert metrics.mae_seconds == pytest.approx(0.5)

    assert metrics.race_balanced_mae_seconds == pytest.approx(1.0)

    assert metrics.rmse_seconds == pytest.approx(1.0)

    assert metrics.race_balanced_rmse_seconds == pytest.approx(2.0**0.5)


def test_empty_metrics_rejected():
    with pytest.raises(TyreDegradationError):
        evaluation_metrics(())


def test_duplicate_metrics_rejected():
    row = make_calibration_dataset().observations[0]

    with pytest.raises(
        TyreDegradationError,
        match="Duplicate",
    ):
        evaluation_metrics((row, row))


def test_mixed_models_rejected():
    source = make_calibration_dataset()

    rows = (
        source.observations[0],
        replace(
            source.observations[1],
            model_fingerprint="f" * 64,
        ),
    )

    with pytest.raises(
        TyreDegradationError,
        match="mixed models",
    ):
        evaluation_metrics(rows)


def test_zero_baseline_improvement_unavailable():
    row = replace(
        make_calibration_dataset().observations[0],
        observed_degradation_seconds=0.0,
    )

    assert evaluation_metrics((row,)).baseline_improvement_fraction is None


def test_missing_compound_metrics_explicit():
    source = make_calibration_dataset()

    metrics = compound_evaluation_metrics(source.observations)

    assert len(metrics) == 3

    for item in metrics:
        assert (item.metrics is not None) == (item.compound == HARD)


def test_candidate_inventory(result):
    assert tuple(candidate.kind for candidate in result.validation_candidates) == CANDIDATE_KINDS


def test_training_partition_provenance(dataset, result):
    training = partition_dataset(
        dataset,
        result.split,
        TyreValidationPartition.TRAIN,
    )

    assert result.training_dataset_fingerprint == training.fingerprint

    assert (
        result.fitted_model.linear_result.pooled_fit.summary.adjusted_dataset_fingerprint
        == training.fingerprint
    )


def test_validation_selection(result):
    selected = select_validation_candidate(result.validation_candidates)

    assert selected.kind == result.selected_kind

    assert selected.metrics.race_balanced_rmse_seconds == min(
        candidate.metrics.race_balanced_rmse_seconds for candidate in result.validation_candidates
    )


def test_common_candidate_inventory(result):
    inventories = {
        tuple(row.row_key for row in candidate.predictions.observations)
        for candidate in result.validation_candidates
    }

    assert len(inventories) == 1


def test_validation_predictions_only(result):
    allowed = set(result.split.validation_races)

    for candidate in result.validation_candidates:
        assert {row.race_key for row in candidate.predictions.observations} == allowed


def test_calibration_predictions_only(result):
    assert {row.race_key for row in result.calibration_predictions.observations} == set(
        result.split.calibration_races
    )


def test_test_predictions_only(result):
    assert {row.race_key for row in result.test_evaluation.predictions.observations} == set(
        result.split.test_races
    )


def test_selected_model_frozen(result):
    selected = select_validation_candidate(result.validation_candidates)

    assert (
        selected.predictions.model_fingerprint
        == result.calibration.model_fingerprint
        == result.test_evaluation.predictions.model_fingerprint
    )


def test_calibration_available(result):
    assert result.calibration.pooled.status == TyreUncertaintyStatus.CALIBRATED

    assert result.calibration.pooled.radius_seconds is not None


def test_prediction_inventory_reconciles(result):
    batches = (
        *(candidate.predictions for candidate in result.validation_candidates),
        result.calibration_predictions,
        result.test_evaluation.predictions,
    )

    for batch in batches:
        assert batch.source_observations == (
            batch.reference_observations + batch.outside_training_domain + len(batch.observations)
        )


def test_synthetic_prediction_coverage(result):
    assert result.test_evaluation.predictions.prediction_coverage == 1.0


def test_synthetic_model_accuracy(result):
    assert result.test_evaluation.metrics.race_balanced_rmse_seconds < 1e-5


def test_compound_metrics_reconcile(result):
    assert (
        sum(
            item.metrics.observations
            for item in result.test_compound_metrics
            if item.metrics is not None
        )
        == result.test_evaluation.metrics.observations
    )


def test_coverage_inventory(result):
    coverage = result.test_coverage

    assert (
        coverage.observations + coverage.unavailable_observations
        == result.test_evaluation.metrics.observations
    )

    assert coverage.fully_covered_races <= coverage.fully_evaluable_races <= coverage.races


def test_coverage_model_mismatch(result):
    with pytest.raises(
        TyreDegradationError,
        match="model mismatch",
    ):
        evaluate_interval_coverage(
            replace(
                result.test_evaluation.predictions,
                model_fingerprint="f" * 64,
                observations=tuple(
                    replace(
                        row,
                        model_fingerprint="f" * 64,
                    )
                    for row in (result.test_evaluation.predictions.observations)
                ),
            ),
            result.calibration,
        )


def test_invalid_candidate_inventory(result):
    with pytest.raises(
        TyreDegradationError,
        match="inventory mismatch",
    ):
        select_validation_candidate(result.validation_candidates[:-1])


def test_candidate_dataset_mismatch(result):
    candidates = result.validation_candidates

    modified = replace(
        candidates[-1],
        predictions=replace(
            candidates[-1].predictions,
            dataset_fingerprint="f" * 64,
        ),
    )

    with pytest.raises(
        TyreDegradationError,
        match="different datasets",
    ):
        select_validation_candidate((*candidates[:-1], modified))


def test_deterministic_evaluation(dataset, result):
    repeated = TyreHistoricalEvaluator().evaluate(dataset)

    assert repeated.fingerprint() == result.fingerprint()


def test_single_race_evaluation_rejected():
    dataset = make_mixed_dataset(
        races=1,
    )

    with pytest.raises(
        TyreDegradationError,
        match="Insufficient races",
    ):
        TyreHistoricalEvaluator().evaluate(dataset)


def test_no_unsupported_acceptance_claim(result):
    payload = result.payload()

    assert payload["historical_acceptance_established"] is False
    assert payload["deployment_authorized"] is False
    assert payload["selection_partition"] == "validation"
    assert payload["evaluation_partition"] == "test"
