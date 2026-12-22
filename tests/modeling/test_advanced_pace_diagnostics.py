from dataclasses import replace

import numpy as np
import pytest
from test_advanced_pace_final_evaluation import (
    make_candidates,
    make_config,
)
from test_advanced_pace_tuning import (
    make_dataset,
)

from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
)
from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceAcceptanceConfig,
    AdvancedPaceAcceptanceEvaluator,
    AdvancedPaceAcceptanceStatus,
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_diagnostics import (
    calculate_race_stability,
    calculate_residual_diagnostics,
    diagnose_advanced_pace_model,
)
from f1_rsai.modeling.advanced_pace_diagnostics_pipeline import (
    AdvancedPaceDiagnosticsConfig,
    AdvancedPaceDiagnosticsPipeline,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplitter,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluator,
)
from f1_rsai.modeling.advanced_pace_importance import (
    AdvancedPaceImportanceConfig,
    AdvancedPacePermutationImportance,
)


@pytest.fixture(scope="module")
def split():
    return AdvancedPaceEvaluationSplitter().split(make_dataset())


@pytest.fixture(scope="module")
def result(split):
    return AdvancedPaceFinalEvaluator(make_config()).evaluate(
        split,
        candidates=make_candidates(),
    )


@pytest.fixture(scope="module")
def champion(result):
    return result.tuning.training.candidate(result.selection.champion_kind).model


@pytest.fixture(scope="module")
def diagnostics(split, result):
    config = AdvancedPaceDiagnosticsConfig(importance=AdvancedPaceImportanceConfig(repeats=2))

    return AdvancedPaceDiagnosticsPipeline(config).evaluate(
        split,
        result,
        evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
    )


def test_residual_sign():
    actual = np.array([90.0, 90.0, 90.0])

    predicted = np.array([89.0, 90.0, 93.0])

    result = calculate_residual_diagnostics(
        actual,
        predicted,
    )

    assert result.row_count == 3

    assert result.mean_error_seconds == pytest.approx(2 / 3)

    assert result.mean_absolute_error_seconds == pytest.approx(4 / 3)

    assert result.minimum_error_seconds == -1

    assert result.maximum_error_seconds == 3

    assert result.underprediction_fraction == pytest.approx(1 / 3)

    assert result.overprediction_fraction == pytest.approx(1 / 3)

    assert result.exact_prediction_fraction == pytest.approx(1 / 3)


def test_exact_predictions():
    actual = np.array([90.0, 91.0, 92.0])

    result = calculate_residual_diagnostics(
        actual,
        actual,
    )

    assert result.mean_error_seconds == 0

    assert result.mean_absolute_error_seconds == 0

    assert result.standard_deviation_seconds == 0

    assert result.absolute_error_p99_seconds == 0

    assert result.exact_prediction_fraction == 1


def test_error_thresholds():
    actual = np.array([90.0] * 4)

    predicted = np.array([91.0, 92.0, 95.0, 96.0])

    result = calculate_residual_diagnostics(
        actual,
        predicted,
    )

    assert result.error_above_one_second_fraction == 0.75

    assert result.error_above_two_seconds_fraction == 0.5

    assert result.error_above_five_seconds_fraction == 0.25


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        ([], []),
        ([90], [90, 91]),
        ([90], [float("nan")]),
        ([float("inf")], [90]),
        ([0], [90]),
        ([90], [-1]),
        ([[90]], [[90]]),
        ([1e308, 1e308], [1, 1]),
    ],
)
def test_invalid_residual_inputs(
    actual,
    predicted,
):
    with pytest.raises(AdvancedPaceModelError):
        calculate_residual_diagnostics(
            np.asarray(
                actual,
                dtype=np.float64,
            ),
            np.asarray(
                predicted,
                dtype=np.float64,
            ),
        )


def test_race_stability(result):
    stability = calculate_race_stability(result.champion.point)

    assert stability.race_count == (result.champion.point.race_count)

    assert stability.best_race_mae_seconds <= (stability.worst_race_mae_seconds)

    assert stability.macro_mae_seconds == (result.champion.point.macro_mae_seconds)


def test_validation_diagnostics(
    champion,
    split,
):
    result = diagnose_advanced_pace_model(
        champion,
        split.validation,
    )

    assert result.partition_name == "validation"

    assert result.partition_fingerprint == (split.validation.fingerprint)

    assert result.residuals.row_count == (split.validation.row_count)


@pytest.mark.parametrize(
    "partition_name",
    [
        "train",
        "calibration",
        "test",
    ],
)
def test_reserved_diagnostic_partitions(
    champion,
    split,
    partition_name,
):
    with pytest.raises(
        AdvancedPaceModelError,
        match="validation",
    ):
        diagnose_advanced_pace_model(
            champion,
            getattr(
                split,
                partition_name,
            ),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"repeats": 0},
        {"repeats": 101},
        {"repeats": True},
        {"random_state": -1},
        {"random_state": 2**32},
    ],
)
def test_invalid_importance_config(changes):
    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceImportanceConfig(**changes)


def test_importance_inventory(diagnostics):
    importance = diagnostics.importance

    assert importance.feature_count == 45

    assert importance.permutation_count == 90

    assert (
        tuple(feature.feature_name for feature in importance.features) == RACE_CONTEXT_FEATURE_NAMES
    )


def test_importance_finite(diagnostics):
    for feature in diagnostics.importance.features:
        assert np.isfinite(feature.mean_importance_seconds)

        assert np.isfinite(feature.standard_deviation_seconds)

        assert len(feature.repeat_importances_seconds) == 2


def test_importance_ranking(diagnostics):
    values = [feature.mean_importance_seconds for feature in diagnostics.importance.ranking()]

    assert values == sorted(
        values,
        reverse=True,
    )


def test_importance_determinism(
    champion,
    split,
    diagnostics,
):
    repeated = AdvancedPacePermutationImportance(AdvancedPaceImportanceConfig(repeats=2)).evaluate(
        champion,
        split.validation,
    )

    assert repeated.payload() == (diagnostics.importance.payload())


def test_importance_preserves_predictions(
    champion,
    split,
):
    before = champion.predict_partition(split.validation)

    AdvancedPacePermutationImportance(AdvancedPaceImportanceConfig(repeats=1)).evaluate(
        champion,
        split.validation,
    )

    after = champion.predict_partition(split.validation)

    np.testing.assert_array_equal(
        before,
        after,
    )


def test_importance_rejects_test(
    champion,
    split,
):
    with pytest.raises(
        AdvancedPaceModelError,
        match="validation",
    ):
        AdvancedPacePermutationImportance().evaluate(
            champion,
            split.test,
        )


def test_importance_missing_feature(diagnostics):
    feature = next(
        item
        for item in diagnostics.importance.features
        if item.feature_name == ("scheduled_race_progress")
    )

    assert feature.mean_importance_seconds == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"minimum_training_races": 0},
        {"minimum_test_races": True},
        {"maximum_test_macro_mae_seconds": -1},
        {"maximum_absolute_bias_seconds": float("nan")},
        {"maximum_coverage_shortfall": 1},
        {"minimum_baseline_improvement_percent": 101},
    ],
)
def test_invalid_acceptance_config(changes):
    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceAcceptanceConfig(**changes)


def test_synthetic_evidence_rejected(diagnostics):
    report = diagnostics.acceptance

    assert report.status is (AdvancedPaceAcceptanceStatus.INSUFFICIENT_EVIDENCE)

    assert not report.accepted

    assert any(check.name == "historical_evidence" for check in report.failed_checks)


def test_acceptance_inventory(diagnostics):
    assert len(diagnostics.acceptance.checks) == 12


def test_acceptance_coverage_threshold(
    diagnostics,
):
    check = next(
        check
        for check in diagnostics.acceptance.checks
        if check.name == ("independent_interval_coverage")
    )

    assert check.threshold == pytest.approx(0.85)


def test_strict_performance_threshold(
    split,
    result,
):
    config = AdvancedPaceAcceptanceConfig(
        minimum_training_races=1,
        minimum_calibration_races=1,
        minimum_test_races=1,
        maximum_test_macro_mae_seconds=0,
    )

    report = AdvancedPaceAcceptanceEvaluator(config).evaluate(
        result,
        evidence_kind=(AdvancedPaceEvidenceKind.HISTORICAL),
        training_races=split.train.race_count,
        calibration_races=(split.calibration.race_count),
    )

    assert report.status is (AdvancedPaceAcceptanceStatus.REJECTED)

    assert any(check.name == "test_macro_mae" for check in report.failed_checks)


def test_training_inventory_mismatch(
    split,
    result,
):
    with pytest.raises(
        AdvancedPaceModelError,
        match="training inventory",
    ):
        AdvancedPaceAcceptanceEvaluator().evaluate(
            result,
            evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
            training_races=(split.train.race_count + 1),
            calibration_races=(split.calibration.race_count),
        )


def test_pipeline_provenance(
    split,
    result,
    diagnostics,
):
    assert diagnostics.split_fingerprint == (split.fingerprint)

    assert diagnostics.evaluation_fingerprint == (result.fingerprint)

    assert diagnostics.importance.partition_fingerprint == split.validation.fingerprint


def test_pipeline_split_mismatch(
    split,
    result,
):
    modified = replace(
        result,
        split_fingerprint="0" * 64,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="split mismatch",
    ):
        AdvancedPaceDiagnosticsPipeline().evaluate(
            split,
            modified,
            evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
        )


def test_champion_unchanged(
    result,
    diagnostics,
):
    assert diagnostics.champion_kind == (result.selection.champion_kind.value)

    assert (
        diagnostics.diagnostics.configuration_fingerprint
        == result.selection.configuration_fingerprint
    )


def test_diagnostics_payload(diagnostics):
    payload = diagnostics.payload()

    assert payload["champion_changed"] is False

    assert payload["test_used_for_feature_importance"] is False

    assert payload["deployment_authorized"] is False


def test_diagnostics_fingerprint(diagnostics):
    assert len(diagnostics.fingerprint) == 64
