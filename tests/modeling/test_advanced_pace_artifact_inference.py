import numpy as np
import pytest
from test_advanced_pace_final_evaluation import (
    make_candidates,
    make_config,
)
from test_advanced_pace_tuning import (
    make_dataset,
)

from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_artifact_contract import (
    AdvancedPaceArtifactError,
)
from f1_rsai.modeling.advanced_pace_artifact_inference import (
    load_artifact_predictor,
)
from f1_rsai.modeling.advanced_pace_artifact_store import (
    AdvancedPaceArtifactStore,
)
from f1_rsai.modeling.advanced_pace_diagnostics_pipeline import (
    AdvancedPaceDiagnosticsConfig,
    AdvancedPaceDiagnosticsPipeline,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplitter,
)
from f1_rsai.modeling.advanced_pace_experiment import (
    AdvancedPaceExperiment,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluator,
)
from f1_rsai.modeling.advanced_pace_importance import (
    AdvancedPaceImportanceConfig,
)
from f1_rsai.modeling.advanced_pace_uncertainty import (
    AdvancedPaceCalibrator,
)


@pytest.fixture(scope="module")
def split():
    return AdvancedPaceEvaluationSplitter().split(make_dataset())


@pytest.fixture(scope="module")
def experiment(split):
    evaluation = AdvancedPaceFinalEvaluator(make_config()).evaluate(
        split,
        candidates=make_candidates(),
    )

    diagnostics = AdvancedPaceDiagnosticsPipeline(
        AdvancedPaceDiagnosticsConfig(importance=AdvancedPaceImportanceConfig(repeats=1))
    ).evaluate(
        split,
        evaluation,
        evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
    )

    return AdvancedPaceExperiment(
        split=split,
        evaluation=evaluation,
        diagnostics=diagnostics,
    )


@pytest.fixture
def store(tmp_path):
    return AdvancedPaceArtifactStore(tmp_path / "artifacts")


@pytest.fixture
def stored(store, experiment):
    return store.save(experiment)


def test_restored_interval_predictions(
    store,
    stored,
    experiment,
    split,
):
    predictor = load_artifact_predictor(
        store,
        stored.manifest.experiment_fingerprint,
        trusted=True,
        expected_manifest_fingerprint=(stored.manifest.fingerprint),
    )

    calibrator = AdvancedPaceCalibrator(experiment.evaluation.configuration.uncertainty)

    calibrator.fit(
        experiment.champion_model,
        split.train,
        split.calibration,
    )

    expected = calibrator.predict_partition(
        experiment.champion_model,
        split.validation,
    )

    restored = predictor.predict(split.validation.matrix().features)

    np.testing.assert_array_equal(
        restored.point,
        expected.point,
    )

    np.testing.assert_array_equal(
        restored.lower,
        expected.lower,
    )

    np.testing.assert_array_equal(
        restored.upper,
        expected.upper,
    )

    assert restored.nominal_coverage == expected.nominal_coverage


def test_untrusted_interval_predictor(
    store,
    stored,
):
    with pytest.raises(AdvancedPaceArtifactError):
        load_artifact_predictor(
            store,
            stored.manifest.experiment_fingerprint,
            expected_manifest_fingerprint=(stored.manifest.fingerprint),
        )


def test_interval_predictor_wrong_pin(
    store,
    stored,
):
    with pytest.raises(
        AdvancedPaceArtifactError,
        match="manifest mismatch",
    ):
        load_artifact_predictor(
            store,
            stored.manifest.experiment_fingerprint,
            trusted=True,
            expected_manifest_fingerprint="0" * 64,
        )


def test_interval_predictor_inventory(
    store,
    stored,
    split,
):
    predictor = load_artifact_predictor(
        store,
        stored.manifest.experiment_fingerprint,
        trusted=True,
        expected_manifest_fingerprint=(stored.manifest.fingerprint),
    )

    intervals = predictor.predict(split.validation.matrix().features)

    assert intervals.row_count == split.validation.row_count

    assert np.all(intervals.lower <= intervals.point)

    assert np.all(intervals.point <= intervals.upper)

    assert np.all(intervals.lower > 0)
