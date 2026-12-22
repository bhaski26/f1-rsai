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

from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_artifact_contract import (
    AdvancedPaceArtifactConflict,
    AdvancedPaceArtifactError,
    AdvancedPaceArtifactEvidence,
    AdvancedPaceArtifactNotFound,
    validate_digest,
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
from f1_rsai.modeling.advanced_pace_experiment_runner import (
    AdvancedPaceExperimentRunner,
    AdvancedPaceExperimentRunnerConfig,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluator,
)
from f1_rsai.modeling.advanced_pace_importance import (
    AdvancedPaceImportanceConfig,
)
from f1_rsai.modeling.advanced_pace_test_registry import (
    AdvancedPaceTestRegistry,
    AdvancedPaceTestRunIdentity,
    AdvancedPaceTestRunStatus,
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


@pytest.fixture
def identity():
    return AdvancedPaceTestRunIdentity(
        source_dataset_fingerprint="1" * 64,
        test_partition_fingerprint="2" * 64,
    )


@pytest.fixture
def registry(tmp_path):
    return AdvancedPaceTestRegistry(tmp_path / "registry.sqlite3")


@pytest.mark.parametrize(
    "value",
    [
        "",
        "../artifact",
        "a" * 63,
        "a" * 65,
        "G" * 64,
        "A" * 64,
    ],
)
def test_invalid_digest(value):
    with pytest.raises(AdvancedPaceArtifactError):
        validate_digest(value)


def test_experiment_fingerprint(experiment):
    assert len(experiment.fingerprint) == 64

    assert experiment.fingerprint == experiment.fingerprint


def test_experiment_evidence(experiment):
    assert experiment.evidence is (AdvancedPaceArtifactEvidence.SYNTHETIC)

    assert experiment.payload()["deployment_authorized"] is False


def test_experiment_provenance_mismatch(experiment):
    modified = replace(
        experiment.diagnostics,
        evaluation_fingerprint="0" * 64,
    )

    with pytest.raises(
        AdvancedPaceArtifactError,
        match="provenance mismatch",
    ):
        replace(
            experiment,
            diagnostics=modified,
        )


def test_artifact_inventory(stored):
    assert {item.name for item in stored.directory.iterdir()} == {
        "manifest.json",
        "report.json",
        "champion.joblib",
    }


def test_artifact_fingerprint(
    stored,
    experiment,
):
    assert stored.manifest.experiment_fingerprint == experiment.fingerprint

    assert len(stored.manifest.fingerprint) == 64


def test_artifact_reload(
    store,
    stored,
):
    loaded = store.load(stored.manifest.experiment_fingerprint)

    assert loaded.manifest == stored.manifest
    assert loaded.report == stored.report


def test_idempotent_save(
    store,
    stored,
    experiment,
):
    repeated = store.save(experiment)

    assert repeated.directory == stored.directory

    assert repeated.manifest == stored.manifest


def test_missing_artifact(store):
    with pytest.raises(AdvancedPaceArtifactNotFound):
        store.load("0" * 64)


def test_untrusted_model_rejected(
    store,
    stored,
):
    with pytest.raises(
        AdvancedPaceArtifactError,
        match="Explicit trusted",
    ):
        store.load_trusted_model(
            stored.manifest.experiment_fingerprint,
            expected_manifest_fingerprint=(stored.manifest.fingerprint),
        )


def test_wrong_manifest_pin(
    store,
    stored,
):
    with pytest.raises(
        AdvancedPaceArtifactError,
        match="manifest fingerprint mismatch",
    ):
        store.load_trusted_model(
            stored.manifest.experiment_fingerprint,
            trusted=True,
            expected_manifest_fingerprint="0" * 64,
        )


def test_model_round_trip(
    store,
    stored,
    experiment,
    split,
):
    model = store.load_trusted_model(
        stored.manifest.experiment_fingerprint,
        trusted=True,
        expected_manifest_fingerprint=(stored.manifest.fingerprint),
    )

    expected = experiment.champion_model.predict_partition(split.validation)

    actual = model.predict_partition(split.validation)

    np.testing.assert_array_equal(
        expected,
        actual,
    )

    assert model.fit_summary == (experiment.champion_model.fit_summary)


@pytest.mark.parametrize(
    "filename",
    [
        "report.json",
        "champion.joblib",
    ],
)
def test_artifact_tampering(
    store,
    stored,
    filename,
):
    path = stored.directory / filename

    with path.open("ab") as handle:
        handle.write(b"tampered")

    with pytest.raises(
        AdvancedPaceArtifactError,
        match="integrity failure",
    ):
        store.load(stored.manifest.experiment_fingerprint)


def test_unexpected_artifact_file(
    store,
    stored,
):
    (stored.directory / "unexpected.txt").write_text(
        "unexpected",
        encoding="utf-8",
    )

    with pytest.raises(
        AdvancedPaceArtifactError,
        match="directory inventory",
    ):
        store.load(stored.manifest.experiment_fingerprint)


def test_manifest_tampering(
    store,
    stored,
):
    path = stored.directory / "manifest.json"

    with path.open("ab") as handle:
        handle.write(b" ")

    with pytest.raises(
        AdvancedPaceArtifactError,
        match="Noncanonical",
    ):
        store.load(stored.manifest.experiment_fingerprint)


def test_report_loading_does_not_deserialize(
    store,
    stored,
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Report loading deserialized the model.")

    monkeypatch.setattr(
        "joblib.load",
        forbidden,
    )

    store.load(stored.manifest.experiment_fingerprint)


def test_registry_initially_empty(
    registry,
    identity,
):
    assert registry.get(identity) is None


def test_registry_begin(
    registry,
    identity,
):
    result = registry.begin(
        identity,
        protocol_fingerprint="3" * 64,
    )

    assert result.status is (AdvancedPaceTestRunStatus.STARTED)

    assert result.finished_at is None


def test_registry_duplicate(
    registry,
    identity,
):
    registry.begin(
        identity,
        protocol_fingerprint="3" * 64,
    )

    with pytest.raises(AdvancedPaceArtifactConflict):
        registry.begin(
            identity,
            protocol_fingerprint="4" * 64,
        )


def test_registry_complete(
    registry,
    identity,
):
    registry.begin(
        identity,
        protocol_fingerprint="3" * 64,
    )

    result = registry.complete(
        identity,
        experiment_fingerprint="4" * 64,
    )

    assert result.status is (AdvancedPaceTestRunStatus.COMPLETED)

    assert result.experiment_fingerprint == ("4" * 64)

    assert result.finished_at is not None


def test_registry_failed_run(
    registry,
    identity,
):
    registry.begin(
        identity,
        protocol_fingerprint="3" * 64,
    )

    result = registry.fail(identity)

    assert result.status is (AdvancedPaceTestRunStatus.FAILED)

    with pytest.raises(AdvancedPaceArtifactConflict):
        registry.begin(
            identity,
            protocol_fingerprint="4" * 64,
        )


def test_registry_terminal_state(
    registry,
    identity,
):
    registry.begin(
        identity,
        protocol_fingerprint="3" * 64,
    )

    registry.complete(
        identity,
        experiment_fingerprint="4" * 64,
    )

    with pytest.raises(AdvancedPaceArtifactConflict):
        registry.fail(identity)


def test_registry_reopen(
    registry,
    identity,
):
    original = registry.begin(
        identity,
        protocol_fingerprint="3" * 64,
    )

    reopened = AdvancedPaceTestRegistry(registry.path)

    assert reopened.get(identity) == original


def test_integrated_runner(
    store,
    registry,
    split,
):
    runner = AdvancedPaceExperimentRunner(
        store,
        registry,
        AdvancedPaceExperimentRunnerConfig(
            evaluation=make_config(),
            diagnostics=AdvancedPaceDiagnosticsConfig(
                importance=AdvancedPaceImportanceConfig(repeats=1)
            ),
        ),
    )

    result = runner.run(
        split,
        evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
        candidates=make_candidates(),
    )

    assert result.registration.status is (AdvancedPaceTestRunStatus.COMPLETED)

    assert (
        result.registration.experiment_fingerprint
        == result.artifact.manifest.experiment_fingerprint
    )

    assert result.artifact.report["deployment_authorized"] is False

    with pytest.raises(AdvancedPaceArtifactConflict):
        runner.run(
            split,
            evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
            candidates=make_candidates(),
        )


def test_runner_failure_registered(
    store,
    registry,
    split,
    monkeypatch,
):
    def fail_evaluation(*args, **kwargs):
        raise RuntimeError("Simulated evaluation failure.")

    monkeypatch.setattr(
        AdvancedPaceFinalEvaluator,
        "evaluate",
        fail_evaluation,
    )

    runner = AdvancedPaceExperimentRunner(
        store,
        registry,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated",
    ):
        runner.run(
            split,
            evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
            candidates=make_candidates(),
        )

    identity = AdvancedPaceTestRunIdentity(
        source_dataset_fingerprint=(split.train.dataset.source_dataset_fingerprint),
        test_partition_fingerprint=(split.test.fingerprint),
    )

    registered = registry.get(identity)

    assert registered is not None

    assert registered.status is (AdvancedPaceTestRunStatus.FAILED)
