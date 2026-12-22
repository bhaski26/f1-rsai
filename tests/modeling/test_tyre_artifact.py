import json
from dataclasses import replace

import pytest
from test_tyre_compound_nonlinear_model import (
    make_mixed_dataset,
)

from f1_rsai.modeling.tyre_artifact_builder import (
    TyreArtifactBuilder,
)
from f1_rsai.modeling.tyre_artifact_contract import (
    TyreArtifactCurveStatus,
    TyreArtifactError,
    TyreArtifactEvidence,
    TyreArtifactNotFound,
)
from f1_rsai.modeling.tyre_artifact_store import (
    MAXIMUM_ARTIFACT_BYTES,
    TyreArtifactStore,
    decode_tyre_artifact,
    encode_tyre_artifact,
)
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreDegradationModelKind,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT


@pytest.fixture(scope="module")
def fitted():
    dataset = make_mixed_dataset(
        races=3,
        laps=22,
    )

    return TyreCompoundNonlinearModel().fit(dataset)


@pytest.fixture
def artifact(fitted):
    return TyreArtifactBuilder().build(
        fitted,
        TyreDegradationModelKind.LINEAR,
    )


@pytest.mark.parametrize(
    "kind",
    list(TyreDegradationModelKind),
)
def test_all_model_families_roundtrip(fitted, kind):
    artifact = TyreArtifactBuilder().build(
        fitted,
        kind,
    )

    restored = decode_tyre_artifact(encode_tyre_artifact(artifact))

    assert restored == artifact
    assert restored.fingerprint() == artifact.fingerprint()


def test_complete_compound_inventory(artifact):
    assert tuple(entry.compound for entry in artifact.curves) == (HARD, MEDIUM, SOFT)


def test_fitted_model_provenance(artifact, fitted):
    assert artifact.fitted_model_fingerprint == fitted.fingerprint()


def test_training_provenance(artifact, fitted):
    assert artifact.training_dataset_fingerprint == (
        fitted.linear_result.pooled_fit.summary.adjusted_dataset_fingerprint
    )


def test_exploratory_evidence(artifact):
    assert artifact.evidence == TyreArtifactEvidence.EXPLORATORY

    assert artifact.evaluation_fingerprint is None


def test_compound_specific_status(artifact):
    assert all(
        entry.status == TyreArtifactCurveStatus.COMPOUND_SPECIFIC for entry in artifact.curves
    )


def test_curve_fingerprint_preserved(artifact, fitted):
    for entry in artifact.curves:
        assert entry.curve.fingerprint == (
            fitted.curve_for(
                entry.compound,
                artifact.model_kind,
            ).fingerprint
        )


def test_deterministic_serialization(artifact):
    assert encode_tyre_artifact(artifact) == encode_tyre_artifact(artifact)


def test_save_and_load(tmp_path, artifact):
    store = TyreArtifactStore(tmp_path)

    fingerprint = store.save(artifact)

    assert fingerprint == artifact.fingerprint()
    assert store.load(fingerprint) == artifact


def test_content_addressed_filename(tmp_path, artifact):
    store = TyreArtifactStore(tmp_path)

    fingerprint = store.save(artifact)

    assert store.path_for(fingerprint).name == (f"{fingerprint}.json")


def test_idempotent_save(tmp_path, artifact):
    store = TyreArtifactStore(tmp_path)

    first = store.save(artifact)
    second = store.save(artifact)

    assert first == second
    assert len(tuple(tmp_path.glob("*.json"))) == 1


def test_no_temporary_files_left(tmp_path, artifact):
    store = TyreArtifactStore(tmp_path)

    store.save(artifact)

    assert not tuple(tmp_path.glob("*.tmp"))


def test_missing_artifact(tmp_path):
    with pytest.raises(TyreArtifactNotFound):
        TyreArtifactStore(tmp_path).load("a" * 64)


@pytest.mark.parametrize(
    "identifier",
    [
        "",
        "../artifact",
        "..\\artifact",
        "A" * 64,
        "a" * 63,
        "g" * 64,
    ],
)
def test_invalid_storage_identifier(
    tmp_path,
    identifier,
):
    with pytest.raises(TyreArtifactError):
        TyreArtifactStore(tmp_path).path_for(identifier)


def test_corrupted_artifact_rejected(
    tmp_path,
    artifact,
):
    store = TyreArtifactStore(tmp_path)

    fingerprint = store.save(artifact)

    store.path_for(fingerprint).write_bytes(b"invalid json")

    with pytest.raises(TyreArtifactError):
        store.load(fingerprint)


def test_corrupted_artifact_not_overwritten(
    tmp_path,
    artifact,
):
    store = TyreArtifactStore(tmp_path)

    fingerprint = store.save(artifact)

    path = store.path_for(fingerprint)

    path.write_bytes(b"corrupted")

    with pytest.raises(TyreArtifactError):
        store.save(artifact)

    assert path.read_bytes() == b"corrupted"


def test_wrong_filename_rejected(
    tmp_path,
    artifact,
):
    store = TyreArtifactStore(tmp_path)

    path = store.path_for("f" * 64)

    path.write_bytes(encode_tyre_artifact(artifact))

    with pytest.raises(
        TyreArtifactError,
        match="filename fingerprint mismatch",
    ):
        store.load("f" * 64)


def test_fingerprint_tampering_rejected(artifact):
    envelope = json.loads(encode_tyre_artifact(artifact))

    envelope["fingerprint"] = "f" * 64

    with pytest.raises(
        TyreArtifactError,
        match="fingerprint mismatch",
    ):
        decode_tyre_artifact(json.dumps(envelope).encode())


def test_payload_tampering_rejected(artifact):
    envelope = json.loads(encode_tyre_artifact(artifact))

    envelope["artifact"]["maximum_degradation_seconds"] = 99.0

    with pytest.raises(TyreArtifactError):
        decode_tyre_artifact(json.dumps(envelope).encode())


def test_unknown_schema_rejected(artifact):
    envelope = json.loads(encode_tyre_artifact(artifact))

    envelope["artifact"]["schema_version"] = 999

    with pytest.raises(
        TyreArtifactError,
        match="schema version",
    ):
        decode_tyre_artifact(json.dumps(envelope).encode())


def test_unknown_version_rejected(artifact):
    envelope = json.loads(encode_tyre_artifact(artifact))

    envelope["artifact"]["artifact_version"] = "999.0"

    with pytest.raises(TyreArtifactError):
        decode_tyre_artifact(json.dumps(envelope).encode())


def test_unknown_payload_field_rejected(artifact):
    envelope = json.loads(encode_tyre_artifact(artifact))

    envelope["artifact"]["unexpected"] = True

    with pytest.raises(TyreArtifactError):
        decode_tyre_artifact(json.dumps(envelope).encode())


@pytest.mark.parametrize(
    "flag",
    [
        "deployment_authorized",
        "allow_extrapolation",
        "historical_acceptance_established",
    ],
)
def test_unauthorized_flags_rejected(artifact, flag):
    envelope = json.loads(encode_tyre_artifact(artifact))

    envelope["artifact"][flag] = True

    with pytest.raises(
        TyreArtifactError,
        match="Unauthorized",
    ):
        decode_tyre_artifact(json.dumps(envelope).encode())


@pytest.mark.parametrize(
    "encoded",
    [
        b"",
        b"null",
        b"[]",
        b"invalid",
        b"\xff",
        b'{"a":1,"a":2}',
        b'{"value":NaN}',
        b'{"value":Infinity}',
    ],
)
def test_invalid_serialized_content(encoded):
    with pytest.raises(TyreArtifactError):
        decode_tyre_artifact(encoded)


def test_oversized_artifact_rejected():
    with pytest.raises(
        TyreArtifactError,
        match="maximum serialized size",
    ):
        decode_tyre_artifact(b"x" * (MAXIMUM_ARTIFACT_BYTES + 1))


def test_missing_compound_rejected(artifact):
    with pytest.raises(TyreArtifactError):
        replace(
            artifact,
            curves=artifact.curves[:-1],
        )


def test_duplicate_compound_rejected(artifact):
    with pytest.raises(TyreArtifactError):
        replace(
            artifact,
            curves=(
                artifact.curves[0],
                artifact.curves[0],
                artifact.curves[2],
            ),
        )


def test_reversed_compounds_rejected(artifact):
    with pytest.raises(TyreArtifactError):
        replace(
            artifact,
            curves=tuple(reversed(artifact.curves)),
        )


def test_curve_kind_mismatch_rejected(artifact):
    with pytest.raises(TyreArtifactError):
        replace(
            artifact,
            model_kind=(TyreDegradationModelKind.QUADRATIC),
        )


def test_missing_evaluation_provenance(artifact):
    with pytest.raises(TyreArtifactError):
        replace(
            artifact,
            evidence=(TyreArtifactEvidence.SYNTHETIC_EVALUATION),
        )


def test_false_exploratory_provenance(artifact):
    with pytest.raises(TyreArtifactError):
        replace(
            artifact,
            evaluation_fingerprint="a" * 64,
        )


def test_invalid_training_inventory(artifact):
    with pytest.raises(TyreDegradationError):
        replace(
            artifact.curves[0],
            training_races=999999,
        )


def test_no_deployment_authorization(artifact):
    assert artifact.deployment_authorized is False

    payload = artifact.payload()

    assert payload["allow_extrapolation"] is False
    assert payload["deployment_authorized"] is False
    assert payload["historical_acceptance_established"] is False
