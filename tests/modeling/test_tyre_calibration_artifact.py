import json
from dataclasses import replace

import pytest
from tyre_calibration_fixtures import (
    HARD,
    SOFT,
    make_calibration_artifact,
    make_calibration_dataset,
    make_inference_engine,
)

from f1_rsai.modeling.tyre_calibration_artifact import (
    TyreCalibrationArtifactBuilder,
)
from f1_rsai.modeling.tyre_calibration_artifact_store import (
    TyreCalibrationArtifactStore,
    TyreCalibrationArtifactStoreError,
    decode_calibration_artifact,
    encode_calibration_artifact,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


@pytest.fixture(scope="module")
def inference():
    return make_inference_engine()


@pytest.fixture(scope="module")
def artifact(inference):
    return make_calibration_artifact(inference)


def encode_payload(payload):
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def test_model_provenance(artifact, inference):
    assert artifact.model_fingerprint == (inference.artifact.model_fingerprint)


def test_inference_artifact_provenance(artifact, inference):
    assert artifact.inference_artifact_fingerprint == (inference.artifact.fingerprint())


def test_dataset_provenance(artifact):
    assert artifact.calibration.calibration_dataset_fingerprint == artifact.dataset.fingerprint()


def test_race_inventory(artifact):
    assert artifact.dataset.race_count == 20


def test_observation_inventory(artifact):
    assert artifact.dataset.observation_count == 200


def test_calibration_radius(artifact):
    assert artifact.calibration.estimate_for(HARD).radius_seconds == pytest.approx(0.25)


def test_pooled_radius(artifact):
    assert artifact.calibration.estimate_for(SOFT).radius_seconds == pytest.approx(0.25)


def test_deterministic_artifact(artifact, inference):
    second = make_calibration_artifact(inference)

    assert second == artifact

    assert second.fingerprint() == artifact.fingerprint()


def test_model_mismatch(inference):
    dataset = make_calibration_dataset(inference)

    with pytest.raises(TyreDegradationError):
        TyreCalibrationArtifactBuilder().build(
            dataset,
            inference_artifact_fingerprint=(inference.artifact.fingerprint()),
            model_fingerprint="a" * 64,
        )


def test_invalid_inference_digest(artifact):
    with pytest.raises(TyreDegradationError):
        replace(
            artifact,
            inference_artifact_fingerprint="invalid",
        )


def test_configuration_mismatch(artifact):
    with pytest.raises(TyreDegradationError):
        replace(
            artifact,
            configuration=replace(
                artifact.configuration,
                miscoverage=0.2,
            ),
        )


def test_dataset_mismatch(artifact, inference):
    different = make_calibration_dataset(
        inference,
        radius=0.5,
    )

    with pytest.raises(TyreDegradationError):
        replace(
            artifact,
            dataset=different,
        )


def test_serialization_roundtrip(artifact):
    assert decode_calibration_artifact(encode_calibration_artifact(artifact)) == artifact


def test_storage_roundtrip(tmp_path, artifact):
    store = TyreCalibrationArtifactStore(tmp_path)

    digest = store.save(artifact)

    assert store.load(digest) == artifact


def test_storage_fingerprint(tmp_path, artifact):
    store = TyreCalibrationArtifactStore(tmp_path)

    assert store.save(artifact) == artifact.fingerprint()


def test_idempotent_storage(tmp_path, artifact):
    store = TyreCalibrationArtifactStore(tmp_path)

    assert store.save(artifact) == store.save(artifact)

    assert len(list(tmp_path.glob("*.json"))) == 1


def test_missing_artifact(tmp_path):
    store = TyreCalibrationArtifactStore(tmp_path)

    with pytest.raises(TyreCalibrationArtifactStoreError):
        store.load("a" * 64)


def test_invalid_digest(tmp_path):
    store = TyreCalibrationArtifactStore(tmp_path)

    with pytest.raises(TyreDegradationError):
        store.path_for("../invalid")


def test_corrupted_artifact(tmp_path, artifact):
    store = TyreCalibrationArtifactStore(tmp_path)

    digest = store.save(artifact)

    store.path_for(digest).write_bytes(b"corrupted")

    with pytest.raises(
        TyreCalibrationArtifactStoreError,
        match="digest mismatch",
    ):
        store.load(digest)


def test_corrupted_existing_artifact(tmp_path, artifact):
    store = TyreCalibrationArtifactStore(tmp_path)

    digest = store.save(artifact)

    path = store.path_for(digest)

    path.write_bytes(b"corrupted")

    with pytest.raises(TyreCalibrationArtifactStoreError):
        store.save(artifact)

    assert path.read_bytes() == b"corrupted"


@pytest.mark.parametrize(
    "encoded",
    [
        b"null",
        b"[]",
        b"invalid",
        b"\xff",
        b'{"schema_version":NaN}',
        b'{"schema_version":Infinity}',
        b'{"schema_version":1,"schema_version":1}',
    ],
)
def test_invalid_json(encoded):
    with pytest.raises(TyreCalibrationArtifactStoreError):
        decode_calibration_artifact(encoded)


def test_unknown_schema(artifact):
    payload = artifact.payload()

    payload["schema_version"] = 999

    with pytest.raises(TyreCalibrationArtifactStoreError):
        decode_calibration_artifact(encode_payload(payload))


def test_unexpected_field(artifact):
    payload = artifact.payload()

    payload["unexpected"] = True

    with pytest.raises(TyreCalibrationArtifactStoreError):
        decode_calibration_artifact(encode_payload(payload))


@pytest.mark.parametrize(
    "claim",
    [
        "historically_validated",
        "exchangeability_verified",
        "deployment_authorized",
    ],
)
def test_unsupported_claims(artifact, claim):
    payload = artifact.payload()

    payload[claim] = True

    with pytest.raises(TyreCalibrationArtifactStoreError):
        decode_calibration_artifact(encode_payload(payload))


def test_tampered_calibration_result(artifact):
    payload = artifact.payload()

    payload["calibration"] = {}

    with pytest.raises(TyreCalibrationArtifactStoreError):
        decode_calibration_artifact(encode_payload(payload))


def test_unavailable_calibration_roundtrip(inference):
    artifact = make_calibration_artifact(
        inference,
        races=1,
    )

    restored = decode_calibration_artifact(encode_calibration_artifact(artifact))

    assert restored == artifact

    assert restored.calibration.estimate_for(HARD).radius_seconds is None


def test_empty_calibration_roundtrip(inference):
    artifact = make_calibration_artifact(
        inference,
        races=0,
    )

    restored = decode_calibration_artifact(encode_calibration_artifact(artifact))

    assert restored.dataset.observation_count == 0


def test_zero_radius_roundtrip(inference):
    artifact = make_calibration_artifact(
        inference,
        radius=0.0,
    )

    restored = decode_calibration_artifact(encode_calibration_artifact(artifact))

    assert restored.calibration.estimate_for(HARD).radius_seconds == 0.0


def test_no_deployment_claim(artifact):
    assert artifact.deployment_authorized is False

    assert artifact.payload()["historically_validated"] is False
