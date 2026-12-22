import json
from dataclasses import replace

import pytest
from test_tyre_hierarchical_model import (
    make_config,
    make_hierarchy_dataset,
    make_inventory,
)

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_hierarchical_contract import (
    TyreHierarchyLevel,
    TyreHierarchyStatus,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalModel,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyArtifactBuilder,
)
from f1_rsai.modeling.tyre_hierarchy_artifact_store import (
    TyreHierarchyArtifactStore,
    TyreHierarchyArtifactStoreError,
    decode_hierarchy_artifact,
    encode_hierarchy_artifact,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
)

HARD = TyreDegradationCompound.HARD


@pytest.fixture(scope="module")
def dataset():
    return make_hierarchy_dataset()


@pytest.fixture(scope="module")
def fitted(dataset):
    return TyreHierarchicalModel(make_config()).fit(
        dataset,
        make_inventory(dataset),
    )


@pytest.fixture(scope="module")
def artifact(fitted):
    return TyreHierarchyArtifactBuilder().build(fitted)


def request(
    *,
    compound=HARD,
    driver_id="D00",
    circuit_id="circuit_a",
    age=15.0,
    reference=5.0,
):
    return TyreHierarchyInferenceRequest(
        compound=compound,
        driver_id=driver_id,
        circuit_id=circuit_id,
        tyre_age_laps=age,
        reference_age_laps=reference,
    )


def test_model_provenance(artifact, fitted):
    assert artifact.model_fingerprint == (fitted.fingerprint())


def test_dataset_provenance(artifact, dataset):
    assert artifact.adjusted_dataset_fingerprint == (dataset.fingerprint)


def test_effect_inventory(artifact, fitted):
    assert artifact.effects == fitted.effects


def test_curve_inventory(artifact):
    assert len(artifact.curves) == 3


def test_deterministic_builder(artifact, fitted):
    second = TyreHierarchyArtifactBuilder().build(fitted)

    assert artifact == second

    assert artifact.fingerprint() == (second.fingerprint())


@pytest.mark.parametrize(
    "driver_id",
    ["D00", "D01", "unknown_driver"],
)
@pytest.mark.parametrize(
    "circuit_id",
    ["circuit_a", "circuit_b", "unknown_circuit"],
)
def test_fitted_inference_equivalence(
    artifact,
    fitted,
    driver_id,
    circuit_id,
):
    kwargs = {
        "driver_id": driver_id,
        "circuit_id": circuit_id,
        "tyre_age_laps": 15.0,
        "reference_age_laps": 5.0,
    }

    expected = fitted.predict(
        HARD,
        **kwargs,
    )

    actual = artifact.predict(
        HARD,
        **kwargs,
    )

    assert actual.degradation_seconds == pytest.approx(expected.degradation_seconds)

    assert actual.marginal_rate_seconds_per_lap == pytest.approx(
        expected.marginal_rate_seconds_per_lap
    )

    assert actual.driver_effect == expected.driver_effect
    assert actual.circuit_effect == expected.circuit_effect


def test_unknown_driver(artifact):
    effect = artifact.effect_for(
        TyreHierarchyLevel.DRIVER,
        HARD,
        "unknown",
    )

    assert effect.status == (TyreHierarchyStatus.UNKNOWN_GROUP)

    assert effect.adjustment_seconds_per_lap == 0.0


def test_unknown_circuit(artifact):
    effect = artifact.effect_for(
        TyreHierarchyLevel.CIRCUIT,
        HARD,
        "unknown",
    )

    assert effect.status == (TyreHierarchyStatus.UNKNOWN_GROUP)

    assert effect.adjustment_seconds_per_lap == 0.0


def test_unknown_groups_preserve_baseline(artifact):
    prediction = artifact.predict(
        HARD,
        driver_id="unknown",
        circuit_id="unknown",
        tyre_age_laps=15.0,
        reference_age_laps=5.0,
    )

    assert prediction.degradation_seconds == (prediction.baseline_degradation_seconds)


def test_zero_elapsed_age(artifact):
    prediction = artifact.predict(
        HARD,
        driver_id="D00",
        circuit_id="circuit_a",
        tyre_age_laps=5.0,
        reference_age_laps=5.0,
    )

    assert prediction.degradation_seconds == 0.0


def test_encoding_roundtrip(artifact):
    encoded = encode_hierarchy_artifact(artifact)

    assert decode_hierarchy_artifact(encoded) == artifact


def test_storage_roundtrip(tmp_path, artifact):
    store = TyreHierarchyArtifactStore(tmp_path)

    digest = store.save(artifact)

    assert store.load(digest) == artifact


def test_idempotent_save(tmp_path, artifact):
    store = TyreHierarchyArtifactStore(tmp_path)

    first = store.save(artifact)
    second = store.save(artifact)

    assert first == second

    assert len(list(tmp_path.glob("*.json"))) == 1


def test_missing_artifact(tmp_path):
    store = TyreHierarchyArtifactStore(tmp_path)

    with pytest.raises(TyreHierarchyArtifactStoreError):
        store.load("a" * 64)


def test_corrupted_artifact(tmp_path, artifact):
    store = TyreHierarchyArtifactStore(tmp_path)

    digest = store.save(artifact)

    store.path_for(digest).write_bytes(b"corrupted")

    with pytest.raises(
        TyreHierarchyArtifactStoreError,
        match="digest mismatch",
    ):
        store.load(digest)


def test_corrupted_existing_artifact_not_overwritten(
    tmp_path,
    artifact,
):
    store = TyreHierarchyArtifactStore(tmp_path)

    digest = store.save(artifact)

    path = store.path_for(digest)

    path.write_bytes(b"corrupted")

    with pytest.raises(TyreHierarchyArtifactStoreError):
        store.save(artifact)

    assert path.read_bytes() == b"corrupted"


def test_invalid_digest(tmp_path):
    store = TyreHierarchyArtifactStore(tmp_path)

    with pytest.raises(TyreDegradationError):
        store.path_for("../invalid")


def test_duplicate_json_keys():
    with pytest.raises(TyreHierarchyArtifactStoreError):
        decode_hierarchy_artifact(b'{"schema_version":1,"schema_version":1}')


@pytest.mark.parametrize(
    "encoded",
    [
        b"null",
        b"[]",
        b"invalid",
        b'{"schema_version":NaN}',
        b'{"schema_version":Infinity}',
        b"\xff",
    ],
)
def test_invalid_json(encoded):
    with pytest.raises(TyreHierarchyArtifactStoreError):
        decode_hierarchy_artifact(encoded)


def encode_payload(payload):
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def test_unknown_schema(artifact):
    payload = artifact.payload()

    payload["schema_version"] = 999

    with pytest.raises(TyreHierarchyArtifactStoreError):
        decode_hierarchy_artifact(encode_payload(payload))


def test_unexpected_field(artifact):
    payload = artifact.payload()

    payload["unexpected"] = True

    with pytest.raises(TyreHierarchyArtifactStoreError):
        decode_hierarchy_artifact(encode_payload(payload))


@pytest.mark.parametrize(
    "claim",
    [
        "historically_validated",
        "deployment_authorized",
        "causal_driver_effects_established",
    ],
)
def test_unsupported_claims(artifact, claim):
    payload = artifact.payload()

    payload[claim] = True

    with pytest.raises(TyreHierarchyArtifactStoreError):
        decode_hierarchy_artifact(encode_payload(payload))


def test_missing_curves(artifact):
    with pytest.raises(TyreDegradationError):
        replace(
            artifact,
            curves=artifact.curves[:-1],
        )


def test_duplicate_effects(artifact):
    with pytest.raises(TyreDegradationError):
        replace(
            artifact,
            effects=artifact.effects + artifact.effects,
        )


def test_invalid_configuration_digest(artifact):
    with pytest.raises(TyreDegradationError):
        replace(
            artifact,
            configuration_fingerprint="invalid",
        )


def test_excessive_effect(artifact):
    effect = replace(
        artifact.effects[0],
        status=TyreHierarchyStatus.ESTIMATED,
        adjustment_seconds_per_lap=10.0,
    )

    with pytest.raises(TyreDegradationError):
        replace(
            artifact,
            effects=(effect,) + artifact.effects[1:],
        )


def test_negative_monotonicity_bound(artifact):
    effect = replace(
        artifact.effects[0],
        status=TyreHierarchyStatus.ESTIMATED,
        adjustment_seconds_per_lap=-0.5,
    )

    with pytest.raises(TyreDegradationError):
        replace(
            artifact,
            effects=(effect,) + artifact.effects[1:],
        )


def test_inference_engine(artifact):
    engine = TyreHierarchyInferenceEngine(artifact)

    result = engine.predict(request())

    assert result.artifact_fingerprint == (artifact.fingerprint())

    assert result.prediction.model_fingerprint == (artifact.model_fingerprint)


def test_loaded_inference_equivalence(
    tmp_path,
    artifact,
):
    store = TyreHierarchyArtifactStore(tmp_path)

    digest = store.save(artifact)

    direct = TyreHierarchyInferenceEngine(artifact)

    restored = TyreHierarchyInferenceEngine.from_store(
        store,
        digest,
    )

    assert direct.predict(request()) == (restored.predict(request()))


def test_batch_order(artifact):
    engine = TyreHierarchyInferenceEngine(artifact)

    requests = (
        request(age=10.0),
        request(age=15.0),
        request(age=20.0),
    )

    results = engine.predict_many(requests)

    assert tuple(result.request for result in results) == requests


def test_empty_batch(artifact):
    engine = TyreHierarchyInferenceEngine(artifact)

    assert engine.predict_many(()) == ()


def test_deterministic_inference(artifact):
    engine = TyreHierarchyInferenceEngine(artifact)

    first = engine.predict(request())
    second = engine.predict(request())

    assert first == second

    assert first.fingerprint() == (second.fingerprint())


def test_outside_age_domain(artifact):
    engine = TyreHierarchyInferenceEngine(artifact)

    with pytest.raises(TyreDegradationError):
        engine.predict(request(age=100.0))


def test_invalid_age_order():
    with pytest.raises(TyreDegradationError):
        request(
            age=3.0,
            reference=5.0,
        )


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), True],
)
def test_invalid_age(value):
    with pytest.raises(TyreDegradationError):
        request(age=value)


def test_invalid_driver():
    with pytest.raises(TyreDegradationError):
        request(driver_id="")


def test_invalid_circuit():
    with pytest.raises(TyreDegradationError):
        request(circuit_id=" ")


def test_wet_compound():
    with pytest.raises(TyreDegradationError):
        request(compound=TyreDegradationCompound.WET)


def test_tampered_request(artifact):
    engine = TyreHierarchyInferenceEngine(artifact)

    result = engine.predict(request())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            request=request(age=16.0),
        )


@pytest.mark.parametrize(
    "kind",
    list(TyreDegradationModelKind),
)
def test_all_model_families(dataset, kind):
    fitted = TyreHierarchicalModel(make_config(model_kind=kind)).fit(
        dataset,
        make_inventory(dataset),
    )

    artifact = TyreHierarchyArtifactBuilder().build(fitted)

    restored = decode_hierarchy_artifact(encode_hierarchy_artifact(artifact))

    kwargs = {
        "driver_id": "D00",
        "circuit_id": "circuit_a",
        "tyre_age_laps": 15.0,
        "reference_age_laps": 5.0,
    }

    expected = fitted.predict(
        HARD,
        **kwargs,
    )

    actual = restored.predict(
        HARD,
        **kwargs,
    )

    assert actual.degradation_seconds == pytest.approx(expected.degradation_seconds)

    assert actual.marginal_rate_seconds_per_lap == pytest.approx(
        expected.marginal_rate_seconds_per_lap
    )


def test_no_deployment_claim(artifact):
    engine = TyreHierarchyInferenceEngine(artifact)

    result = engine.predict(request())

    assert artifact.deployment_authorized is False
    assert result.deployment_authorized is False

    assert result.payload()["historically_validated"] is False
