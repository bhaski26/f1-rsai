from dataclasses import replace

import pytest
from tyre_calibration_fixtures import (
    SOFT,
    make_calibrated_engine,
    make_calibration_artifact,
    make_inference_engine,
    make_request,
)

from f1_rsai.modeling.tyre_calibrated_inference import (
    TyreCalibratedInferenceEngine,
)
from f1_rsai.modeling.tyre_calibration_artifact_store import (
    TyreCalibrationArtifactStore,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_uncertainty_propagation import (
    propagate_tyre_pace_uncertainty,
)


@pytest.fixture(scope="module")
def inference():
    return make_inference_engine()


@pytest.fixture(scope="module")
def engine(inference):
    return make_calibrated_engine(inference)


def test_nominal_prediction_preserved(engine, inference):
    request = make_request()

    result = engine.predict(request)

    assert result.inference == inference.predict(request)


def test_interval_radius(engine):
    result = engine.predict(make_request())

    assert result.interval.radius_seconds == pytest.approx(0.25)


def test_interval_lower_bound(engine):
    result = engine.predict(make_request())

    assert result.interval.lower_seconds == pytest.approx(
        result.inference.degradation_seconds - 0.25
    )


def test_interval_upper_bound(engine):
    result = engine.predict(make_request())

    assert result.interval.upper_seconds == pytest.approx(
        result.inference.degradation_seconds + 0.25
    )


def test_calibration_provenance(engine):
    result = engine.predict(make_request())

    assert result.calibration_artifact_fingerprint == (engine.calibration.fingerprint())


def test_wrong_inference_artifact(inference):
    artifact = make_calibration_artifact(inference)

    artifact = replace(
        artifact,
        inference_artifact_fingerprint="a" * 64,
    )

    with pytest.raises(TyreDegradationError):
        TyreCalibratedInferenceEngine(
            inference,
            artifact,
        )


def test_loaded_inference(tmp_path, engine, inference):
    store = TyreCalibrationArtifactStore(tmp_path)

    digest = store.save(engine.calibration)

    restored = TyreCalibratedInferenceEngine.from_store(
        inference,
        store,
        digest,
    )

    assert restored.predict(make_request()) == (engine.predict(make_request()))


def test_batch_order(engine):
    requests = (
        make_request(age=10.0),
        make_request(age=15.0),
        make_request(age=20.0),
    )

    results = engine.predict_many(requests)

    assert tuple(result.inference.request for result in results) == requests


def test_empty_batch(engine):
    assert engine.predict_many(()) == ()


def test_deterministic_inference(engine):
    first = engine.predict(make_request())
    second = engine.predict(make_request())

    assert first == second

    assert first.fingerprint() == second.fingerprint()


def test_unavailable_uncertainty(inference):
    engine = make_calibrated_engine(
        inference,
        races=1,
    )

    result = engine.predict(make_request())

    assert result.uncertainty_available is False
    assert result.interval.lower_seconds is None
    assert result.interval.upper_seconds is None


def test_zero_uncertainty(inference):
    engine = make_calibrated_engine(
        inference,
        radius=0.0,
    )

    result = engine.predict(make_request())

    assert result.uncertainty_available is True
    assert result.interval.radius_seconds == 0.0


def test_pooled_fallback(engine):
    result = engine.predict(make_request(compound=SOFT))

    assert result.interval.radius_seconds == pytest.approx(0.25)


def test_disabled_pooled_fallback(inference):
    engine = make_calibrated_engine(
        inference,
        allow_pooled_fallback=False,
    )

    result = engine.predict(make_request(compound=SOFT))

    assert result.uncertainty_available is False


def propagate(engine):
    baseline = engine.predict(make_request(age=10.0))

    scenario = engine.predict(make_request(age=15.0))

    return propagate_tyre_pace_uncertainty(
        baseline,
        scenario,
        nominal_pace_seconds=90.0,
    )


def test_propagated_radius(engine):
    result = propagate(engine)

    assert result.radius_seconds == pytest.approx(0.5)


def test_propagated_lower_bound(engine):
    result = propagate(engine)

    assert result.lower_pace_seconds == pytest.approx(89.5)


def test_propagated_upper_bound(engine):
    result = propagate(engine)

    assert result.upper_pace_seconds == pytest.approx(90.5)


def test_nominal_pace_preserved(engine):
    assert propagate(engine).nominal_pace_seconds == 90.0


def test_degradation_delta(engine):
    baseline = engine.predict(make_request(age=10.0))

    scenario = engine.predict(make_request(age=15.0))

    result = propagate(engine)

    assert result.degradation_delta_seconds == pytest.approx(
        scenario.inference.degradation_seconds - baseline.inference.degradation_seconds
    )


def test_cross_compound_propagation(engine):
    baseline = engine.predict(make_request())

    scenario = engine.predict(make_request(compound=SOFT))

    result = propagate_tyre_pace_uncertainty(
        baseline,
        scenario,
        nominal_pace_seconds=89.0,
    )

    assert result.radius_seconds == pytest.approx(0.5)


def test_unavailable_propagation(inference):
    engine = make_calibrated_engine(
        inference,
        races=1,
    )

    result = propagate(engine)

    assert result.uncertainty_available is False
    assert result.radius_seconds is None
    assert result.lower_pace_seconds is None
    assert result.upper_pace_seconds is None


def test_zero_radius_propagation(inference):
    engine = make_calibrated_engine(
        inference,
        radius=0.0,
    )

    result = propagate(engine)

    assert result.uncertainty_available is True
    assert result.radius_seconds == 0.0
    assert result.lower_pace_seconds == 90.0
    assert result.upper_pace_seconds == 90.0


def test_one_unavailable_radius(inference):
    engine = make_calibrated_engine(
        inference,
        allow_pooled_fallback=False,
    )

    baseline = engine.predict(make_request())

    scenario = engine.predict(make_request(compound=SOFT))

    result = propagate_tyre_pace_uncertainty(
        baseline,
        scenario,
        nominal_pace_seconds=90.0,
    )

    assert result.baseline_radius_seconds == pytest.approx(0.25)
    assert result.scenario_radius_seconds is None
    assert result.radius_seconds is None


def test_mixed_calibration_rejected(engine, inference):
    second = make_calibrated_engine(
        inference,
        radius=0.5,
    )

    with pytest.raises(TyreDegradationError):
        propagate_tyre_pace_uncertainty(
            engine.predict(make_request()),
            second.predict(make_request()),
            nominal_pace_seconds=90.0,
        )


def test_mixed_driver_rejected(engine):
    with pytest.raises(TyreDegradationError):
        propagate_tyre_pace_uncertainty(
            engine.predict(make_request()),
            engine.predict(make_request(driver_id="D01")),
            nominal_pace_seconds=90.0,
        )


def test_mixed_circuit_rejected(engine):
    with pytest.raises(TyreDegradationError):
        propagate_tyre_pace_uncertainty(
            engine.predict(make_request()),
            engine.predict(make_request(circuit_id="circuit_b")),
            nominal_pace_seconds=90.0,
        )


@pytest.mark.parametrize(
    "pace",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_nominal_pace(engine, pace):
    result = engine.predict(make_request())

    with pytest.raises(TyreDegradationError):
        propagate_tyre_pace_uncertainty(
            result,
            result,
            nominal_pace_seconds=pace,
        )


def test_tampered_radius(engine):
    result = propagate(engine)

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            radius_seconds=0.1,
        )


def test_tampered_lower_bound(engine):
    result = propagate(engine)

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            lower_pace_seconds=88.0,
        )


def test_tampered_upper_bound(engine):
    result = propagate(engine)

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            upper_pace_seconds=92.0,
        )


def test_deterministic_propagation(engine):
    first = propagate(engine)
    second = propagate(engine)

    assert first == second

    assert first.fingerprint() == second.fingerprint()


def test_no_unsupported_coverage_claims(engine):
    payload = propagate(engine).payload()

    for key in (
        "baseline_pace_uncertainty_included",
        "compound_offset_uncertainty_included",
        "context_uncertainty_included",
        "joint_coverage_established",
        "pace_coverage_calibrated",
        "historically_validated",
        "deployment_authorized",
    ):
        assert payload[key] is False
