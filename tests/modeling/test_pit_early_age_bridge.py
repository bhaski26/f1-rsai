"""Verify bounded early-age degradation assumptions."""

from dataclasses import replace

import pytest
from tyre_calibration_fixtures import (
    make_inference_engine,
    make_request,
)

from f1_rsai.modeling.pit_early_age_bridge import (
    PitEarlyAgeBridge,
    PitEarlyAgePolicy,
    PitEarlyAgePrediction,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyDomainError,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceResult,
)


@pytest.fixture(scope="module")
def inference():
    engine = make_inference_engine()

    return type(engine)(replace(engine.artifact, allow_extrapolation=False))


@pytest.fixture(scope="module")
def bridge(inference):
    return PitEarlyAgeBridge(
        inference,
        PitEarlyAgePolicy(
            maximum_bridge_laps=20.0,
            maximum_rate_seconds_per_lap=1.0,
        ),
    )


def observed_bounds(inference):
    request = make_request()
    curve = inference.artifact.curve_for(request.compound)

    return (
        curve.minimum_observed_age_laps,
        curve.maximum_observed_age_laps,
    )


@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf"), float("-inf"), True],
)
def test_invalid_bridge_length(value):
    with pytest.raises(TyreDegradationError):
        PitEarlyAgePolicy(maximum_bridge_laps=value)


@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf"), float("-inf"), True],
)
def test_invalid_bridge_rate(value):
    with pytest.raises(TyreDegradationError):
        PitEarlyAgePolicy(maximum_rate_seconds_per_lap=value)


def test_observed_inference_unchanged(inference, bridge):
    minimum, maximum = observed_bounds(inference)

    request = make_request(
        age=maximum,
        reference=minimum,
    )

    result = bridge.predict(request)

    assert isinstance(result, TyreHierarchyInferenceResult)
    assert result == inference.predict(request)


def test_early_interval(inference, bridge):
    minimum, _ = observed_bounds(inference)

    assert minimum > 0

    request = make_request(
        age=minimum,
        reference=minimum - 1.0,
    )

    result = bridge.predict(request)

    assert isinstance(result, PitEarlyAgePrediction)
    assert result.assumed_laps == pytest.approx(1.0)
    assert result.observed_prediction.degradation_seconds == 0
    assert result.degradation_seconds >= 0


def test_combined_interval(inference, bridge):
    minimum, maximum = observed_bounds(inference)

    result = bridge.predict(
        make_request(
            age=maximum,
            reference=minimum - 1.0,
        )
    )

    assert isinstance(result, PitEarlyAgePrediction)

    assert result.degradation_seconds == pytest.approx(
        result.assumed_degradation_seconds + result.observed_prediction.degradation_seconds
    )


def test_zero_early_interval(inference, bridge):
    minimum, _ = observed_bounds(inference)
    age = minimum - 1.0

    result = bridge.predict(make_request(age=age, reference=age))

    assert isinstance(result, PitEarlyAgePrediction)
    assert result.degradation_seconds == 0


def test_interval_additivity(inference, bridge):
    minimum, maximum = observed_bounds(inference)
    early = minimum - 1.0

    first = bridge.predict(make_request(age=minimum, reference=early))

    second = bridge.predict(make_request(age=maximum, reference=minimum))

    combined = bridge.predict(make_request(age=maximum, reference=early))

    assert combined.degradation_seconds == pytest.approx(
        first.degradation_seconds + second.degradation_seconds
    )


def test_late_domain_rejected(inference, bridge):
    minimum, maximum = observed_bounds(inference)

    with pytest.raises(TyreHierarchyDomainError):
        bridge.predict(
            make_request(
                age=maximum + 1.0,
                reference=minimum,
            )
        )


def test_late_domain_rejected_with_early_reference(inference, bridge):
    minimum, maximum = observed_bounds(inference)

    with pytest.raises(TyreHierarchyDomainError):
        bridge.predict(
            make_request(
                age=maximum + 1.0,
                reference=minimum - 1.0,
            )
        )


def test_bridge_length_enforced(inference):
    minimum, _ = observed_bounds(inference)

    bridge = PitEarlyAgeBridge(
        inference,
        PitEarlyAgePolicy(maximum_bridge_laps=0.5),
    )

    with pytest.raises(TyreHierarchyDomainError):
        bridge.predict(
            make_request(
                age=minimum,
                reference=minimum - 1.0,
            )
        )


def test_bridge_rate_enforced(inference):
    minimum, _ = observed_bounds(inference)

    bridge = PitEarlyAgeBridge(
        inference,
        PitEarlyAgePolicy(
            maximum_bridge_laps=20.0,
            maximum_rate_seconds_per_lap=0.0,
        ),
    )

    with pytest.raises(TyreHierarchyDomainError):
        bridge.predict(
            make_request(
                age=minimum,
                reference=minimum - 1.0,
            )
        )


def test_artifact_not_modified(inference, bridge):
    minimum, _ = observed_bounds(inference)
    before = inference.artifact.fingerprint()

    bridge.predict(
        make_request(
            age=minimum,
            reference=minimum - 1.0,
        )
    )

    assert inference.artifact.fingerprint() == before
    assert not inference.artifact.allow_extrapolation


def test_deterministic_prediction(inference, bridge):
    minimum, _ = observed_bounds(inference)

    request = make_request(
        age=minimum,
        reference=minimum - 1.0,
    )

    first = bridge.predict(request)
    second = bridge.predict(request)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_policy_fingerprint():
    first = PitEarlyAgePolicy()
    second = PitEarlyAgePolicy(maximum_bridge_laps=10.0)

    assert first.fingerprint() != second.fingerprint()


def test_evidence_boundary(inference, bridge):
    minimum, _ = observed_bounds(inference)

    result = bridge.predict(
        make_request(
            age=minimum,
            reference=minimum - 1.0,
        )
    )

    assert isinstance(result, PitEarlyAgePrediction)
    assert not result.deployment_authorized
    assert result.payload()["historically_validated"] is False
    assert result.policy.payload()["historically_validated"] is False
