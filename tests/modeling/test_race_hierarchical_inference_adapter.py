"""Regression tests for hierarchical race inference integration."""

from dataclasses import replace

import pytest
import test_race_vehicle_simulation as fixtures

from f1_rsai.modeling.race_fitted_vehicle_dynamics import (
    FittedSimulationVehicleLap,
)
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
    HierarchicalRacePredictionRequest,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)

MODEL_FINGERPRINT = "a" * 64


def predictor(request):
    return 0.25 * (request.tyre_age_laps - request.reference_age_laps)


def make_adapter(
    prediction_provider=predictor,
    **changes,
):
    adapter = HierarchicalRaceInferenceAdapter(
        model_fingerprint=MODEL_FINGERPRINT,
        predictor=prediction_provider,
    )

    return replace(
        adapter,
        **changes,
    )


def make_request(**changes):
    request = HierarchicalRacePredictionRequest(
        compound=TyreDegradationCompound.MEDIUM,
        driver_id="D00",
        circuit_id="circuit_a",
        tyre_age_laps=5.0,
        reference_age_laps=1.0,
    )

    return replace(
        request,
        **changes,
    )


def test_hierarchical_request():
    request = make_request()

    assert request.tyre_age_laps == 5.0
    assert request.reference_age_laps == 1.0
    assert len(request.fingerprint()) == 64


def test_hierarchical_prediction():
    result = make_adapter().predict(make_request())

    assert result == 1.0


def test_reference_age_prediction():
    result = make_adapter().predict(
        make_request(
            tyre_age_laps=1.0,
        )
    )

    assert result == 0.0


def test_nonzero_reference_age_prediction_rejected():
    def invalid_predictor(request):
        return 1.0

    with pytest.raises(
        RaceSimulationError,
        match="Reference-age degradation",
    ):
        make_adapter(invalid_predictor).predict(
            make_request(
                tyre_age_laps=1.0,
            )
        )


def test_request_age_order():
    with pytest.raises(RaceSimulationError):
        make_request(
            tyre_age_laps=2.0,
            reference_age_laps=3.0,
        )


def test_zero_age_request_rejected():
    with pytest.raises(TyreDegradationError):
        make_request(
            tyre_age_laps=0.0,
        )


@pytest.mark.parametrize(
    "compound",
    [
        TyreDegradationCompound.INTERMEDIATE,
        TyreDegradationCompound.WET,
        TyreDegradationCompound.UNKNOWN,
    ],
)
def test_unsupported_compound(compound):
    with pytest.raises(RaceSimulationError):
        make_request(
            compound=compound,
        )


@pytest.mark.parametrize(
    "prediction",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        31.0,
        -31.0,
    ],
)
def test_invalid_prediction(prediction):
    def invalid_predictor(request):
        return prediction

    with pytest.raises(TyreDegradationError):
        make_adapter(invalid_predictor).predict(make_request())


def test_prediction_context_preserved():
    calls = []

    def recording_predictor(request):
        calls.append(request)
        return predictor(request)

    adapter = make_adapter(recording_predictor)

    result = adapter.predict_change(
        TyreDegradationCompound.MEDIUM,
        "D00",
        "circuit_a",
        5.0,
        1.0,
    )

    assert result == 1.0
    assert calls == [make_request()]


def test_vehicle_model_integration():
    adapter = make_adapter()

    model = adapter.vehicle_model(
        "circuit_a",
        fixtures.make_vehicle_config(),
    )

    result = model.advance(fixtures.make_vehicle(age=5))

    assert isinstance(
        result,
        FittedSimulationVehicleLap,
    )

    assert result.degradation_seconds == 1.0
    assert result.after.tyre.age_laps == 6


def test_vehicle_fresh_tyre_reference():
    adapter = make_adapter()

    model = adapter.vehicle_model(
        "circuit_a",
        fixtures.make_vehicle_config(),
    )

    result = model.advance(fixtures.make_vehicle(age=0))

    assert result.degradation_seconds == 0.0
    assert result.before.tyre.age_laps == 0
    assert result.after.tyre.age_laps == 1


def test_prediction_failure_not_suppressed():
    def unavailable_predictor(request):
        raise RaceSimulationError("Inference domain unavailable.")

    adapter = make_adapter(unavailable_predictor)

    model = adapter.vehicle_model(
        "circuit_a",
        fixtures.make_vehicle_config(),
    )

    with pytest.raises(
        RaceSimulationError,
        match="Inference domain unavailable",
    ):
        model.advance(fixtures.make_vehicle(age=5))


def test_adapter_provenance_reproducible():
    first = make_adapter()
    second = make_adapter()

    assert first.fingerprint() == second.fingerprint()


def test_model_identity_changes_adapter_fingerprint():
    first = make_adapter()

    second = make_adapter(
        model_fingerprint="b" * 64,
    )

    assert first.fingerprint() != second.fingerprint()


def test_prediction_limit_changes_adapter_fingerprint():
    first = make_adapter()

    second = make_adapter(
        maximum_absolute_degradation_seconds=10.0,
    )

    assert first.fingerprint() != second.fingerprint()


def test_bridge_provenance_uses_adapter_identity():
    adapter = make_adapter()

    bridge = adapter.bridge("circuit_a")

    assert bridge.model_fingerprint == (adapter.fingerprint())


def test_deployment_boundary():
    payload = make_adapter().payload()

    assert payload["deployment_authorized"] is False
    assert payload["historically_calibrated"] is False
