"""Verify actual fitted hierarchical inference in race vehicle dynamics."""

import pytest
import test_pit_neutralized_field as fitted_fixtures
import test_race_vehicle_simulation as vehicle_fixtures

from f1_rsai.modeling.pit_early_age_bridge import PitEarlyAgePolicy
from f1_rsai.modeling.race_fitted_vehicle_dynamics import (
    FittedSimulationVehicleLap,
)
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRacePredictionRequest,
)
from f1_rsai.modeling.race_phase5_inference_binding import (
    Phase5RaceInferenceBinding,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)


def make_binding(*, early_age=False):
    inference = fitted_fixtures.make_inference_engine()

    return Phase5RaceInferenceBinding(
        inference=inference,
        model_fingerprint=inference.artifact.fingerprint(),
        early_age_policy=(PitEarlyAgePolicy() if early_age else None),
    )


def make_request(
    *,
    age=10.0,
    reference=5.0,
    compound=TyreDegradationCompound.HARD,
):
    return HierarchicalRacePredictionRequest(
        compound=compound,
        driver_id="D00",
        circuit_id="circuit_a",
        tyre_age_laps=age,
        reference_age_laps=reference,
    )


def test_actual_fitted_prediction_matches_inference():
    binding = make_binding()
    request = make_request()

    direct = binding.predict(request)
    adapted = binding.adapter().predict(request)

    assert adapted == pytest.approx(direct)


def test_actual_fitted_reference_age():
    binding = make_binding()

    result = binding.adapter().predict(
        make_request(
            age=5.0,
            reference=5.0,
        )
    )

    assert result == pytest.approx(0.0)


def test_actual_fitted_prediction_reproducibility():
    binding = make_binding()
    request = make_request()

    first = binding.adapter().predict(request)
    second = binding.adapter().predict(request)

    assert first == second


def test_actual_fitted_binding_provenance():
    binding = make_binding()

    assert len(binding.fingerprint()) == 64
    assert len(binding.adapter().fingerprint()) == 64

    assert binding.model_fingerprint == (binding.inference.artifact.fingerprint())


def test_actual_fitted_vehicle_progression():
    binding = make_binding(early_age=True)

    model = binding.adapter().vehicle_model(
        "circuit_a",
        vehicle_fixtures.make_vehicle_config(),
    )

    vehicle = vehicle_fixtures.make_vehicle(
        age=5,
        compound=TyreDegradationCompound.HARD,
    )

    lap = model.advance(vehicle)

    assert isinstance(lap, FittedSimulationVehicleLap)
    assert lap.after.tyre.age_laps == 6
    assert lap.driving_time_seconds > 0.0

    expected = binding.adapter().predict(
        make_request(
            age=5.0,
            reference=1.0,
        )
    )

    assert lap.degradation_seconds == pytest.approx(expected)


def test_actual_fitted_vehicle_multiple_laps():
    binding = make_binding(early_age=True)

    model = binding.adapter().vehicle_model(
        "circuit_a",
        vehicle_fixtures.make_vehicle_config(),
    )

    vehicle = vehicle_fixtures.make_vehicle(
        age=5,
        compound=TyreDegradationCompound.HARD,
    )

    for expected_age in range(6, 11):
        lap = model.advance(vehicle)

        assert isinstance(
            lap,
            FittedSimulationVehicleLap,
        )

        assert lap.after.tyre.age_laps == expected_age
        assert lap.driving_time_seconds > 0.0

        vehicle = lap.after


def test_actual_fitted_vehicle_reproducibility():
    binding = make_binding(early_age=True)

    model = binding.adapter().vehicle_model(
        "circuit_a",
        vehicle_fixtures.make_vehicle_config(),
    )

    vehicle = vehicle_fixtures.make_vehicle(
        age=5,
        compound=TyreDegradationCompound.HARD,
    )

    first = model.advance(vehicle)
    second = model.advance(vehicle)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_actual_fitted_deployment_boundary():
    binding = make_binding()

    payload = binding.adapter().payload()

    assert payload["historically_calibrated"] is False
    assert payload["deployment_authorized"] is False
