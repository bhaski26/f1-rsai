"""Regression tests for fitted race vehicle degradation."""

from dataclasses import replace

import pytest
import test_race_vehicle_simulation as fixtures

from f1_rsai.modeling.race_fitted_degradation_bridge import (
    FittedDegradationBridge,
)
from f1_rsai.modeling.race_fitted_vehicle_dynamics import (
    FittedSimulationVehicleLap,
    FittedSimulationVehicleModel,
    FittedVehicleDegradationEstimate,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationVehicleModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)

MODEL_FINGERPRINT = "a" * 64


def fitted_predictor(
    compound,
    driver_id,
    circuit_id,
    evaluated_age,
    reference_age,
):
    return 0.2 * (evaluated_age - reference_age)


def make_bridge(
    predictor=fitted_predictor,
    **changes,
):
    bridge = FittedDegradationBridge(
        circuit_id="circuit_a",
        model_fingerprint=MODEL_FINGERPRINT,
        predictor=predictor,
    )

    return replace(
        bridge,
        **changes,
    )


def make_model(
    predictor=fitted_predictor,
):
    return FittedSimulationVehicleModel(
        fixtures.make_vehicle_config(),
        make_bridge(predictor),
    )


def test_fitted_degradation_estimate():
    estimate = FittedVehicleDegradationEstimate(
        degradation_seconds=0.8,
        reference_age_laps=1,
        evaluated_age_laps=5,
        source_fingerprint=MODEL_FINGERPRINT,
    )

    assert estimate.degradation_seconds == 0.8
    assert len(estimate.fingerprint()) == 64


def test_fitted_degradation_prediction():
    vehicle = fixtures.make_vehicle(age=5)

    estimate = make_bridge()(vehicle)

    assert estimate.degradation_seconds == pytest.approx(0.8)
    assert estimate.reference_age_laps == 1
    assert estimate.evaluated_age_laps == 5


def test_fitted_fresh_tyre_boundary():
    vehicle = fixtures.make_vehicle(age=0)

    estimate = make_bridge()(vehicle)

    assert vehicle.tyre.age_laps == 0
    assert estimate.evaluated_age_laps == 1
    assert estimate.reference_age_laps == 1
    assert estimate.degradation_seconds == 0.0


def test_fitted_first_lap_reference():
    vehicle = fixtures.make_vehicle(age=1)

    estimate = make_bridge()(vehicle)

    assert estimate.degradation_seconds == 0.0


def test_fitted_vehicle_lap_type():
    result = make_model().advance(fixtures.make_vehicle(age=5))

    assert isinstance(
        result,
        FittedSimulationVehicleLap,
    )


def test_fitted_vehicle_replaces_assumed_degradation():
    vehicle = fixtures.make_vehicle(age=5)

    baseline = SimulationVehicleModel(fixtures.make_vehicle_config()).advance(vehicle)

    fitted = make_model().advance(vehicle)

    assert fitted.degradation_seconds == pytest.approx(0.8)

    assert fitted.degradation_seconds != pytest.approx(baseline.degradation_seconds)


def test_fitted_vehicle_time_accounting():
    vehicle = fixtures.make_vehicle(age=5)

    baseline = SimulationVehicleModel(fixtures.make_vehicle_config()).advance(vehicle)

    fitted = make_model().advance(vehicle)

    expected = (
        baseline.driving_time_seconds - baseline.degradation_seconds + fitted.degradation_seconds
    )

    assert fitted.driving_time_seconds == pytest.approx(expected)


def test_fitted_vehicle_fuel_accounting():
    vehicle = fixtures.make_vehicle(age=5)

    baseline = SimulationVehicleModel(fixtures.make_vehicle_config()).advance(vehicle)

    fitted = make_model().advance(vehicle)

    assert fitted.after.fuel_kg == baseline.after.fuel_kg

    assert fitted.fuel_consumed_kg == (baseline.fuel_consumed_kg)

    assert fitted.fuel_effect_seconds == (baseline.fuel_effect_seconds)


def test_fitted_vehicle_age_progression():
    vehicle = fixtures.make_vehicle(age=5)

    fitted = make_model().advance(vehicle)

    assert fitted.before.tyre.age_laps == 5
    assert fitted.after.tyre.age_laps == 6


def test_fitted_vehicle_fresh_age_progression():
    vehicle = fixtures.make_vehicle(age=0)

    fitted = make_model().advance(vehicle)

    assert fitted.before.tyre.age_laps == 0
    assert fitted.after.tyre.age_laps == 1


def test_fitted_vehicle_compound_offset_preserved():
    vehicle = fixtures.make_vehicle(age=5)

    baseline = SimulationVehicleModel(fixtures.make_vehicle_config()).advance(vehicle)

    fitted = make_model().advance(vehicle)

    assert fitted.compound_offset_seconds == (baseline.compound_offset_seconds)


def test_fitted_prediction_receives_vehicle_context():
    calls = []

    def predictor(
        compound,
        driver_id,
        circuit_id,
        evaluated_age,
        reference_age,
    ):
        calls.append(
            (
                compound,
                driver_id,
                circuit_id,
                evaluated_age,
                reference_age,
            )
        )

        return 0.5

    vehicle = fixtures.make_vehicle(age=4)

    estimate = make_bridge(predictor)(vehicle)

    assert estimate.degradation_seconds == 0.5

    assert calls == [
        (
            vehicle.tyre.compound,
            vehicle.driver_id,
            "circuit_a",
            4.0,
            1.0,
        )
    ]


def test_fitted_prediction_failure_propagates():
    def predictor(*args):
        raise RaceSimulationError("Fitted model domain unavailable.")

    with pytest.raises(
        RaceSimulationError,
        match="Fitted model domain unavailable",
    ):
        make_model(predictor).advance(fixtures.make_vehicle(age=5))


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
def test_invalid_fitted_prediction_rejected(
    prediction,
):
    def predictor(*args):
        return prediction

    with pytest.raises(TyreDegradationError):
        make_model(predictor).advance(fixtures.make_vehicle(age=5))


def test_signed_fitted_degradation_preserved():
    def predictor(*args):
        return -0.3

    result = make_model(predictor).advance(fixtures.make_vehicle(age=5))

    assert result.degradation_seconds == -0.3


def test_fitted_estimate_age_mismatch_rejected():
    result = make_model().advance(fixtures.make_vehicle(age=5))

    invalid = replace(
        result.fitted_estimate,
        evaluated_age_laps=6,
    )

    with pytest.raises(
        RaceSimulationError,
        match="tyre age mismatch",
    ):
        replace(
            result,
            fitted_estimate=invalid,
        )


def test_fitted_estimate_invalid_reference():
    with pytest.raises(RaceSimulationError):
        FittedVehicleDegradationEstimate(
            degradation_seconds=0.0,
            reference_age_laps=0,
            evaluated_age_laps=5,
            source_fingerprint=MODEL_FINGERPRINT,
        )


def test_fitted_estimate_invalid_age_order():
    with pytest.raises(RaceSimulationError):
        FittedVehicleDegradationEstimate(
            degradation_seconds=0.0,
            reference_age_laps=5,
            evaluated_age_laps=1,
            source_fingerprint=MODEL_FINGERPRINT,
        )


def test_fitted_provenance_in_payload():
    result = make_model().advance(fixtures.make_vehicle(age=5))

    payload = result.payload()

    assert payload["degradation_source"] == ("fitted_hierarchical_model")

    assert payload["fitted_estimate"] == (result.fitted_estimate.payload())


def test_fitted_provenance_reproducible():
    vehicle = fixtures.make_vehicle(age=5)

    first = make_bridge()(vehicle)
    second = make_bridge()(vehicle)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_model_identity_changes_provenance():
    vehicle = fixtures.make_vehicle(age=5)

    first = make_bridge()(vehicle)

    second = make_bridge(
        model_fingerprint="b" * 64,
    )(vehicle)

    assert first.degradation_seconds == (second.degradation_seconds)

    assert first.fingerprint() != second.fingerprint()


def test_fitted_vehicle_reproducible():
    vehicle = fixtures.make_vehicle(age=5)

    first = make_model().advance(vehicle)
    second = make_model().advance(vehicle)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_fitted_model_does_not_mutate_vehicle():
    vehicle = fixtures.make_vehicle(age=5)

    original = vehicle.fingerprint()

    make_model().advance(vehicle)

    assert vehicle.fingerprint() == original
