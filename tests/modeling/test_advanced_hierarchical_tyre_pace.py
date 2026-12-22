"""Regression tests for hierarchical advanced pace composition."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_advanced_tyre_pace_integration import make_row
from tyre_calibration_fixtures import (
    make_calibrated_engine,
    make_inference_engine,
)

from f1_rsai.modeling.advanced_hierarchical_tyre_pace import (
    AdvancedHierarchicalTyrePaceIntegrator,
)
from f1_rsai.modeling.advanced_pace_artifact_inference import (
    AdvancedPaceArtifactPredictor,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceRequest,
)
from f1_rsai.modeling.tyre_pace_contract import TyrePaceError

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM


@pytest.fixture(scope="module")
def inference():
    return make_inference_engine()


@pytest.fixture(scope="module")
def calibrated(inference):
    return make_calibrated_engine(inference)


@pytest.fixture
def predictor():
    model = Mock()

    model.fitted = True

    model.predict.return_value = np.asarray(
        [90.0],
        dtype=np.float64,
    )

    return AdvancedPaceArtifactPredictor(
        model=model,
        nominal_coverage=0.9,
        interval_radius_seconds=0.5,
        minimum_lap_time_seconds=30.0,
        experiment_fingerprint="a" * 64,
        manifest_fingerprint="b" * 64,
    )


def row(**overrides):
    result = make_row(**overrides)
    result.driver_id = "D00"

    return result


def request(
    *,
    age=11.0,
    reference=5.0,
    compound=HARD,
    driver_id="D00",
    circuit_id="circuit_a",
):
    return TyreHierarchyInferenceRequest(
        compound=compound,
        driver_id=driver_id,
        circuit_id=circuit_id,
        tyre_age_laps=age,
        reference_age_laps=reference,
    )


def predict(integrator, scenario=None, **kwargs):
    return integrator.predict(
        row(),
        scenario if scenario is not None else request(),
        circuit_id="circuit_a",
        **kwargs,
    )


def test_identity_scenario(predictor, inference):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        predictor,
        inference,
    )

    result = predict(integrator)

    assert result.baseline_lap_time_seconds == 90.0
    assert result.predicted_lap_time_seconds == 90.0
    assert result.degradation_change_seconds == 0.0
    assert result.compound_change_seconds == 0.0
    assert result.total_change_seconds == 0.0

    predictor.model.predict.assert_called_once()


def test_baseline_next_lap_age(predictor, inference):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        )
    )

    assert result.baseline_prediction.request.tyre_age_laps == 11.0

    assert result.feature_lap_number == 20
    assert result.target_lap_number == 21


def test_driver_and_circuit_preserved(predictor, inference):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        )
    )

    assert result.baseline_prediction.request.driver_id == "D00"

    assert result.baseline_prediction.request.circuit_id == "circuit_a"


def test_older_tyre_cost(predictor, inference):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        ),
        request(age=15.0),
    )

    assert result.predicted_lap_time_seconds > 90.0
    assert result.degradation_change_seconds > 0.0


def test_younger_tyre_benefit(predictor, inference):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        ),
        request(age=7.0),
    )

    assert result.predicted_lap_time_seconds < 90.0


def test_exact_degradation_difference(predictor, inference):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        ),
        request(age=15.0),
    )

    expected = (
        result.scenario_prediction.degradation_seconds
        - result.baseline_prediction.degradation_seconds
    )

    assert result.degradation_change_seconds == pytest.approx(expected)

    assert result.predicted_lap_time_seconds == pytest.approx(90.0 + expected)


def test_context_adjustment_once(predictor, inference):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        ),
        fuel_change_seconds=-0.2,
        track_change_seconds=-0.1,
    )

    assert result.context_change_seconds == pytest.approx(-0.3)

    assert result.predicted_lap_time_seconds == pytest.approx(89.7)


def test_driver_mismatch(predictor, inference):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        predictor,
        inference,
    )

    with pytest.raises(TyrePaceError, match="driver"):
        predict(
            integrator,
            request(driver_id="D99"),
        )

    predictor.model.predict.assert_not_called()


def test_circuit_mismatch(predictor, inference):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        predictor,
        inference,
    )

    with pytest.raises(TyrePaceError, match="circuit"):
        predict(
            integrator,
            request(circuit_id="circuit_b"),
        )

    predictor.model.predict.assert_not_called()


def test_missing_compound_offsets(predictor, inference):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        predictor,
        inference,
    )

    with pytest.raises(TyrePaceError, match="offsets"):
        predict(
            integrator,
            request(compound=MEDIUM),
        )

    predictor.model.predict.assert_not_called()


def test_incompatible_offset_provenance(predictor, inference):
    offsets = SimpleNamespace(
        adjusted_dataset_fingerprint="f" * 64,
    )

    with pytest.raises(TyrePaceError, match="dataset"):
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
            offsets=offsets,
        )


def test_no_calibration_means_no_combined_bounds(
    predictor,
    inference,
):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        )
    )

    assert result.tyre_uncertainty is None
    assert result.combined_sensitivity_available is False

    assert result.scenario_lower_seconds is None
    assert result.scenario_upper_seconds is None

    assert result.baseline_lower_seconds == 89.5
    assert result.baseline_upper_seconds == 90.5


def test_calibrated_sensitivity(
    predictor,
    inference,
    calibrated,
):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
            calibration=calibrated,
        )
    )

    assert result.tyre_uncertainty is not None

    assert result.tyre_uncertainty.radius_seconds == pytest.approx(0.5)

    assert result.combined_sensitivity_available is True

    assert result.scenario_lower_seconds == pytest.approx(89.0)

    assert result.scenario_upper_seconds == pytest.approx(91.0)


def test_calibrated_sensitivity_with_degradation(
    predictor,
    inference,
    calibrated,
):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
            calibration=calibrated,
        ),
        request(age=15.0),
    )

    assert result.scenario_lower_seconds == pytest.approx(result.predicted_lap_time_seconds - 1.0)

    assert result.scenario_upper_seconds == pytest.approx(result.predicted_lap_time_seconds + 1.0)


def test_insufficient_calibration(
    predictor,
    inference,
):
    calibration = make_calibrated_engine(
        inference,
        races=3,
    )

    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
            calibration=calibration,
        )
    )

    assert result.combined_sensitivity_available is False
    assert result.scenario_lower_seconds is None
    assert result.scenario_upper_seconds is None


def test_uncertainty_evidence_flags(
    predictor,
    inference,
    calibrated,
):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
            calibration=calibrated,
        )
    )

    payload = result.payload()

    assert payload["joint_coverage_calibrated"] is False
    assert payload["compound_offset_uncertainty_included"] is False
    assert payload["context_uncertainty_included"] is False
    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False


def test_tampered_pace_rejected(predictor, inference):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        )
    )

    with pytest.raises(TyrePaceError):
        replace(
            result,
            predicted_lap_time_seconds=99.0,
        )


def test_tampered_degradation_rejected(predictor, inference):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        )
    )

    with pytest.raises(TyrePaceError):
        replace(
            result,
            degradation_change_seconds=1.0,
        )


def test_tampered_compound_change_rejected(
    predictor,
    inference,
):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        )
    )

    with pytest.raises(TyrePaceError):
        replace(
            result,
            compound_change_seconds=-1.0,
        )


def test_tampered_prediction_boundary(
    predictor,
    inference,
):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
        )
    )

    with pytest.raises(TyrePaceError):
        replace(
            result,
            target_lap_number=30,
        )


def test_tampered_uncertainty_provenance(
    predictor,
    inference,
    calibrated,
):
    result = predict(
        AdvancedHierarchicalTyrePaceIntegrator(
            predictor,
            inference,
            calibration=calibrated,
        )
    )

    uncertainty = replace(
        result.tyre_uncertainty,
        baseline_inference_fingerprint="f" * 64,
    )

    with pytest.raises(TyrePaceError):
        replace(
            result,
            tyre_uncertainty=uncertainty,
        )


@pytest.mark.parametrize(
    "fuel,track",
    [
        (100.0, 0.0),
        (0.0, 100.0),
        (10.0, 10.0),
        (float("nan"), 0.0),
        (0.0, float("inf")),
    ],
)
def test_invalid_context_changes(
    predictor,
    inference,
    fuel,
    track,
):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        predictor,
        inference,
    )

    with pytest.raises(TyreDegradationError):
        predict(
            integrator,
            fuel_change_seconds=fuel,
            track_change_seconds=track,
        )


def test_deterministic_result(
    predictor,
    inference,
    calibrated,
):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        predictor,
        inference,
        calibration=calibrated,
    )

    first = predict(integrator)
    second = predict(integrator)

    assert first.fingerprint() == second.fingerprint()


def test_scenario_changes_fingerprint(
    predictor,
    inference,
):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        predictor,
        inference,
    )

    first = predict(integrator)

    second = predict(
        integrator,
        request(age=15.0),
    )

    assert first.fingerprint() != second.fingerprint()
