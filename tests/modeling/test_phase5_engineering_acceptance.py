"""Final cross-component engineering acceptance tests for Phase 5."""

from dataclasses import replace
from unittest.mock import patch

import pytest
from tyre_calibration_fixtures import (
    make_calibrated_engine,
    make_inference_engine,
    make_request,
)

from f1_rsai.modeling.advanced_hierarchical_tyre_pace import (
    AdvancedHierarchicalTyrePaceIntegrator,
)
from f1_rsai.modeling.advanced_pace_artifact_inference import (
    load_artifact_predictor,
)
from f1_rsai.modeling.advanced_tyre_pace_integration import (
    race_context_prediction_frame,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyDomainError,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
)
from f1_rsai.modeling.tyre_intelligence import (
    TyreIntelligenceEngine,
)
from f1_rsai.modeling.tyre_intelligence_contract import (
    TyreIntelligenceLimit,
    TyreIntelligenceRequest,
)
from f1_rsai.modeling.tyre_uncertainty_propagation import (
    propagate_tyre_pace_uncertainty,
)

pytest_plugins = ("test_advanced_pace_artifact_inference",)


HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM


@pytest.fixture(scope="module")
def inference():
    return make_inference_engine()


@pytest.fixture(scope="module")
def calibrated(inference):
    return make_calibrated_engine(inference)


def intelligence_request():
    return TyreIntelligenceRequest(
        compound=HARD,
        driver_id="D00",
        circuit_id="circuit_a",
        current_age_laps=10,
        reference_age_laps=5,
        remaining_race_laps=10,
    )


def test_domain_exception_inheritance():
    assert issubclass(
        TyreHierarchyDomainError,
        TyreDegradationError,
    )


def test_observed_age_domain_exception(inference):
    curve = inference.artifact.curve_for(HARD)

    age = curve.maximum_observed_age_laps + 1.0

    with pytest.raises(TyreHierarchyDomainError):
        inference.predict(
            make_request(age=age),
        )


def test_maximum_prediction_age_exception(inference):
    age = inference.artifact.maximum_prediction_age_laps + 1.0

    with pytest.raises(
        TyreHierarchyDomainError,
        match="maximum age",
    ):
        inference.predict(
            make_request(age=age),
        )


def test_maximum_degradation_exception(inference):
    artifact = replace(
        inference.artifact,
        maximum_degradation_seconds=0.001,
    )

    engine = TyreHierarchyInferenceEngine(artifact)

    with pytest.raises(
        TyreHierarchyDomainError,
        match="maximum degradation",
    ):
        engine.predict(
            make_request(age=15.0),
        )


def test_forecast_censors_only_domain_exhaustion(inference):
    engine = TyreIntelligenceEngine(inference)

    original = inference.predict

    def predict(request):
        if request.tyre_age_laps > 12:
            raise TyreHierarchyDomainError("Supported domain exhausted.")

        return original(request)

    with patch.object(
        inference,
        "predict",
        side_effect=predict,
    ):
        result = engine.assess(
            intelligence_request(),
        )

    assert result.forecast[-1].tyre_age_laps == 12

    assert TyreIntelligenceLimit.MODEL_DOMAIN in result.terminal_reasons


def test_unexpected_inference_error_propagates(inference):
    engine = TyreIntelligenceEngine(inference)

    original = inference.predict

    def predict(request):
        if request.tyre_age_laps > 12:
            raise TyreDegradationError("Unexpected inference failure.")

        return original(request)

    with (
        patch.object(
            inference,
            "predict",
            side_effect=predict,
        ),
        pytest.raises(
            TyreDegradationError,
            match="Unexpected inference failure",
        ),
    ):
        engine.assess(
            intelligence_request(),
        )


def test_unexpected_calibration_error_propagates(
    inference,
    calibrated,
):
    engine = TyreIntelligenceEngine(
        inference,
        calibration=calibrated,
    )

    original = calibrated.predict

    def predict(request):
        if request.tyre_age_laps > 12:
            raise TyreDegradationError("Unexpected calibration failure.")

        return original(request)

    with (
        patch.object(
            calibrated,
            "predict",
            side_effect=predict,
        ),
        pytest.raises(
            TyreDegradationError,
            match="Unexpected calibration failure",
        ),
    ):
        engine.assess(
            intelligence_request(),
        )


def test_uncertainty_rejects_different_reference_ages(
    calibrated,
):
    baseline = calibrated.predict(
        make_request(
            age=11.0,
            reference=5.0,
        )
    )

    scenario = calibrated.predict(
        make_request(
            age=15.0,
            reference=6.0,
        )
    )

    with pytest.raises(
        TyreDegradationError,
        match="matching reference ages",
    ):
        propagate_tyre_pace_uncertainty(
            baseline,
            scenario,
            nominal_pace_seconds=90.0,
        )


def test_uncertainty_accepts_matching_reference_ages(
    calibrated,
):
    baseline = calibrated.predict(
        make_request(
            age=11.0,
            reference=5.0,
        )
    )

    scenario = calibrated.predict(
        make_request(
            age=15.0,
            reference=5.0,
        )
    )

    result = propagate_tyre_pace_uncertainty(
        baseline,
        scenario,
        nominal_pace_seconds=90.0,
    )

    assert result.radius_seconds == pytest.approx(0.5)

    assert result.lower_pace_seconds == pytest.approx(89.5)

    assert result.upper_pace_seconds == pytest.approx(90.5)


@pytest.fixture
def restored_predictor(store, stored):
    return load_artifact_predictor(
        store,
        stored.manifest.experiment_fingerprint,
        trusted=True,
        expected_manifest_fingerprint=(stored.manifest.fingerprint),
    )


@pytest.fixture
def feature_row(split):
    return next(
        row.feature_row
        for row in split.validation.dataset.rows
        if row.feature_row.features.tyre_age_laps == 10
    )


def scenario_request(feature_row, *, age=11.0):
    return TyreHierarchyInferenceRequest(
        compound=MEDIUM,
        driver_id=feature_row.driver_id,
        circuit_id="circuit_a",
        tyre_age_laps=age,
        reference_age_laps=5.0,
    )


def test_persisted_predictor_identity_scenario(
    restored_predictor,
    feature_row,
    inference,
):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        restored_predictor,
        inference,
    )

    expected = restored_predictor.predict(
        race_context_prediction_frame(feature_row),
    )

    result = integrator.predict(
        feature_row,
        scenario_request(feature_row),
        circuit_id="circuit_a",
    )

    assert result.baseline_lap_time_seconds == pytest.approx(expected.point[0])

    assert result.predicted_lap_time_seconds == pytest.approx(expected.point[0])

    assert result.total_change_seconds == 0.0

    assert result.baseline_lower_seconds == pytest.approx(expected.lower[0])

    assert result.baseline_upper_seconds == pytest.approx(expected.upper[0])


def test_persisted_predictor_older_tyre(
    restored_predictor,
    feature_row,
    inference,
):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        restored_predictor,
        inference,
    )

    result = integrator.predict(
        feature_row,
        scenario_request(
            feature_row,
            age=15.0,
        ),
        circuit_id="circuit_a",
    )

    assert result.degradation_change_seconds > 0.0

    assert result.predicted_lap_time_seconds > result.baseline_lap_time_seconds

    expected = result.baseline_lap_time_seconds + result.degradation_change_seconds

    assert result.predicted_lap_time_seconds == pytest.approx(expected)


def test_persisted_predictor_calibrated_sensitivity(
    restored_predictor,
    feature_row,
    inference,
    calibrated,
):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        restored_predictor,
        inference,
        calibration=calibrated,
    )

    result = integrator.predict(
        feature_row,
        scenario_request(
            feature_row,
            age=15.0,
        ),
        circuit_id="circuit_a",
    )

    assert result.combined_sensitivity_available

    assert result.tyre_uncertainty is not None

    assert result.tyre_uncertainty.radius_seconds == pytest.approx(0.5)

    assert (
        result.scenario_lower_seconds
        <= result.predicted_lap_time_seconds
        <= result.scenario_upper_seconds
    )

    payload = result.payload()

    assert payload["joint_coverage_calibrated"] is False
    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False


def test_persisted_predictor_deterministic_composition(
    restored_predictor,
    feature_row,
    inference,
):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        restored_predictor,
        inference,
    )

    scenario = scenario_request(
        feature_row,
        age=15.0,
    )

    first = integrator.predict(
        feature_row,
        scenario,
        circuit_id="circuit_a",
    )

    second = integrator.predict(
        feature_row,
        scenario,
        circuit_id="circuit_a",
    )

    assert first.fingerprint() == second.fingerprint()


def test_persisted_predictor_manifest_provenance(
    restored_predictor,
    feature_row,
    inference,
    stored,
):
    integrator = AdvancedHierarchicalTyrePaceIntegrator(
        restored_predictor,
        inference,
    )

    result = integrator.predict(
        feature_row,
        scenario_request(feature_row),
        circuit_id="circuit_a",
    )

    assert result.manifest_fingerprint == stored.manifest.fingerprint

    assert result.experiment_fingerprint == stored.manifest.experiment_fingerprint
