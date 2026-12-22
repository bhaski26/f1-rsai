from dataclasses import replace

import pytest
from test_tyre_hierarchical_model import (
    make_config,
    make_hierarchy_dataset,
    make_inventory,
)
from tyre_calibration_fixtures import (
    HARD,
    make_calibrated_engine,
    make_inference_engine,
    make_request,
)

from f1_rsai.modeling.tyre_cliff_contract import TyreCliffPoint
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalModel,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyArtifactBuilder,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
)
from f1_rsai.modeling.tyre_intelligence import (
    TyreIntelligenceEngine,
)
from f1_rsai.modeling.tyre_intelligence_contract import (
    TyreIntelligenceLimit,
    TyreIntelligenceRequest,
)
from f1_rsai.modeling.tyre_life_contract import TyreLifeConfig


@pytest.fixture(scope="module")
def inference():
    return make_inference_engine()


@pytest.fixture(scope="module")
def engine(inference):
    return TyreIntelligenceEngine(inference)


def request(**kwargs):
    values = {
        "compound": HARD,
        "driver_id": "D00",
        "circuit_id": "circuit_a",
        "current_age_laps": 10,
        "reference_age_laps": 5,
        "remaining_race_laps": 10,
    }

    values.update(kwargs)

    return TyreIntelligenceRequest(**values)


def test_current_prediction(engine, inference):
    result = engine.assess(request())

    assert result.current_prediction == inference.predict(make_request(age=10.0))


def test_forecast_inventory(engine):
    result = engine.assess(request())

    assert len(result.forecast) == 11


def test_race_distance_limit(engine):
    result = engine.assess(request(remaining_race_laps=3))

    assert result.forecast[-1].additional_laps == 3

    assert TyreIntelligenceLimit.RACE_DISTANCE in result.terminal_reasons


def test_race_finished(engine):
    result = engine.assess(request(remaining_race_laps=0))

    assert len(result.forecast) == 1

    assert result.nominal_life.remaining_competitive_laps == 0


def test_forecast_horizon(inference):
    engine = TyreIntelligenceEngine(
        inference,
        configuration=TyreLifeConfig(maximum_forecast_laps=3),
    )

    result = engine.assess(request())

    assert len(result.forecast) == 4

    assert TyreIntelligenceLimit.FORECAST_HORIZON in result.terminal_reasons


def test_maximum_age_limit(inference):
    engine = TyreIntelligenceEngine(
        inference,
        configuration=TyreLifeConfig(
            maximum_forecast_laps=10,
            maximum_tyre_age_laps=12,
        ),
    )

    result = engine.assess(request())

    assert result.forecast[-1].tyre_age_laps == 12

    assert TyreIntelligenceLimit.MAXIMUM_TYRE_AGE in result.terminal_reasons


def test_current_age_exceeds_limit(inference):
    engine = TyreIntelligenceEngine(
        inference,
        configuration=TyreLifeConfig(
            maximum_forecast_laps=5,
            maximum_tyre_age_laps=9,
        ),
    )

    with pytest.raises(TyreDegradationError):
        engine.assess(request())


def test_model_domain_limit(engine):
    result = engine.assess(request(remaining_race_laps=60))

    assert TyreIntelligenceLimit.MODEL_DOMAIN in result.terminal_reasons


def test_no_calibration(engine):
    result = engine.assess(request())

    assert result.uncertainty_available is False
    assert result.conservative_life is None
    assert result.optimistic_life is None


def test_calibrated_intelligence(inference):
    calibrated = make_calibrated_engine(inference)

    engine = TyreIntelligenceEngine(
        inference,
        calibration=calibrated,
    )

    result = engine.assess(request())

    assert result.uncertainty_available is True

    assert all(point.radius_seconds == pytest.approx(0.25) for point in result.forecast)


def test_calibration_provenance(inference):
    calibrated = make_calibrated_engine(inference)

    result = TyreIntelligenceEngine(
        inference,
        calibration=calibrated,
    ).assess(request())

    assert result.calibration_artifact_fingerprint == (calibrated.calibration.fingerprint())


def test_unavailable_calibration(inference):
    calibrated = make_calibrated_engine(
        inference,
        races=1,
    )

    result = TyreIntelligenceEngine(
        inference,
        calibration=calibrated,
    ).assess(request())

    assert result.uncertainty_available is False

    assert result.calibration_artifact_fingerprint is not None


def test_zero_radius(inference):
    calibrated = make_calibrated_engine(
        inference,
        radius=0.0,
    )

    result = TyreIntelligenceEngine(
        inference,
        calibration=calibrated,
    ).assess(request())

    assert result.nominal_life == result.conservative_life
    assert result.nominal_life == result.optimistic_life


def test_life_scenario_order(inference):
    result = TyreIntelligenceEngine(
        inference,
        calibration=make_calibrated_engine(inference),
    ).assess(request(remaining_race_laps=30))

    assert (
        result.conservative_life.remaining_competitive_laps
        <= result.nominal_life.remaining_competitive_laps
        <= result.optimistic_life.remaining_competitive_laps
    )


def test_deterministic_result(engine):
    first = engine.assess(request())
    second = engine.assess(request())

    assert first == second

    assert first.fingerprint() == second.fingerprint()


def test_batch_order(engine):
    requests = (
        request(current_age_laps=10),
        request(current_age_laps=12),
    )

    results = engine.assess_many(requests)

    assert tuple(result.request for result in results) == requests


def test_empty_batch(engine):
    assert engine.assess_many(()) == ()


def test_unknown_groups(engine):
    result = engine.assess(
        request(
            driver_id="unknown_driver",
            circuit_id="unknown_circuit",
        )
    )

    assert result.current_prediction.degradation_seconds >= 0.0


@pytest.mark.parametrize(
    "changes",
    [
        {"current_age_laps": 0},
        {"reference_age_laps": 0},
        {"reference_age_laps": 11},
        {"remaining_race_laps": -1},
        {"remaining_race_laps": True},
        {"driver_id": ""},
        {"circuit_id": ""},
        {"compound": TyreDegradationCompound.WET},
        {"compound": TyreDegradationCompound.INTERMEDIATE},
    ],
)
def test_invalid_request(changes):
    with pytest.raises(TyreDegradationError):
        request(**changes)


def test_future_history_rejected():
    with pytest.raises(TyreDegradationError):
        request(history=(TyreCliffPoint(11, 0.5),))


def test_duplicate_history_rejected():
    with pytest.raises(TyreDegradationError):
        request(
            history=(
                TyreCliffPoint(5, 0.1),
                TyreCliffPoint(5, 0.2),
            )
        )


def test_out_of_order_history_rejected():
    with pytest.raises(TyreDegradationError):
        request(
            history=(
                TyreCliffPoint(6, 0.1),
                TyreCliffPoint(5, 0.2),
            )
        )


def test_cliff_history_preserved(engine):
    history = tuple(
        TyreCliffPoint(
            age,
            age * 0.1,
        )
        for age in range(1, 11)
    )

    result = engine.assess(request(history=history))

    assert result.request.history == history


def test_observed_cliff(engine):
    history = tuple(
        TyreCliffPoint(
            age,
            (age * 0.02 if age <= 6 else 0.12 + (age - 6) * 0.5),
        )
        for age in range(1, 12)
    )

    result = engine.assess(
        request(
            current_age_laps=11,
            history=history,
        )
    )

    assert result.cliff.assessment.cliff_detected is True


def test_extrapolation_configuration_rejected(inference):
    with pytest.raises(TyreDegradationError):
        TyreIntelligenceEngine(
            inference,
            configuration=TyreLifeConfig(allow_extrapolation=True),
        )


def test_tampered_life_rejected(engine):
    result = engine.assess(request())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            nominal_life=replace(
                result.nominal_life,
                remaining_competitive_laps=999,
            ),
        )


def test_tampered_request_rejected(engine):
    result = engine.assess(request())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            request=request(current_age_laps=11),
        )


def test_no_unsupported_claims(engine):
    result = engine.assess(request())

    payload = result.payload()

    for key in (
        "marginal_rate_uncertainty_estimated",
        "remaining_life_coverage_calibrated",
        "physical_tyre_life_established",
        "historically_validated",
        "deployment_authorized",
    ):
        assert payload[key] is False


@pytest.mark.parametrize(
    "kind",
    list(TyreDegradationModelKind),
)
def test_all_composite_model_families(kind):
    dataset = make_hierarchy_dataset()

    fitted = TyreHierarchicalModel(make_config(model_kind=kind)).fit(
        dataset,
        make_inventory(dataset),
    )

    artifact = TyreHierarchyArtifactBuilder().build(fitted)

    inference = TyreHierarchyInferenceEngine(artifact)

    engine = TyreIntelligenceEngine(inference)

    result = engine.assess(request())

    for point in result.forecast:
        expected = inference.predict(make_request(age=float(point.tyre_age_laps)))

        assert point.total_degradation_seconds == pytest.approx(expected.degradation_seconds)

        assert point.marginal_rate_seconds_per_lap == pytest.approx(
            expected.prediction.marginal_rate_seconds_per_lap
        )
