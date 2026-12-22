"""Regression tests for native advanced tyre-aware pace integration."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_tyre_compound_nonlinear_model import make_mixed_dataset

from f1_rsai.data.canonical_race import TyreCompound
from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
    RaceContextFeatures,
)
from f1_rsai.modeling.advanced_pace_artifact_inference import (
    AdvancedPaceArtifactPredictor,
)
from f1_rsai.modeling.advanced_tyre_pace_integration import (
    AdvancedTyrePaceIntegrator,
    next_lap_baseline_state,
    race_context_feature_fingerprint,
    race_context_prediction_frame,
)
from f1_rsai.modeling.tyre_artifact_builder import TyreArtifactBuilder
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
    TyreInferenceRequest,
)
from f1_rsai.modeling.tyre_pace_contract import TyrePaceError

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM


class FeatureRowFixture:
    """Minimal deterministic prediction-boundary fixture."""

    def __init__(self, features):
        self.features = features
        self.feature_lap_number = features.lap_number
        self.target_lap_number = features.lap_number + 1

    def model_dump(self, *, mode):
        return {
            "driver_id": "D1",
            "feature_lap_number": self.feature_lap_number,
            "target_lap_number": self.target_lap_number,
            "features": self.features.model_dump(mode=mode),
        }


def make_row(**overrides):
    values = {
        "lap_number": 20,
        "current_lap_time_seconds": 90.0,
        "personal_best_so_far": 89.0,
        "delta_to_person_best": 1.0,
        "consecutive_history_laps": 5,
        "stint_number": 1,
        "tyre_age_laps": 10,
        "observed_stint_laps": 10,
        "compound": next(c for c in TyreCompound if c.value.lower() == "hard"),
        "fresh_tyre": True,
        "current_pit_lap": False,
        "observed_pit_entries": 0,
        "track_status_green": True,
        "track_status_yellow": False,
        "track_status_safety_car": False,
        "track_status_virtual_safety_car": False,
        "track_status_red": False,
        "track_status_unknown": False,
        "session_elapsed_seconds": 1800.0,
    }

    values.update(overrides)

    return FeatureRowFixture(RaceContextFeatures.model_validate(values))


@pytest.fixture(scope="module")
def inference():
    dataset = make_mixed_dataset(
        races=3,
        laps=22,
    )

    fitted = TyreCompoundNonlinearModel().fit(dataset)

    artifact = TyreArtifactBuilder().build(
        fitted,
        TyreDegradationModelKind.LINEAR,
    )

    return TyreInferenceEngine(artifact)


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


def scenario(age=11.0, compound=HARD):
    return TyreInferenceRequest(
        compound=compound,
        tyre_age_laps=age,
        reference_age_laps=5.0,
    )


def test_numeric_feature_inventory():
    frame = race_context_prediction_frame(make_row())

    assert frame.shape == (1, 45)

    assert tuple(frame.columns) == RACE_CONTEXT_FEATURE_NAMES

    assert frame.iloc[0]["tyre_age_laps"] == 10.0
    assert frame.iloc[0]["compound_hard"] == 1.0
    assert frame.iloc[0]["compound_soft"] == 0.0


def test_missing_optional_features_remain_missing():
    frame = race_context_prediction_frame(make_row())

    assert np.isnan(frame.iloc[0]["rolling_mean_5"])


def test_feature_fingerprint_is_deterministic():
    assert race_context_feature_fingerprint(make_row()) == race_context_feature_fingerprint(
        make_row()
    )


def test_feature_fingerprint_changes_with_age():
    assert race_context_feature_fingerprint(
        make_row(tyre_age_laps=10)
    ) != race_context_feature_fingerprint(make_row(tyre_age_laps=11))


def test_baseline_uses_next_lap_age():
    state = next_lap_baseline_state(
        make_row(),
        reference_age_laps=5.0,
    )

    assert state.compound is HARD
    assert state.tyre_age_laps == 11.0
    assert state.reference_age_laps == 5.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"tyre_age_laps": None},
        {"tyre_age_laps": 0},
        {"stint_number": None},
        {"current_pit_lap": True},
        {"track_status_green": False},
        {"track_status_yellow": True},
        {"track_status_safety_car": True},
        {"track_status_virtual_safety_car": True},
        {"track_status_red": True},
        {"track_status_unknown": True},
        {"rainfall": True},
        {"compound": next(c for c in TyreCompound if c.value.lower() == "wet")},
        {"compound": next(c for c in TyreCompound if c.value.lower() == "intermediate")},
        {"compound": next(c for c in TyreCompound if c.value.lower() == "unknown")},
    ],
)
def test_unsupported_baseline_states(overrides):
    with pytest.raises(TyrePaceError):
        next_lap_baseline_state(
            make_row(**overrides),
            reference_age_laps=5.0,
        )


def test_identity_scenario_does_not_double_count(
    predictor,
    inference,
):
    integration = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    )

    result = integration.predict(
        make_row(),
        scenario(),
    )

    assert result.baseline_lap_time_seconds == 90.0
    assert result.predicted_lap_time_seconds == 90.0
    assert result.total_change_seconds == 0.0

    assert result.baseline_lower_seconds == 89.5
    assert result.baseline_upper_seconds == 90.5

    assert result.scenario_lower_seconds == 89.5
    assert result.scenario_upper_seconds == 90.5

    predictor.model.predict.assert_called_once()


def test_older_tyres_increase_pace_cost(
    predictor,
    inference,
):
    integration = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    )

    result = integration.predict(
        make_row(),
        scenario(age=15.0),
    )

    assert result.predicted_lap_time_seconds > 90.0
    assert result.total_change_seconds > 0.0


def test_younger_tyres_reduce_pace_cost(
    predictor,
    inference,
):
    integration = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    )

    result = integration.predict(
        make_row(),
        scenario(age=7.0),
    )

    assert result.predicted_lap_time_seconds < 90.0


def test_context_changes_are_applied_once(
    predictor,
    inference,
):
    integration = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    )

    result = integration.predict(
        make_row(),
        scenario(),
        fuel_change_seconds=-0.2,
        track_change_seconds=-0.1,
    )

    assert result.predicted_lap_time_seconds == pytest.approx(89.7)

    assert result.scenario_lower_seconds == pytest.approx(89.2)
    assert result.scenario_upper_seconds == pytest.approx(90.2)


def test_cross_compound_without_offsets_is_rejected(
    predictor,
    inference,
):
    integration = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    )

    with pytest.raises(TyrePaceError):
        integration.predict(
            make_row(),
            scenario(compound=MEDIUM),
        )


def test_incompatible_offset_training_dataset_is_rejected(
    predictor,
    inference,
):
    offsets = SimpleNamespace(
        adjusted_dataset_fingerprint="f" * 64,
    )

    with pytest.raises(TyrePaceError):
        AdvancedTyrePaceIntegrator(
            predictor,
            inference,
            offsets=offsets,
        )


def test_matching_offset_training_dataset_is_accepted(
    predictor,
    inference,
):
    offsets = SimpleNamespace(
        adjusted_dataset_fingerprint=(inference.artifact.training_dataset_fingerprint),
    )

    integration = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
        offsets=offsets,
    )

    assert integration.offsets is offsets


def test_result_preserves_prediction_boundary(
    predictor,
    inference,
):
    row = make_row()

    result = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    ).predict(row, scenario())

    assert result.feature_lap_number == 20
    assert result.target_lap_number == 21

    assert result.feature_fingerprint == (race_context_feature_fingerprint(row))


def test_result_preserves_model_provenance(
    predictor,
    inference,
):
    result = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    ).predict(make_row(), scenario())

    assert result.experiment_fingerprint == "a" * 64
    assert result.manifest_fingerprint == "b" * 64


def test_scenario_bounds_are_not_claimed_as_calibrated(
    predictor,
    inference,
):
    result = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    ).predict(make_row(), scenario())

    assert result.baseline_nominal_coverage == 0.9
    assert result.scenario_coverage_calibrated is False
    assert result.deployment_authorized is False

    payload = result.payload()

    assert payload["joint_uncertainty_calibrated"] is False
    assert payload["historically_validated"] is False
    assert payload["causal_effect_established"] is False


def test_result_fingerprint_is_deterministic(
    predictor,
    inference,
):
    integration = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    )

    first = integration.predict(make_row(), scenario())
    second = integration.predict(make_row(), scenario())

    assert first.fingerprint() == second.fingerprint()


def test_result_fingerprint_changes_with_scenario(
    predictor,
    inference,
):
    integration = AdvancedTyrePaceIntegrator(
        predictor,
        inference,
    )

    first = integration.predict(make_row(), scenario())
    second = integration.predict(
        make_row(),
        scenario(age=15.0),
    )

    assert first.fingerprint() != second.fingerprint()
