from dataclasses import replace

import pytest
from test_tyre_compound_nonlinear_model import (
    make_mixed_dataset,
)
from test_tyre_compound_offsets import make_model
from tyre_offset_fixtures import (
    HARD,
    MEDIUM,
    SOFT,
    make_offset_dataset,
)

from f1_rsai.modeling.tyre_artifact_builder import (
    TyreArtifactBuilder,
)
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    TyreDegradationModelKind,
    degradation_fingerprint,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
    TyreInferenceRequest,
)
from f1_rsai.modeling.tyre_pace_adapter import (
    TyreCounterfactualRequest,
    TyrePacePredictorAdapter,
)
from f1_rsai.modeling.tyre_pace_integration import (
    TyrePaceConfig,
)


def state(compound=HARD, age=15.0, reference=5.0):
    return TyreInferenceRequest(
        compound=compound,
        tyre_age_laps=age,
        reference_age_laps=reference,
    )


@pytest.fixture(scope="module")
def inference():
    fitted = TyreCompoundNonlinearModel().fit(make_mixed_dataset(races=3, laps=22))

    artifact = TyreArtifactBuilder().build(
        fitted,
        TyreDegradationModelKind.LINEAR,
    )

    return TyreInferenceEngine(artifact)


@pytest.fixture(scope="module")
def offsets():
    dataset, context = make_offset_dataset()

    return make_model(context).fit(dataset)


def make_adapter(inference, offsets=None, **kwargs):
    values = {
        "predictor": lambda features: features["pace"],
        "inference": inference,
        "model_fingerprint": "a" * 64,
        "feature_fingerprint": degradation_fingerprint,
        "offsets": offsets,
    }

    values.update(kwargs)

    return TyrePacePredictorAdapter(**values)


@pytest.fixture
def adapter(inference, offsets):
    return make_adapter(inference, offsets)


def test_baseline_prediction(adapter):
    baseline = adapter.predict_baseline(
        {"pace": 90.0},
        state(),
    )

    assert baseline.lap_time_seconds == 90.0
    assert baseline.model_fingerprint == "a" * 64


def test_identical_state(adapter):
    result = adapter.predict(
        {"pace": 90.0},
        state(),
        state(),
    )

    assert result.compound_change_seconds == 0.0
    assert result.degradation_change_seconds == 0.0
    assert result.predicted_lap_time_seconds == 90.0


def test_same_compound_older_tyre(adapter):
    result = adapter.predict(
        {"pace": 90.0},
        state(age=10.0),
        state(age=15.0),
    )

    assert result.predicted_lap_time_seconds == pytest.approx(90.2)


@pytest.mark.parametrize("compound", [MEDIUM, SOFT])
def test_cross_compound_reference_age(
    adapter,
    offsets,
    compound,
):
    result = adapter.predict(
        {"pace": 90.0},
        state(age=5.0),
        state(compound, age=5.0),
    )

    assert result.degradation_change_seconds == pytest.approx(0.0)

    assert result.predicted_lap_time_seconds == pytest.approx(
        90.0 + offsets.difference(HARD, compound)
    )


def test_cross_compound_complete_equation(
    adapter,
    offsets,
    inference,
):
    baseline = state(HARD, age=15.0)
    scenario = state(SOFT, age=8.0)

    result = adapter.predict(
        {"pace": 90.0},
        baseline,
        scenario,
        fuel_change_seconds=-0.2,
        track_change_seconds=-0.1,
    )

    expected = (
        90.0
        + offsets.difference(HARD, SOFT)
        + inference.predict(scenario).degradation_seconds
        - inference.predict(baseline).degradation_seconds
        - 0.3
    )

    assert result.predicted_lap_time_seconds == pytest.approx(expected)


def test_missing_offsets(inference):
    adapter = make_adapter(inference)

    with pytest.raises(
        TyreDegradationError,
        match="requires offsets",
    ):
        adapter.predict(
            {"pace": 90.0},
            state(HARD),
            state(SOFT),
        )


def test_same_compound_without_offsets(inference):
    adapter = make_adapter(inference)

    result = adapter.predict(
        {"pace": 90.0},
        state(),
        state(),
    )

    assert result.predicted_lap_time_seconds == 90.0


def test_insufficient_offsets(inference):
    dataset, context = make_offset_dataset(races=1)

    offsets = make_model(context).fit(dataset)

    adapter = make_adapter(inference, offsets)

    with pytest.raises(TyreDegradationError):
        adapter.predict(
            {"pace": 90.0},
            state(HARD),
            state(SOFT),
        )


def test_offset_reference_mismatch(adapter):
    with pytest.raises(
        TyreDegradationError,
        match="reference age mismatch",
    ):
        adapter.predict(
            {"pace": 90.0},
            state(HARD, reference=6.0),
            state(SOFT, reference=6.0),
        )


def test_common_reference_required(adapter):
    with pytest.raises(TyreDegradationError):
        adapter.predict(
            {"pace": 90.0},
            state(reference=5.0),
            state(reference=6.0),
        )


def test_offset_provenance(adapter, offsets):
    result = adapter.predict(
        {"pace": 90.0},
        state(HARD),
        state(SOFT),
    )

    assert result.compound_offset_fingerprint == offsets.fingerprint()


def test_feature_provenance(adapter):
    features = {"pace": 90.0}

    result = adapter.predict(
        features,
        state(),
        state(),
    )

    assert result.request.baseline.feature_fingerprint == (degradation_fingerprint(features))


def test_configuration_provenance(inference, offsets):
    first = make_adapter(inference, offsets)

    second = make_adapter(
        inference,
        offsets,
        config=TyrePaceConfig(
            maximum_lap_time_seconds=400.0,
        ),
    )

    first_result = first.predict(
        {"pace": 90.0},
        state(),
        state(),
    )

    second_result = second.predict(
        {"pace": 90.0},
        state(),
        state(),
    )

    assert first_result.fingerprint() != second_result.fingerprint()


def test_model_mismatch(adapter):
    baseline = adapter.predict_baseline(
        {"pace": 90.0},
        state(),
    )

    baseline = replace(
        baseline,
        model_fingerprint="b" * 64,
    )

    with pytest.raises(
        TyreDegradationError,
        match="predictor fingerprint mismatch",
    ):
        adapter.compose(
            TyreCounterfactualRequest(
                baseline=baseline,
                scenario=state(),
            )
        )


def test_predictor_mutation(inference):
    def predictor(features):
        features["pace"] = 95.0
        return 90.0

    adapter = make_adapter(
        inference,
        predictor=predictor,
    )

    with pytest.raises(
        TyreDegradationError,
        match="mutated",
    ):
        adapter.predict_baseline(
            {"pace": 90.0},
            state(),
        )


def test_predictor_called_once(inference):
    calls = []

    def predictor(features):
        calls.append(features)
        return 90.0

    adapter = make_adapter(
        inference,
        predictor=predictor,
    )

    adapter.predict(
        {"pace": 90.0},
        state(),
        state(),
    )

    assert len(calls) == 1


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -1.0, True],
)
def test_invalid_baseline_prediction(adapter, value):
    with pytest.raises(TyreDegradationError):
        adapter.predict(
            {"pace": value},
            state(),
            state(),
        )


def test_context_limit(adapter):
    with pytest.raises(TyreDegradationError):
        adapter.predict(
            {"pace": 90.0},
            state(),
            state(),
            fuel_change_seconds=20.0,
        )


def test_prediction_domain(adapter):
    with pytest.raises(TyreDegradationError):
        adapter.predict(
            {"pace": 90.0},
            state(),
            state(age=100.0),
        )


def test_tampered_pace(adapter):
    result = adapter.predict(
        {"pace": 90.0},
        state(),
        state(),
    )

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            predicted_lap_time_seconds=99.0,
        )


def test_tampered_degradation(adapter):
    result = adapter.predict(
        {"pace": 90.0},
        state(),
        state(),
    )

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            degradation_change_seconds=99.0,
        )


def test_determinism(adapter):
    first = adapter.predict(
        {"pace": 90.0},
        state(HARD),
        state(SOFT),
    )

    second = adapter.predict(
        {"pace": 90.0},
        state(HARD),
        state(SOFT),
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_deployment_restriction(adapter):
    result = adapter.predict(
        {"pace": 90.0},
        state(),
        state(),
    )

    assert result.deployment_authorized is False
    assert result.payload()["historically_validated"] is False
