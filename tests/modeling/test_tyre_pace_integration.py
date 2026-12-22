from dataclasses import replace

import pytest
from test_tyre_compound_nonlinear_model import (
    make_mixed_dataset,
)

from f1_rsai.modeling.tyre_artifact_builder import (
    TyreArtifactBuilder,
)
from f1_rsai.modeling.tyre_artifact_store import (
    TyreArtifactStore,
)
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
    TyreInferenceRequest,
)
from f1_rsai.modeling.tyre_pace_contract import (
    TyrePaceBaselineKind,
    TyrePaceError,
    TyrePaceRequest,
)
from f1_rsai.modeling.tyre_pace_integration import (
    TyrePaceConfig,
    TyrePaceIntegrator,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT

SOURCE_DIGEST = "a" * 64


@pytest.fixture(scope="module")
def fitted():
    return TyreCompoundNonlinearModel().fit(
        make_mixed_dataset(
            races=3,
            laps=22,
        )
    )


@pytest.fixture
def artifact(fitted):
    return TyreArtifactBuilder().build(
        fitted,
        TyreDegradationModelKind.LINEAR,
    )


@pytest.fixture
def integrator(artifact):
    return TyrePaceIntegrator(TyreInferenceEngine(artifact))


def tyre_state(
    age=15.0,
    compound=HARD,
    reference=5.0,
):
    return TyreInferenceRequest(
        compound=compound,
        tyre_age_laps=age,
        reference_age_laps=reference,
    )


def context_request(**kwargs):
    values = {
        "baseline_lap_time_seconds": 90.0,
        "baseline_kind": TyrePaceBaselineKind.CONTEXT_ONLY,
        "scenario": tyre_state(),
        "baseline_source_fingerprint": SOURCE_DIGEST,
    }

    values.update(kwargs)

    return TyrePaceRequest(**values)


def inclusive_request(**kwargs):
    values = {
        "baseline_lap_time_seconds": 90.0,
        "baseline_kind": TyrePaceBaselineKind.TYRE_INCLUSIVE,
        "scenario": tyre_state(),
        "baseline_tyre": tyre_state(age=10.0),
        "baseline_source_fingerprint": SOURCE_DIGEST,
    }

    values.update(kwargs)

    return TyrePaceRequest(**values)


@pytest.mark.parametrize(
    ("compound", "rate"),
    [
        (HARD, 0.04),
        (MEDIUM, 0.09),
        (SOFT, 0.16),
    ],
)
def test_context_only_composition(
    integrator,
    compound,
    rate,
):
    result = integrator.predict(context_request(scenario=tyre_state(compound=compound)))

    assert result.tyre_change_seconds == pytest.approx(10.0 * rate)

    assert result.predicted_lap_time_seconds == pytest.approx(90.0 + 10.0 * rate)


def test_tyre_inclusive_delta(integrator):
    result = integrator.predict(inclusive_request())

    assert result.tyre_change_seconds == pytest.approx(0.2)

    assert result.predicted_lap_time_seconds == pytest.approx(90.2)


def test_identical_tyre_state_no_double_counting(
    integrator,
):
    result = integrator.predict(
        inclusive_request(
            baseline_tyre=tyre_state(),
        )
    )

    assert result.tyre_change_seconds == 0.0
    assert result.predicted_lap_time_seconds == 90.0


def test_younger_tyre_improves_pace(integrator):
    result = integrator.predict(
        inclusive_request(
            scenario=tyre_state(age=8.0),
            baseline_tyre=tyre_state(age=18.0),
        )
    )

    assert result.tyre_change_seconds == pytest.approx(-0.4)

    assert result.predicted_lap_time_seconds == pytest.approx(89.6)


def test_fuel_adjustment(integrator):
    result = integrator.predict(
        inclusive_request(
            fuel_change_seconds=-0.3,
        )
    )

    assert result.predicted_lap_time_seconds == pytest.approx(89.9)


def test_track_adjustment(integrator):
    result = integrator.predict(
        inclusive_request(
            track_change_seconds=-0.1,
        )
    )

    assert result.predicted_lap_time_seconds == pytest.approx(90.1)


def test_combined_context(integrator):
    result = integrator.predict(
        inclusive_request(
            fuel_change_seconds=-0.3,
            track_change_seconds=-0.1,
        )
    )

    assert result.context_change_seconds == pytest.approx(-0.4)

    assert result.predicted_lap_time_seconds == pytest.approx(89.8)


def test_missing_baseline_tyre():
    with pytest.raises(TyrePaceError):
        inclusive_request(
            baseline_tyre=None,
        )


def test_unexpected_baseline_tyre():
    with pytest.raises(TyrePaceError):
        context_request(
            baseline_tyre=tyre_state(),
        )


def test_cross_compound_requires_offsets():
    with pytest.raises(
        TyrePaceError,
        match="compound pace offsets",
    ):
        inclusive_request(scenario=tyre_state(compound=SOFT))


def test_reference_mismatch():
    with pytest.raises(
        TyrePaceError,
        match="common reference age",
    ):
        inclusive_request(
            baseline_tyre=tyre_state(
                age=10.0,
                reference=6.0,
            )
        )


@pytest.mark.parametrize(
    "kind",
    list(TyreDegradationModelKind),
)
def test_all_model_families(fitted, kind):
    artifact = TyreArtifactBuilder().build(
        fitted,
        kind,
    )

    engine = TyreInferenceEngine(artifact)

    integrator = TyrePaceIntegrator(engine)

    request = inclusive_request()

    result = integrator.predict(request)

    scenario = engine.predict(request.scenario)

    baseline = engine.predict(request.baseline_tyre)

    assert result.tyre_change_seconds == pytest.approx(
        scenario.degradation_seconds - baseline.degradation_seconds
    )


def test_out_of_domain_scenario(integrator):
    with pytest.raises(TyreDegradationError):
        integrator.predict(
            context_request(
                scenario=tyre_state(age=100.0),
            )
        )


def test_out_of_domain_baseline(integrator):
    with pytest.raises(TyreDegradationError):
        integrator.predict(
            inclusive_request(
                baseline_tyre=tyre_state(age=100.0),
            )
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
    ],
)
def test_invalid_baseline_pace(value):
    with pytest.raises(TyreDegradationError):
        context_request(
            baseline_lap_time_seconds=value,
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
    ],
)
def test_invalid_context(value):
    with pytest.raises(TyreDegradationError):
        context_request(
            fuel_change_seconds=value,
        )


def test_invalid_source_digest():
    with pytest.raises(TyreDegradationError):
        context_request(
            baseline_source_fingerprint="invalid",
        )


def test_baseline_below_pace_limit(integrator):
    with pytest.raises(TyreDegradationError):
        integrator.predict(
            context_request(
                baseline_lap_time_seconds=20.0,
            )
        )


def test_baseline_above_pace_limit(integrator):
    with pytest.raises(TyreDegradationError):
        integrator.predict(
            context_request(
                baseline_lap_time_seconds=400.0,
            )
        )


def test_context_limit(integrator):
    with pytest.raises(
        TyrePaceError,
        match="Context adjustment",
    ):
        integrator.predict(
            context_request(
                fuel_change_seconds=16.0,
            )
        )


def test_context_cancellation_cannot_bypass_limit(
    integrator,
):
    with pytest.raises(TyrePaceError):
        integrator.predict(
            context_request(
                fuel_change_seconds=20.0,
                track_change_seconds=-20.0,
            )
        )


def test_combined_context_limit(integrator):
    with pytest.raises(TyrePaceError):
        integrator.predict(
            context_request(
                fuel_change_seconds=10.0,
                track_change_seconds=10.0,
            )
        )


def test_tyre_change_limit(artifact):
    integrator = TyrePaceIntegrator(
        TyreInferenceEngine(artifact),
        TyrePaceConfig(
            maximum_absolute_tyre_change_seconds=0.01,
        ),
    )

    with pytest.raises(
        TyrePaceError,
        match="Tyre adjustment",
    ):
        integrator.predict(context_request())


def test_composed_pace_limit(integrator):
    with pytest.raises(TyreDegradationError):
        integrator.predict(
            context_request(
                baseline_lap_time_seconds=300.0,
            )
        )


def test_invalid_configuration():
    with pytest.raises(TyreDegradationError):
        TyrePaceConfig(
            minimum_lap_time_seconds=100.0,
            maximum_lap_time_seconds=50.0,
        )


def test_configuration_fingerprint():
    first = TyrePaceConfig()

    second = TyrePaceConfig(
        maximum_lap_time_seconds=400.0,
    )

    assert first.fingerprint() != second.fingerprint()


def test_deterministic_result(integrator):
    request = inclusive_request()

    first = integrator.predict(request)
    second = integrator.predict(request)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_artifact_provenance(integrator, artifact):
    result = integrator.predict(inclusive_request())

    assert result.artifact_fingerprint == (artifact.fingerprint())

    assert result.request.baseline_source_fingerprint == (SOURCE_DIGEST)


def test_loaded_artifact_equivalence(
    tmp_path,
    artifact,
    integrator,
):
    store = TyreArtifactStore(tmp_path)

    digest = store.save(artifact)

    restored = TyrePaceIntegrator(
        TyreInferenceEngine.from_store(
            store,
            digest,
        )
    )

    request = inclusive_request()

    assert restored.predict(request) == (integrator.predict(request))


def test_batch_order(integrator):
    requests = (
        context_request(),
        inclusive_request(),
    )

    results = integrator.predict_many(requests)

    assert tuple(result.request for result in results) == requests


def test_empty_batch(integrator):
    assert integrator.predict_many(()) == ()


def test_tampered_tyre_adjustment(integrator):
    result = integrator.predict(inclusive_request())

    with pytest.raises(TyrePaceError):
        replace(
            result,
            tyre_change_seconds=99.0,
        )


def test_tampered_context_adjustment(integrator):
    result = integrator.predict(inclusive_request())

    with pytest.raises(TyrePaceError):
        replace(
            result,
            context_change_seconds=99.0,
        )


def test_tampered_lap_time(integrator):
    result = integrator.predict(inclusive_request())

    with pytest.raises(TyrePaceError):
        replace(
            result,
            predicted_lap_time_seconds=99.0,
        )


def test_missing_baseline_prediction(integrator):
    result = integrator.predict(inclusive_request())

    with pytest.raises(TyrePaceError):
        replace(
            result,
            baseline_prediction=None,
        )


def test_no_unsupported_claims(integrator):
    result = integrator.predict(inclusive_request())

    assert result.deployment_authorized is False

    assert result.payload()["historically_validated"] is False
