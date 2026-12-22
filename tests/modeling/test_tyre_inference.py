from dataclasses import replace

import pytest
from test_tyre_compound_nonlinear_model import (
    make_mixed_dataset,
)

from f1_rsai.modeling.tyre_artifact_builder import (
    TyreArtifactBuilder,
)
from f1_rsai.modeling.tyre_artifact_contract import (
    TyreArtifactError,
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
from f1_rsai.modeling.tyre_degradation_math import (
    marginal_degradation_rate,
    relative_degradation,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
    TyreInferenceRequest,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT


@pytest.fixture(scope="module")
def fitted():
    return TyreCompoundNonlinearModel().fit(
        make_mixed_dataset(
            kind=TyreDegradationModelKind.LINEAR,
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
def engine(artifact):
    return TyreInferenceEngine(artifact)


def make_request(
    compound=HARD,
    age=15.0,
    reference=5.0,
):
    return TyreInferenceRequest(
        compound=compound,
        tyre_age_laps=age,
        reference_age_laps=reference,
    )


@pytest.mark.parametrize(
    ("compound", "rate"),
    [
        (HARD, 0.04),
        (MEDIUM, 0.09),
        (SOFT, 0.16),
    ],
)
def test_exact_linear_inference(
    engine,
    compound,
    rate,
):
    result = engine.predict(make_request(compound))

    assert result.degradation_seconds == pytest.approx(10.0 * rate)

    assert result.marginal_rate_seconds_per_lap == pytest.approx(rate)


@pytest.mark.parametrize(
    "kind",
    list(TyreDegradationModelKind),
)
@pytest.mark.parametrize(
    "compound",
    [HARD, MEDIUM, SOFT],
)
def test_inference_matches_fitted_curve(
    fitted,
    kind,
    compound,
):
    artifact = TyreArtifactBuilder().build(
        fitted,
        kind,
    )

    request = make_request(compound)

    result = TyreInferenceEngine(artifact).predict(request)

    curve = fitted.curve_for(
        compound,
        kind,
    )

    expected = relative_degradation(
        curve,
        request.tyre_age_laps,
        reference_age_laps=(request.reference_age_laps),
    )

    assert result.degradation_seconds == expected

    assert result.marginal_rate_seconds_per_lap == marginal_degradation_rate(
        curve,
        request.tyre_age_laps,
    )


def test_zero_elapsed_age(engine):
    result = engine.predict(
        make_request(
            age=5.0,
            reference=5.0,
        )
    )

    assert result.degradation_seconds == 0.0


def test_fractional_age(engine):
    result = engine.predict(make_request(age=15.5))

    assert result.degradation_seconds == pytest.approx(10.5 * 0.04)


def test_monotonic_linear_inference(engine):
    values = tuple(
        engine.predict(make_request(age=float(age))).degradation_seconds for age in range(5, 20)
    )

    assert values == tuple(sorted(values))


def test_prediction_provenance(engine, artifact):
    result = engine.predict(make_request())

    assert result.artifact_fingerprint == artifact.fingerprint()

    assert result.curve_fingerprint == artifact.curve_for(HARD).curve.fingerprint


def test_loaded_artifact_inference(
    tmp_path,
    artifact,
    engine,
):
    store = TyreArtifactStore(tmp_path)

    fingerprint = store.save(artifact)

    restored = TyreInferenceEngine.from_store(
        store,
        fingerprint,
    )

    request = make_request()

    assert restored.predict(request) == engine.predict(request)


def test_deterministic_inference(engine):
    request = make_request()

    first = engine.predict(request)
    second = engine.predict(request)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_batch_prediction(engine):
    requests = tuple(make_request(compound) for compound in (HARD, MEDIUM, SOFT))

    results = engine.predict_many(requests)

    assert len(results) == 3

    assert tuple(result.request for result in results) == requests


def test_empty_batch(engine):
    assert engine.predict_many(()) == ()


def test_batch_rejects_invalid_domain(engine):
    with pytest.raises(TyreArtifactError):
        engine.predict_many(
            (
                make_request(),
                make_request(age=100.0),
            )
        )


def test_minimum_observed_age(engine, artifact):
    minimum = artifact.curve_for(HARD).minimum_observed_age_laps

    result = engine.predict(
        make_request(
            age=float(minimum),
            reference=float(minimum),
        )
    )

    assert result.degradation_seconds == 0.0


def test_maximum_observed_age(engine, artifact):
    maximum = artifact.curve_for(HARD).maximum_observed_age_laps

    result = engine.predict(make_request(age=float(maximum)))

    assert result.extrapolated is False


def test_reference_below_training_domain(engine):
    with pytest.raises(
        TyreArtifactError,
        match="Reference age",
    ):
        engine.predict(make_request(reference=1.0))


def test_age_above_training_domain(engine):
    with pytest.raises(
        TyreArtifactError,
        match="outside the observed training domain",
    ):
        engine.predict(make_request(age=100.0))


def test_configured_age_limit(artifact):
    engine = TyreInferenceEngine(
        replace(
            artifact,
            maximum_prediction_age_laps=10.0,
        )
    )

    with pytest.raises(
        TyreArtifactError,
        match="configured prediction limit",
    ):
        engine.predict(make_request(age=11.0))


def test_degradation_limit(artifact):
    engine = TyreInferenceEngine(
        replace(
            artifact,
            maximum_degradation_seconds=0.01,
        )
    )

    with pytest.raises(TyreDegradationError):
        engine.predict(make_request())


@pytest.mark.parametrize(
    "compound",
    [
        TyreDegradationCompound.UNKNOWN,
        TyreDegradationCompound.INTERMEDIATE,
        TyreDegradationCompound.WET,
    ],
)
def test_unsupported_compound(compound):
    with pytest.raises(TyreArtifactError):
        make_request(compound)


@pytest.mark.parametrize(
    ("age", "reference"),
    [
        (0.0, 1.0),
        (4.0, 5.0),
        (15.0, 0.0),
        (float("nan"), 5.0),
        (float("inf"), 5.0),
        (15.0, float("nan")),
        (True, 1.0),
    ],
)
def test_invalid_request(age, reference):
    with pytest.raises(TyreDegradationError):
        make_request(
            age=age,
            reference=reference,
        )


def test_no_unsupported_claims(engine):
    result = engine.predict(make_request())

    payload = result.payload()

    assert result.deployment_authorized is False
    assert result.extrapolated is False

    assert payload["physical_tyre_wear_established"] is False
    assert payload["historical_acceptance_established"] is False
