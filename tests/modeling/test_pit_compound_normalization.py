"""Reference-age normalization and compound-change tests."""

from dataclasses import replace

import pytest
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_compound_normalization import (
    PitCompoundNormalizationError,
    PitCompoundNormalizer,
    PitCompoundState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyDomainError,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM


@pytest.fixture(scope="module")
def inference():
    engine = make_inference_engine()

    return type(engine)(
        replace(
            engine.artifact,
            allow_extrapolation=True,
        )
    )


def make_state(
    age=10.0,
    compound=HARD,
    driver_id="D00",
    circuit_id="circuit_a",
):
    return PitCompoundState(
        compound=compound,
        tyre_age_laps=age,
        driver_id=driver_id,
        circuit_id=circuit_id,
    )


def make_normalizer(inference):
    return PitCompoundNormalizer(
        inference,
        reference_age_laps=5.0,
    )


@pytest.mark.parametrize(
    "age",
    [
        -1.0,
        0.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
    ],
)
def test_invalid_age(age):
    with pytest.raises(TyreDegradationError):
        make_state(age=age)


@pytest.mark.parametrize(
    "compound",
    [
        TyreDegradationCompound.WET,
        TyreDegradationCompound.INTERMEDIATE,
        TyreDegradationCompound.UNKNOWN,
        "hard",
    ],
)
def test_invalid_compound(compound):
    with pytest.raises(TyreDegradationError):
        make_state(compound=compound)


@pytest.mark.parametrize(
    "age",
    [1.0, 2.0, 3.0, 4.0],
)
def test_younger_than_reference(inference, age):
    result = make_normalizer(inference).normalize(make_state(age))

    assert result.signed_degradation_seconds < 0.0
    assert result.reference_age_laps == 5.0


def test_reference_age_zero(inference):
    result = make_normalizer(inference).normalize(make_state(5.0))

    assert result.signed_degradation_seconds == 0.0


@pytest.mark.parametrize(
    "age",
    [6.0, 10.0, 15.0, 20.0],
)
def test_older_than_reference(inference, age):
    result = make_normalizer(inference).normalize(make_state(age))

    assert result.signed_degradation_seconds > 0.0


def test_identity_comparison(inference):
    state = make_state()

    result = make_normalizer(inference).compare(
        state,
        state,
    )

    assert result.compound_change_seconds == 0.0
    assert result.degradation_change_seconds == 0.0
    assert result.total_change_seconds == 0.0


def test_fresh_tyre_advantage(inference):
    result = make_normalizer(inference).compare(
        make_state(15.0),
        make_state(1.0),
    )

    assert result.total_change_seconds < 0.0


def test_older_tyre_penalty(inference):
    result = make_normalizer(inference).compare(
        make_state(1.0),
        make_state(15.0),
    )

    assert result.total_change_seconds > 0.0


def test_reverse_comparison(inference):
    normalizer = make_normalizer(inference)

    first = normalizer.compare(
        make_state(15.0),
        make_state(1.0),
    )

    second = normalizer.compare(
        make_state(1.0),
        make_state(15.0),
    )

    assert first.total_change_seconds == pytest.approx(-second.total_change_seconds)


def test_reference_age_invariance(inference):
    baseline = make_state(15.0)
    scenario = make_state(1.0)

    first = PitCompoundNormalizer(
        inference,
        reference_age_laps=1.0,
    ).compare(baseline, scenario)

    second = PitCompoundNormalizer(
        inference,
        reference_age_laps=5.0,
    ).compare(baseline, scenario)

    assert first.total_change_seconds == pytest.approx(second.total_change_seconds)


def test_cross_compound_requires_offsets(inference):
    with pytest.raises(
        PitCompoundNormalizationError,
        match="requires compound offsets",
    ):
        make_normalizer(inference).compare(
            make_state(10.0, HARD),
            make_state(1.0, MEDIUM),
        )


def test_driver_mismatch(inference):
    with pytest.raises(
        PitCompoundNormalizationError,
        match="Driver mismatch",
    ):
        make_normalizer(inference).compare(
            make_state(),
            make_state(driver_id="D01"),
        )


def test_circuit_mismatch(inference):
    with pytest.raises(
        PitCompoundNormalizationError,
        match="Circuit mismatch",
    ):
        make_normalizer(inference).compare(
            make_state(),
            make_state(circuit_id="circuit_b"),
        )


def test_model_domain_preserved(inference):
    with pytest.raises(TyreHierarchyDomainError):
        make_normalizer(inference).normalize(make_state(1000.0))


def test_tampered_degradation_sign(inference):
    result = make_normalizer(inference).normalize(make_state(1.0))

    with pytest.raises(PitCompoundNormalizationError):
        replace(
            result,
            signed_degradation_seconds=1.0,
        )


def test_tampered_reference_degradation(inference):
    result = make_normalizer(inference).normalize(make_state(5.0))

    with pytest.raises(PitCompoundNormalizationError):
        replace(
            result,
            signed_degradation_seconds=1.0,
        )


def test_tampered_comparison(inference):
    result = make_normalizer(inference).compare(
        make_state(15.0),
        make_state(1.0),
    )

    with pytest.raises(PitCompoundNormalizationError):
        replace(
            result,
            degradation_change_seconds=999.0,
        )


def test_tampered_same_compound_offset(inference):
    result = make_normalizer(inference).compare(
        make_state(15.0),
        make_state(1.0),
    )

    with pytest.raises(PitCompoundNormalizationError):
        replace(
            result,
            compound_change_seconds=1.0,
        )


def test_deterministic_fingerprint(inference):
    normalizer = make_normalizer(inference)

    first = normalizer.compare(
        make_state(15.0),
        make_state(1.0),
    )

    second = normalizer.compare(
        make_state(15.0),
        make_state(1.0),
    )

    assert first.fingerprint() == second.fingerprint()


def test_evidence_restrictions(inference):
    result = make_normalizer(inference).compare(
        make_state(15.0),
        make_state(1.0),
    )

    assert not result.deployment_authorized
    assert result.payload()["historically_validated"] is False
    assert result.payload()["causal_counterfactual_established"] is False
