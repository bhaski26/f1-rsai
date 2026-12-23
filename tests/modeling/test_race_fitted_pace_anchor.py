"""Regression tests for synthetic fitted strategy anchor normalization."""

from dataclasses import replace

import pytest
import test_race_fitted_engine_factory as fixtures

from f1_rsai.modeling.race_fitted_anchor_normalization import (
    normalize_fitted_anchor_age,
)
from f1_rsai.modeling.race_fitted_pace_anchor import (
    SyntheticFittedPaceAnchorBuilder,
)


def make_builder():
    factory = fixtures.make_factory()

    return SyntheticFittedPaceAnchorBuilder(
        factory.binding,
        factory.vehicle_configuration,
    )


def make_progressed_state(laps):
    factory = fixtures.make_factory()

    return (
        factory.vehicle_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=laps,
        )
        .final_state
    )


@pytest.mark.parametrize(
    ("physical_age", "reference_age", "normalized"),
    [
        (0, 1, True),
        (1, 1, False),
        (2, 2, False),
        (5, 5, False),
        (20, 20, False),
        (40, 40, False),
    ],
)
def test_anchor_age_normalization(
    physical_age,
    reference_age,
    normalized,
):
    result = normalize_fitted_anchor_age(physical_age)

    assert result.physical_age_laps == physical_age
    assert result.reference_age_laps == reference_age
    assert result.normalization_applied is normalized
    assert not result.observed_anchor
    assert not result.deployment_authorized


@pytest.mark.parametrize(
    "age",
    [-1, -10, 0.5, True],
)
def test_invalid_physical_age(age):
    with pytest.raises(ValueError):
        normalize_fitted_anchor_age(age)


def test_normalization_fingerprint_distinguishes_physical_age():
    fresh = normalize_fitted_anchor_age(0)
    used = normalize_fitted_anchor_age(1)

    assert fresh.reference_age_laps == used.reference_age_laps
    assert fresh.fingerprint() != used.fingerprint()


def test_normalization_reproducibility():
    first = normalize_fitted_anchor_age(0)
    second = normalize_fitted_anchor_age(0)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_actual_fitted_anchor_on_used_tyre():
    state = make_progressed_state(3)

    result = make_builder().build(
        state,
        "D00",
    )

    assert result.age.physical_age_laps == 3
    assert result.anchor.tyre_age_laps == 3
    assert result.anchor.race_lap == 3
    assert result.anchor.lap_time_seconds > 0.0


def test_actual_fitted_anchor_immediately_after_pit():
    state = make_progressed_state(5)

    mounted = state.entry_for("D00").vehicle.tyre

    assert mounted.age_laps == 0

    result = make_builder().build(
        state,
        "D00",
    )

    assert result.age.physical_age_laps == 0
    assert result.age.reference_age_laps == 1
    assert result.anchor.tyre_age_laps == 1
    assert result.age.normalization_applied
    assert result.degradation_seconds == pytest.approx(0.0)


def test_anchor_does_not_mutate_physical_state():
    state = make_progressed_state(5)
    before = state.fingerprint()

    make_builder().build(
        state,
        "D00",
    )

    assert state.fingerprint() == before
    assert state.entry_for("D00").vehicle.tyre.age_laps == 0


def test_anchor_age_after_first_lap_on_replacement():
    state = make_progressed_state(6)

    result = make_builder().build(
        state,
        "D00",
    )

    assert result.age.physical_age_laps == 1
    assert result.age.reference_age_laps == 1
    assert not result.age.normalization_applied


def test_anchor_independent_pace_accounting():
    state = make_progressed_state(5)

    result = make_builder().build(
        state,
        "D00",
    )

    expected = (
        result.reference_seconds
        + result.compound_offset_seconds
        + result.degradation_seconds
        + result.fuel_effect_seconds
    )

    assert result.anchor.lap_time_seconds == pytest.approx(expected)


def test_anchor_rejects_inconsistent_accounting():
    state = make_progressed_state(5)

    result = make_builder().build(
        state,
        "D00",
    )

    with pytest.raises(ValueError):
        replace(
            result,
            degradation_seconds=(result.degradation_seconds + 1.0),
        )


def test_anchor_rejects_inconsistent_age():
    state = make_progressed_state(5)

    result = make_builder().build(
        state,
        "D00",
    )

    with pytest.raises(ValueError):
        replace(
            result,
            age=normalize_fitted_anchor_age(3),
        )


def test_anchor_rejects_initial_race_boundary():
    with pytest.raises(ValueError):
        make_builder().build(
            fixtures.make_state(),
            "D00",
        )


def test_anchor_rejects_finished_driver():
    state = make_progressed_state(10)

    with pytest.raises(ValueError):
        make_builder().build(
            state,
            "D00",
        )


def test_actual_fitted_anchor_reproducibility():
    state = make_progressed_state(5)
    builder = make_builder()

    first = builder.build(state, "D00")
    second = builder.build(state, "D00")

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_anchor_provenance():
    state = make_progressed_state(5)
    builder = make_builder()

    result = builder.build(state, "D00")

    assert result.state_fingerprint == state.fingerprint()

    assert result.binding_fingerprint == (builder.binding.fingerprint())

    assert result.configuration_fingerprint == (builder.configuration.fingerprint())


def test_anchor_deployment_boundary():
    state = make_progressed_state(5)

    result = make_builder().build(
        state,
        "D00",
    )

    assert not result.observed_anchor
    assert not result.deployment_authorized

    payload = result.payload()

    assert payload["observed_anchor"] is False
    assert payload["historically_calibrated"] is False
    assert payload["deployment_authorized"] is False
