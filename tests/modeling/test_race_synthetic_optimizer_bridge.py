"""Verify actual fitted optimization with synthetic zero-age anchors."""

from dataclasses import replace

import pytest
import test_race_fitted_pace_anchor as anchor_fixtures
import test_race_fitted_strategy_factory as strategy_fixtures

from f1_rsai.modeling.race_fitted_anchor_normalization import (
    normalize_fitted_anchor_age,
)
from f1_rsai.modeling.race_strategy_optimizer_adapter import (
    simulated_race_snapshot,
)
from f1_rsai.modeling.race_synthetic_forecast_context import (
    SyntheticRaceForecastContext,
)
from f1_rsai.modeling.race_synthetic_optimizer_bridge import (
    SyntheticFittedOptimizerBridge,
)


def make_context(*, completed_laps=5):
    state = anchor_fixtures.make_progressed_state(completed_laps)

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    anchor = anchor_fixtures.make_builder().build(
        state,
        "D00",
    )

    return SyntheticRaceForecastContext(
        snapshot=snapshot,
        synthetic_anchor=anchor,
    )


def make_bridge():
    factory = strategy_fixtures.make_factory()

    return SyntheticFittedOptimizerBridge(factory.forecast_factory())


def test_zero_age_context_preserves_physical_age():
    context = make_context()

    assert context.physical_age_laps == 0
    assert context.reference_age_laps == 1

    assert context.snapshot.race_state.current_tyre.age_laps == 0


def test_used_tyre_context():
    context = make_context(completed_laps=3)

    assert context.physical_age_laps == 3
    assert context.reference_age_laps == 3


def test_context_after_first_replacement_lap():
    context = make_context(completed_laps=6)

    assert context.physical_age_laps == 1
    assert context.reference_age_laps == 1


def test_context_rejects_driver_mismatch():
    context = make_context()

    anchor = replace(
        context.synthetic_anchor.anchor,
        driver_id="OTHER",
    )

    synthetic = replace(
        context.synthetic_anchor,
        anchor=anchor,
    )

    with pytest.raises(ValueError):
        replace(
            context,
            synthetic_anchor=synthetic,
        )


def test_context_rejects_circuit_mismatch():
    context = make_context()

    anchor = replace(
        context.synthetic_anchor.anchor,
        circuit_id="other_circuit",
    )

    synthetic = replace(
        context.synthetic_anchor,
        anchor=anchor,
    )

    with pytest.raises(ValueError):
        replace(
            context,
            synthetic_anchor=synthetic,
        )


def test_context_rejects_race_lap_mismatch():
    context = make_context()

    anchor = replace(
        context.synthetic_anchor.anchor,
        race_lap=4,
    )

    synthetic = replace(
        context.synthetic_anchor,
        anchor=anchor,
    )

    with pytest.raises(ValueError):
        replace(
            context,
            synthetic_anchor=synthetic,
        )


def test_context_rejects_physical_age_mismatch():
    context = make_context()

    synthetic = replace(
        context.synthetic_anchor,
        age=normalize_fitted_anchor_age(1),
    )

    with pytest.raises(ValueError):
        replace(
            context,
            synthetic_anchor=synthetic,
        )


def test_actual_zero_age_optimizer_execution():
    context = make_context()
    bridge = make_bridge()

    optimizer = bridge.optimizer(context)

    result = optimizer.optimize(
        context.snapshot.race_state,
        context.snapshot.inventory,
    )

    assert result.search_complete
    assert result.generated_candidates > 0
    assert result.evaluated_candidates > 0
    assert result.best_strategy is not None


def test_actual_used_tyre_optimizer_execution():
    context = make_context(completed_laps=3)

    result = (
        make_bridge()
        .optimizer(context)
        .optimize(
            context.snapshot.race_state,
            context.snapshot.inventory,
        )
    )

    assert result.search_complete
    assert result.evaluated_candidates > 0
    assert result.best_strategy is not None


def test_zero_age_optimizer_preserves_snapshot():
    context = make_context()
    before = context.snapshot.fingerprint()

    make_bridge().optimizer(context).optimize(
        context.snapshot.race_state,
        context.snapshot.inventory,
    )

    assert context.snapshot.fingerprint() == before
    assert context.physical_age_laps == 0


def test_zero_age_optimizer_reproducibility():
    context = make_context()
    bridge = make_bridge()

    first = bridge.optimizer(context).optimize(
        context.snapshot.race_state,
        context.snapshot.inventory,
    )

    second = bridge.optimizer(context).optimize(
        context.snapshot.race_state,
        context.snapshot.inventory,
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_context_fingerprint_reproducibility():
    first = make_context()
    second = make_context()

    assert first.fingerprint() == second.fingerprint()


def test_bridge_context_fingerprint_reproducibility():
    context = make_context()
    bridge = make_bridge()

    first = bridge.context_fingerprint(context)
    second = bridge.context_fingerprint(context)

    assert len(first) == 64
    assert first == second


def test_bridge_distinguishes_physical_age():
    bridge = make_bridge()

    fresh = make_context(completed_laps=5)

    used = make_context(completed_laps=6)

    assert fresh.reference_age_laps == used.reference_age_laps

    assert bridge.context_fingerprint(fresh) != bridge.context_fingerprint(used)


def test_synthetic_forecast_deployment_boundary():
    context = make_context()
    bridge = make_bridge()

    assert not context.observed_anchor
    assert not context.deployment_authorized
    assert not bridge.deployment_authorized

    result = bridge.optimizer(context).optimize(
        context.snapshot.race_state,
        context.snapshot.inventory,
    )

    assert not result.deployment_authorized
