"""Verify explicit synthetic-anchor authorization and strict default behavior."""

import pytest
import test_race_synthetic_optimizer_bridge as fixtures

from f1_rsai.modeling.pit_lap_pace import PitLapPaceEngine
from f1_rsai.modeling.pit_race_time import PitRaceTimeEvaluator
from f1_rsai.modeling.pit_race_time_contract import PitRaceTimeError
from f1_rsai.modeling.pit_strategy_optimizer import PitStrategyOptimizer


def make_optimizer(context, *, synthetic_age=None):
    bridge = fixtures.make_bridge()
    factory = bridge.factory

    pace = PitLapPaceEngine(
        factory.inference,
        context.synthetic_anchor.anchor,
        context.snapshot.race_state.current_tyre.compound,
        configuration=factory.pace_configuration,
        early_age_policy=factory.early_age_policy,
        offsets=factory.offsets,
    )

    evaluator = PitRaceTimeEvaluator(
        pace,
        factory.pit_loss,
        constraints=factory.constraints,
        synthetic_anchor_physical_age_laps=synthetic_age,
    )

    return PitStrategyOptimizer(
        evaluator,
        factory.optimization_configuration,
    )


def optimize(optimizer, context):
    return optimizer.optimize(
        context.snapshot.race_state,
        context.snapshot.inventory,
    )


def test_default_evaluator_rejects_zero_age_mismatch():
    context = fixtures.make_context()

    optimizer = make_optimizer(context)

    with pytest.raises(
        PitRaceTimeError,
        match="Strategy anchor tyre age mismatch",
    ):
        optimize(optimizer, context)


def test_explicit_synthetic_authorization_accepts_zero_age():
    context = fixtures.make_context()

    optimizer = make_optimizer(
        context,
        synthetic_age=0,
    )

    result = optimize(optimizer, context)

    assert result.search_complete
    assert result.best_strategy is not None
    assert result.evaluated_candidates > 0


def test_incorrect_synthetic_authorization_is_rejected():
    context = fixtures.make_context()

    optimizer = make_optimizer(
        context,
        synthetic_age=2,
    )

    with pytest.raises(
        PitRaceTimeError,
        match="Strategy anchor tyre age mismatch",
    ):
        optimize(optimizer, context)


def test_default_evaluator_preserves_used_tyre_support():
    context = fixtures.make_context(completed_laps=3)

    optimizer = make_optimizer(context)

    result = optimize(optimizer, context)

    assert result.search_complete
    assert result.best_strategy is not None


@pytest.mark.parametrize(
    "age",
    [
        -1,
        -10,
        0.5,
        True,
        "0",
    ],
)
def test_invalid_synthetic_authorization(age):
    context = fixtures.make_context()

    with pytest.raises(
        PitRaceTimeError,
        match="Invalid synthetic anchor physical age",
    ):
        make_optimizer(
            context,
            synthetic_age=age,
        )


def test_synthetic_evaluation_preserves_physical_state():
    context = fixtures.make_context()

    before = context.snapshot.fingerprint()

    result = optimize(
        make_optimizer(
            context,
            synthetic_age=0,
        ),
        context,
    )

    assert result.best_strategy is not None
    assert context.snapshot.fingerprint() == before
    assert context.snapshot.race_state.current_tyre.age_laps == 0


def test_synthetic_bridge_matches_explicit_evaluator():
    context = fixtures.make_context()

    explicit = optimize(
        make_optimizer(
            context,
            synthetic_age=0,
        ),
        context,
    )

    bridged = optimize(
        fixtures.make_bridge().optimizer(context),
        context,
    )

    assert explicit == bridged
    assert explicit.fingerprint() == bridged.fingerprint()
