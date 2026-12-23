"""Integration tests for snapshot-bound strategy forecasting."""

from dataclasses import replace

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_dynamic_forecast_context import (
    PitDynamicForecastContext,
)
from f1_rsai.modeling.pit_dynamic_forecast_factory import (
    PitDynamicForecastFactory,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateEngine,
    PitDynamicStateError,
    PitObservedUpdate,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_race_time_contract import (
    PitPaceAnchor,
    PitRaceTimeConfig,
)
from f1_rsai.modeling.pit_strategy_constraints import (
    PitStrategyConstraints,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PitTrackCondition,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioFactors,
    PitScenarioSet,
)

DIGEST = "a" * 64


@pytest.fixture
def hierarchy():
    return race_time_fixtures.hierarchy.__wrapped__()


@pytest.fixture
def snapshot():
    plan = race_time_fixtures.make_plan()

    return PitRaceSnapshot(
        plan.race_state,
        plan.inventory,
        1800.0,
    )


@pytest.fixture
def factory(hierarchy):
    return PitDynamicForecastFactory(
        inference=hierarchy,
        pit_loss=race_time_fixtures.make_pit_loss(),
        pace_configuration=PitRaceTimeConfig(),
        constraints=PitStrategyConstraints(
            minimum_distinct_compounds=1,
        ),
        optimization_configuration=PitOptimizationConfig(
            minimum_stops=0,
            maximum_stops=0,
            top_k=1,
        ),
    )


@pytest.fixture
def scenarios():
    return PitScenarioSet(
        (
            PitJointScenario(
                PitScenarioProbability("nominal", 0.8),
                PitScenarioFactors(),
            ),
            PitJointScenario(
                PitScenarioProbability("adverse", 0.2),
                PitScenarioFactors(
                    degradation_multiplier=1.5,
                ),
            ),
        )
    )


def make_context(snapshot, pace=90.0):
    state = snapshot.race_state

    return PitDynamicForecastContext(
        snapshot=snapshot,
        anchor=PitPaceAnchor(
            driver_id=state.driver_id,
            circuit_id=state.circuit_id,
            race_lap=state.completed_laps,
            lap_time_seconds=pace,
            tyre_age_laps=state.current_tyre.age_laps,
        ),
        source_fingerprint=DIGEST,
    )


def advance(snapshot):
    return (
        PitDynamicStateEngine()
        .advance(
            snapshot,
            PitObservedUpdate(
                snapshot.race_state.completed_laps + 1,
                snapshot.elapsed_time_seconds + 90.0,
                PitTrackCondition.GREEN,
            ),
        )
        .after
    )


def test_factory_constructs_optimizer(factory, snapshot):
    context = make_context(snapshot)

    optimizer = factory.optimizer(context)

    result = optimizer.optimize(
        snapshot.race_state,
        snapshot.inventory,
    )

    assert result.best_strategy is not None
    assert result.generated_candidates == 1
    assert result.evaluated_candidates == 1

    assert result.best_strategy.future_laps == (snapshot.race_state.remaining_laps)


def test_factory_constructs_fresh_engines(factory, snapshot):
    context = make_context(snapshot)

    first = factory.optimizer(context)
    second = factory.optimizer(context)

    assert first is not second


def test_anchor_pace_changes_forecast(factory, snapshot):
    first = factory.optimizer(make_context(snapshot, 90.0)).optimize(
        snapshot.race_state,
        snapshot.inventory,
    )

    second = factory.optimizer(make_context(snapshot, 91.0)).optimize(
        snapshot.race_state,
        snapshot.inventory,
    )

    assert first.best_strategy is not None
    assert second.best_strategy is not None

    difference = (
        second.best_strategy.remaining_race_time_seconds
        - first.best_strategy.remaining_race_time_seconds
    )

    assert difference == pytest.approx(snapshot.race_state.remaining_laps)


def test_factory_context_is_deterministic(factory, snapshot):
    context = make_context(snapshot)

    assert factory.context_fingerprint(context) == (factory.context_fingerprint(context))


def test_factory_context_changes_with_pace(factory, snapshot):
    first = make_context(snapshot, 90.0)
    second = make_context(snapshot, 91.0)

    assert factory.context_fingerprint(first) != (factory.context_fingerprint(second))


def test_factory_context_changes_with_configuration(
    factory,
    snapshot,
):
    modified = replace(
        factory,
        pace_configuration=replace(
            factory.pace_configuration,
            fuel_burn_kg_per_lap=2.0,
        ),
    )

    context = make_context(snapshot)

    assert factory.context_fingerprint(context) != (modified.context_fingerprint(context))


def test_deterministic_replanning(factory, snapshot):
    replanner = factory.deterministic(make_context(snapshot))

    decision = replanner.replan(snapshot)

    assert decision.selected is not None

    assert decision.selected.plan.race_state == (snapshot.race_state)

    assert decision.selected.score_seconds > 0.0


def test_risk_aware_replanning(
    factory,
    snapshot,
    scenarios,
):
    replanner = factory.risk_aware(
        make_context(snapshot),
        scenarios,
        risk_configuration=PitRiskConfig(
            objective=PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
            confidence_level=0.8,
        ),
    )

    decision = replanner.replan(snapshot)

    assert decision.selected is not None
    assert decision.selected.score_seconds > 0.0

    assert decision.selected.plan.race_state == (snapshot.race_state)


def test_nominal_risk_matches_deterministic(
    factory,
    snapshot,
):
    context = make_context(snapshot)

    scenarios = PitScenarioSet(
        (
            PitJointScenario(
                PitScenarioProbability("nominal", 1.0),
                PitScenarioFactors(),
            ),
        )
    )

    deterministic = factory.deterministic(context).replan(snapshot)

    risk = factory.risk_aware(
        context,
        scenarios,
    ).replan(snapshot)

    assert deterministic.selected is not None
    assert risk.selected is not None

    assert risk.selected.plan == deterministic.selected.plan

    assert risk.selected.score_seconds == pytest.approx(deterministic.selected.score_seconds)


def test_risk_replanning_is_reproducible(
    factory,
    snapshot,
    scenarios,
):
    context = make_context(snapshot)

    first = factory.risk_aware(
        context,
        scenarios,
    ).replan(snapshot)

    second = factory.risk_aware(
        context,
        scenarios,
    ).replan(snapshot)

    assert first.fingerprint() == second.fingerprint()


def test_updated_boundary_rebuilds_forecast(
    factory,
    snapshot,
):
    updated = advance(snapshot)

    first_context = make_context(snapshot)
    second_context = make_context(updated)

    first = factory.deterministic(first_context).replan(snapshot)

    second = factory.deterministic(second_context).replan(updated)

    assert first.selected is not None
    assert second.selected is not None

    assert second.selected.plan.race_state.completed_laps == (
        first.selected.plan.race_state.completed_laps + 1
    )

    assert second.selected.score_seconds < (first.selected.score_seconds)

    assert first.evaluation_context_fingerprint != (second.evaluation_context_fingerprint)


def test_stale_context_rejected(snapshot):
    updated = advance(snapshot)

    with pytest.raises(PitDynamicStateError):
        replace(
            make_context(snapshot),
            snapshot=updated,
        )


def test_non_green_factory_rejected(factory, snapshot):
    neutralized = replace(
        snapshot,
        race_state=replace(
            snapshot.race_state,
            track_condition=PitTrackCondition.SAFETY_CAR,
        ),
    )

    with pytest.raises(PitDynamicStateError):
        factory.optimizer(make_context(neutralized))


def test_updated_plan_forecast_horizon(factory, snapshot):
    updated = advance(snapshot)

    optimizer = factory.optimizer(make_context(updated))

    plan = PitStrategyPlan(
        updated.race_state,
        updated.inventory,
    )

    outcome = optimizer.evaluate_candidate(plan)

    assert outcome.result is not None

    assert tuple(lap.race_lap for lap in outcome.result.laps) == tuple(
        range(
            updated.race_state.completed_laps + 1,
            updated.race_state.scheduled_laps + 1,
        )
    )


def test_deterministic_replanner_rejects_stale_snapshot(factory, snapshot):
    replanner = factory.deterministic(make_context(snapshot))
    updated = advance(snapshot)
    with pytest.raises(PitDynamicStateError, match="stale snapshot"):
        replanner.replan(updated)
