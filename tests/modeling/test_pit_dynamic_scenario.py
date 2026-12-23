"""Verify dynamic replanning across discrete race environments."""

from dataclasses import replace

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_dynamic_replanning import (
    PitReplanningStatus,
)
from f1_rsai.modeling.pit_dynamic_scenario import (
    PitDynamicScenarioAdapter,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateEngine,
    PitDynamicStateError,
    PitObservedUpdate,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_integrated_scenario_optimizer import (
    PitScenarioEnvironment,
    PitScenarioOutcome,
    PitScenarioOutcomeStatus,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PitTrackCondition,
    PlannedPitStop,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustScenario,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
    PitRiskObjective,
)

DIGEST = "a" * 64


@pytest.fixture
def snapshot():
    plan = race_time_fixtures.make_plan()

    return PitRaceSnapshot(
        plan.race_state,
        plan.inventory,
        1800.0,
    )


@pytest.fixture
def environments():
    return (
        PitScenarioEnvironment(
            PitRobustScenario("normal", 0.9),
            "b" * 64,
        ),
        PitScenarioEnvironment(
            PitRobustScenario("adverse", 0.1),
            "c" * 64,
        ),
    )


def synthetic_evaluator(plan, environment):
    if plan.future_pit_stops == 0:
        seconds = 950.0 if environment.scenario.scenario_id == "adverse" else 900.0
    else:
        seconds = 910.0

    return PitScenarioOutcome(
        scenario_id=environment.scenario.scenario_id,
        strategy_fingerprint=plan.fingerprint(),
        status=PitScenarioOutcomeStatus.EVALUATED,
        remaining_time_seconds=seconds,
        forecast_fingerprint=DIGEST,
    )


def make_adapter(
    snapshot,
    environments,
    objective=PitRiskObjective.EXPECTED_TIME,
    evaluator=synthetic_evaluator,
):
    return PitDynamicScenarioAdapter(
        snapshot,
        PitOptimizationConfig(
            minimum_stops=0,
            maximum_stops=1,
            minimum_pit_lap=21,
            maximum_pit_lap=23,
            top_k=1,
        ),
        environments,
        evaluator,
        DIGEST,
        risk_configuration=PitRiskConfig(
            objective=objective,
            confidence_level=0.9,
        ),
    )


def test_expected_time_selection(
    snapshot,
    environments,
):
    adapter = make_adapter(
        snapshot,
        environments,
    )

    best = adapter.best(snapshot)

    assert best is not None
    assert best.plan.future_pit_stops == 0
    assert best.score_seconds == pytest.approx(905.0)


def test_tail_risk_selection(
    snapshot,
    environments,
):
    adapter = make_adapter(
        snapshot,
        environments,
        PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
    )

    best = adapter.best(snapshot)

    assert best is not None
    assert best.plan.future_pit_stops == 1
    assert best.score_seconds == pytest.approx(910.0)


def test_worst_case_selection(
    snapshot,
    environments,
):
    adapter = make_adapter(
        snapshot,
        environments,
        PitRiskObjective.WORST_CASE,
    )

    best = adapter.best(snapshot)

    assert best is not None
    assert best.plan.future_pit_stops == 1
    assert best.score_seconds == pytest.approx(910.0)


def test_incumbent_score_matches_search(
    snapshot,
    environments,
):
    adapter = make_adapter(
        snapshot,
        environments,
    )

    best = adapter.best(snapshot)

    assert best is not None

    incumbent = adapter.evaluate(best.plan)

    assert incumbent is not None
    assert incumbent.score_seconds == best.score_seconds
    assert incumbent.fingerprint() == best.fingerprint()


def test_risk_aware_strategy_change(
    snapshot,
    environments,
):
    adapter = make_adapter(
        snapshot,
        environments,
        PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
    )

    continuation = PitStrategyPlan(
        snapshot.race_state,
        snapshot.inventory,
    )

    decision = adapter.replanner().replan(
        snapshot,
        continuation=continuation,
    )

    assert decision.status == PitReplanningStatus.IMPROVED
    assert decision.selected is not None
    assert decision.selected.plan.future_pit_stops == 1

    assert decision.realized_score_improvement_seconds == pytest.approx(40.0)


def test_scenario_rejection_forces_replacement(
    snapshot,
    environments,
):
    def evaluator(plan, environment):
        if plan.future_pit_stops > 0 and environment.scenario.scenario_id == "adverse":
            return PitScenarioOutcome(
                scenario_id=environment.scenario.scenario_id,
                strategy_fingerprint=plan.fingerprint(),
                status=PitScenarioOutcomeStatus.INFEASIBLE,
                reason="Pit lane closed.",
            )

        return synthetic_evaluator(
            plan,
            environment,
        )

    adapter = make_adapter(
        snapshot,
        environments,
        evaluator=evaluator,
    )

    continuation = PitStrategyPlan(
        snapshot.race_state,
        snapshot.inventory,
        (PlannedPitStop(21, "H02"),),
    )

    decision = adapter.replanner().replan(
        snapshot,
        continuation=continuation,
    )

    assert decision.status == PitReplanningStatus.FORCED
    assert decision.selected is not None
    assert decision.selected.plan.future_pit_stops == 0


def test_no_robust_strategy(
    snapshot,
    environments,
):
    def evaluator(plan, environment):
        return PitScenarioOutcome(
            scenario_id=environment.scenario.scenario_id,
            strategy_fingerprint=plan.fingerprint(),
            status=PitScenarioOutcomeStatus.MODEL_DOMAIN,
            reason="Forecast domain unavailable.",
        )

    adapter = make_adapter(
        snapshot,
        environments,
        evaluator=evaluator,
    )

    decision = adapter.replanner().replan(snapshot)

    assert decision.selected is None

    assert decision.status == PitReplanningStatus.NO_FEASIBLE_STRATEGY


def test_stale_snapshot_rejected(
    snapshot,
    environments,
):
    adapter = make_adapter(
        snapshot,
        environments,
    )

    updated = (
        PitDynamicStateEngine()
        .advance(
            snapshot,
            PitObservedUpdate(
                21,
                1890.0,
                PitTrackCondition.GREEN,
            ),
        )
        .after
    )

    with pytest.raises(PitDynamicStateError):
        adapter.best(updated)


def test_wrong_outcome_identity_rejected(
    snapshot,
    environments,
):
    def evaluator(plan, environment):
        return replace(
            synthetic_evaluator(plan, environment),
            strategy_fingerprint="f" * 64,
        )

    adapter = make_adapter(
        snapshot,
        environments,
        evaluator=evaluator,
    )

    with pytest.raises(PitDynamicStateError):
        adapter.evaluate(
            PitStrategyPlan(
                snapshot.race_state,
                snapshot.inventory,
            )
        )


def test_context_changes_with_environment(
    snapshot,
    environments,
):
    modified = (
        replace(
            environments[0],
            environment_fingerprint="f" * 64,
        ),
        environments[1],
    )

    first = make_adapter(
        snapshot,
        environments,
    )

    second = make_adapter(
        snapshot,
        modified,
    )

    assert first.evaluation_context_fingerprint != second.evaluation_context_fingerprint


def test_environment_order_independence(
    snapshot,
    environments,
):
    first = make_adapter(
        snapshot,
        environments,
    )

    second = make_adapter(
        snapshot,
        tuple(reversed(environments)),
    )

    assert first.evaluation_context_fingerprint == second.evaluation_context_fingerprint

    assert (
        first.replanner().replan(snapshot).fingerprint()
        == second.replanner().replan(snapshot).fingerprint()
    )


def test_deployment_boundary(
    snapshot,
    environments,
):
    decision = (
        make_adapter(
            snapshot,
            environments,
        )
        .replanner()
        .replan(snapshot)
    )

    assert not decision.deployment_authorized
