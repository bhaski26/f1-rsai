"""Verify exhaustive shared-environment strategy optimization."""

from dataclasses import replace

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_integrated_scenario_optimizer import (
    PitIntegratedCandidate,
    PitIntegratedScenarioBudgetError,
    PitIntegratedScenarioError,
    PitIntegratedScenarioOptimizer,
    PitScenarioEnvironment,
    PitScenarioOutcome,
    PitScenarioOutcomeStatus,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_scenario_adapters import (
    PitForecastBinding,
    PitScenarioForecastRouter,
    environment_fingerprint,
    green_forecast,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustScenario,
)

source_hierarchy = race_time_fixtures.hierarchy


@pytest.fixture
def hierarchy(request):
    return request.getfixturevalue("source_hierarchy")


def make_configuration():
    return PitOptimizationConfig(
        minimum_stops=0,
        maximum_stops=1,
        minimum_pit_lap=21,
        maximum_pit_lap=23,
        top_k=1,
    )


def make_environments():
    return (
        PitScenarioEnvironment(
            PitRobustScenario("normal", 0.8),
            "a" * 64,
        ),
        PitScenarioEnvironment(
            PitRobustScenario("adverse", 0.2),
            "b" * 64,
        ),
    )


def synthetic_evaluator(plan, environment):
    scenario_id = environment.scenario.scenario_id

    if plan.future_pit_stops:
        time = 90.0 if scenario_id == "normal" else 150.0
    else:
        time = 110.0

    return PitScenarioOutcome(
        scenario_id,
        plan.fingerprint(),
        PitScenarioOutcomeStatus.EVALUATED,
        remaining_time_seconds=time,
        forecast_fingerprint=environment.environment_fingerprint,
    )


def optimize(
    evaluator=synthetic_evaluator,
    *,
    environments=None,
    maximum_scenario_evaluations=1000,
):
    plan = race_time_fixtures.make_plan()

    return PitIntegratedScenarioOptimizer(
        make_configuration(),
        evaluator,
        maximum_scenario_evaluations=maximum_scenario_evaluations,
    ).optimize(
        plan.race_state,
        plan.inventory,
        (make_environments() if environments is None else environments),
    )


@pytest.fixture
def result():
    return optimize()


def test_exhaustive_candidate_count(result):
    assert result.generated_candidates == 10
    assert result.scenario_evaluations == 20
    assert result.robustly_feasible_candidates == 10


def test_all_candidates_retained(result):
    assert len(result.candidates) == 10
    assert result.configuration.top_k == 1


def test_expected_strategy(result):
    assert result.expected_best_plan is not None
    assert result.expected_best_plan.future_pit_stops == 1


def test_minimax_strategy(result):
    assert result.minimax_best_plan is not None
    assert result.minimax_best_plan.future_pit_stops == 0


def test_minimax_regret_strategy(result):
    assert result.minimax_regret_best_plan is not None
    assert result.minimax_regret_best_plan.future_pit_stops == 0


def test_common_scenario_coverage(result):
    for candidate in result.candidates:
        assert {outcome.scenario_id for outcome in candidate.outcomes} == {"normal", "adverse"}


def test_no_failure_counts(result):
    assert result.infeasible_candidates == 0
    assert result.model_domain_candidates == 0
    assert result.rejected_candidates == 0


def test_complete_robustness_matrix(result):
    assert result.matrix is not None
    assert len(result.matrix.strategies) == 10


def test_integrated_expected_value_of_information(result):
    assert result.robustness is not None

    assert result.robustness.expected_value_of_perfect_information_seconds == pytest.approx(8.0)


def test_exact_budget(result):
    exact = optimize(maximum_scenario_evaluations=20)

    assert exact.fingerprint() != result.fingerprint()
    assert exact.expected_best_plan == result.expected_best_plan


def test_budget_exceeded():
    with pytest.raises(PitIntegratedScenarioBudgetError):
        optimize(maximum_scenario_evaluations=19)


def test_environment_order_independence(result):
    reordered = optimize(environments=tuple(reversed(make_environments())))

    assert reordered.fingerprint() == result.fingerprint()


def test_deterministic_result(result):
    assert optimize().fingerprint() == result.fingerprint()


def test_infeasible_environment_excludes_strategy():
    def evaluator(plan, environment):
        if plan.future_pit_stops and environment.scenario.scenario_id == "adverse":
            return PitScenarioOutcome(
                environment.scenario.scenario_id,
                plan.fingerprint(),
                PitScenarioOutcomeStatus.INFEASIBLE,
                reason="Pit lane closed.",
            )

        return synthetic_evaluator(
            plan,
            environment,
        )

    result = optimize(evaluator)

    assert result.generated_candidates == 10
    assert result.scenario_evaluations == 20
    assert result.robustly_feasible_candidates == 1
    assert result.infeasible_candidates == 9
    assert result.rejected_candidates == 9

    assert result.expected_best_plan is not None
    assert result.expected_best_plan.future_pit_stops == 0


def test_model_domain_exclusion():
    def evaluator(plan, environment):
        if plan.future_pit_stops:
            return PitScenarioOutcome(
                environment.scenario.scenario_id,
                plan.fingerprint(),
                PitScenarioOutcomeStatus.MODEL_DOMAIN,
                reason="Unsupported tyre age.",
            )

        return synthetic_evaluator(
            plan,
            environment,
        )

    result = optimize(evaluator)

    assert result.model_domain_candidates == 9
    assert result.robustly_feasible_candidates == 1
    assert not result.all_candidates_have_known_domain


def test_overlapping_failure_categories():
    def evaluator(plan, environment):
        if not plan.future_pit_stops:
            return synthetic_evaluator(
                plan,
                environment,
            )

        status = (
            PitScenarioOutcomeStatus.INFEASIBLE
            if environment.scenario.scenario_id == "normal"
            else PitScenarioOutcomeStatus.MODEL_DOMAIN
        )

        return PitScenarioOutcome(
            environment.scenario.scenario_id,
            plan.fingerprint(),
            status,
            reason="Unavailable scenario forecast.",
        )

    result = optimize(evaluator)

    assert result.infeasible_candidates == 9
    assert result.model_domain_candidates == 9
    assert result.rejected_candidates == 9


def test_no_robustly_feasible_strategy():
    def evaluator(plan, environment):
        return PitScenarioOutcome(
            environment.scenario.scenario_id,
            plan.fingerprint(),
            PitScenarioOutcomeStatus.INFEASIBLE,
            reason="Unavailable strategy.",
        )

    result = optimize(evaluator)

    assert result.matrix is None
    assert result.robustness is None
    assert result.expected_best_plan is None
    assert result.minimax_best_plan is None
    assert result.minimax_regret_best_plan is None


def test_partial_candidate_cannot_be_scored(result):
    candidate = result.candidates[0]

    rejected = replace(
        candidate.outcomes[0],
        status=PitScenarioOutcomeStatus.INFEASIBLE,
        remaining_time_seconds=None,
        forecast_fingerprint=None,
        reason="Unavailable scenario.",
    )

    partial = PitIntegratedCandidate(
        candidate.plan,
        (
            rejected,
            candidate.outcomes[1],
        ),
    )

    with pytest.raises(PitIntegratedScenarioError):
        partial.as_robust_strategy()


def test_wrong_scenario_rejected():
    def evaluator(plan, environment):
        return replace(
            synthetic_evaluator(plan, environment),
            scenario_id="wrong",
        )

    with pytest.raises(PitIntegratedScenarioError):
        optimize(evaluator)


def test_wrong_strategy_rejected():
    def evaluator(plan, environment):
        return replace(
            synthetic_evaluator(plan, environment),
            strategy_fingerprint="f" * 64,
        )

    with pytest.raises(PitIntegratedScenarioError):
        optimize(evaluator)


def test_invalid_evaluator_result():
    def evaluator(plan, environment):
        return None

    with pytest.raises(PitIntegratedScenarioError):
        optimize(evaluator)


def test_duplicate_environment():
    environment = make_environments()[0]

    with pytest.raises(PitIntegratedScenarioError):
        optimize(
            environments=(
                environment,
                environment,
            )
        )


def test_invalid_environment_probability_sum():
    with pytest.raises(PitIntegratedScenarioError):
        optimize(environments=(make_environments()[0],))


def test_empty_environments():
    with pytest.raises(PitIntegratedScenarioError):
        optimize(environments=())


def test_duplicate_candidate_rejected(result):
    with pytest.raises(PitIntegratedScenarioError):
        replace(
            result,
            candidates=(
                result.candidates[0],
                result.candidates[0],
            ),
        )


def test_missing_candidate_scenario_rejected(result):
    candidate = replace(
        result.candidates[0],
        outcomes=(result.candidates[0].outcomes[0],),
    )

    with pytest.raises(PitIntegratedScenarioError):
        replace(
            result,
            candidates=(candidate,),
        )


def test_missing_evaluated_time():
    with pytest.raises(PitIntegratedScenarioError):
        PitScenarioOutcome(
            "normal",
            "a" * 64,
            PitScenarioOutcomeStatus.EVALUATED,
            forecast_fingerprint="b" * 64,
        )


def test_rejection_requires_reason():
    with pytest.raises(PitIntegratedScenarioError):
        PitScenarioOutcome(
            "normal",
            "a" * 64,
            PitScenarioOutcomeStatus.INFEASIBLE,
        )


def test_rejection_cannot_contain_time():
    with pytest.raises(PitIntegratedScenarioError):
        PitScenarioOutcome(
            "normal",
            "a" * 64,
            PitScenarioOutcomeStatus.INFEASIBLE,
            remaining_time_seconds=100.0,
            reason="Unavailable.",
        )


def test_environment_fingerprint():
    first = environment_fingerprint(
        forecast_kind="green",
        source_fingerprints=("a" * 64,),
    )

    second = environment_fingerprint(
        forecast_kind="green",
        source_fingerprints=("a" * 64,),
        prohibited_pit_laps=(21,),
    )

    assert first != second


def test_real_green_forecast_adapter(hierarchy):
    optimizer = PitStrategyOptimizer(
        race_time_fixtures.make_evaluator(hierarchy),
        make_configuration(),
    )

    plan = race_time_fixtures.make_plan()

    adapted = green_forecast(optimizer)(plan)

    direct = optimizer.evaluator.evaluate(plan)

    assert adapted.remaining_time_seconds == pytest.approx(direct.remaining_race_time_seconds)

    assert adapted.forecast_fingerprint == direct.fingerprint()


def test_real_integrated_green_optimization(hierarchy):
    configuration = make_configuration()

    optimizer = PitStrategyOptimizer(
        race_time_fixtures.make_evaluator(hierarchy),
        configuration,
    )

    environment = PitScenarioEnvironment(
        PitRobustScenario("green", 1.0),
        "a" * 64,
    )

    router = PitScenarioForecastRouter(
        optimizer,
        (
            PitForecastBinding(
                environment,
                green_forecast(optimizer),
            ),
        ),
    )

    plan = race_time_fixtures.make_plan()

    integrated = PitIntegratedScenarioOptimizer(
        configuration,
        router,
    ).optimize(
        plan.race_state,
        plan.inventory,
        (environment,),
    )

    deterministic = optimizer.optimize(
        plan.race_state,
        plan.inventory,
    )

    assert deterministic.best_strategy is not None
    assert integrated.expected_best_plan is not None
    assert integrated.robustness is not None

    assert integrated.robustness.expected_best.expected_time_seconds == pytest.approx(
        deterministic.best_strategy.remaining_race_time_seconds
    )

    assert integrated.robustly_feasible_candidates == deterministic.evaluated_candidates


def test_real_router_pit_closure(hierarchy):
    configuration = make_configuration()

    optimizer = PitStrategyOptimizer(
        race_time_fixtures.make_evaluator(hierarchy),
        configuration,
    )

    environment = PitScenarioEnvironment(
        PitRobustScenario("closed", 1.0),
        "a" * 64,
    )

    router = PitScenarioForecastRouter(
        optimizer,
        (
            PitForecastBinding(
                environment,
                green_forecast(optimizer),
                prohibited_pit_laps=(21, 22, 23),
            ),
        ),
    )

    plan = race_time_fixtures.make_plan()

    result = PitIntegratedScenarioOptimizer(
        configuration,
        router,
    ).optimize(
        plan.race_state,
        plan.inventory,
        (environment,),
    )

    assert result.robustly_feasible_candidates == 1
    assert result.infeasible_candidates == 9

    assert result.expected_best_plan is not None
    assert result.expected_best_plan.future_pit_stops == 0


def test_deployment_evidence_boundary(result):
    assert not result.deployment_authorized
    assert result.payload()["probabilities_calibrated"] is False
