"""Verify exhaustive risk-adjusted pit strategy optimization."""

from dataclasses import replace

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_risk_optimizer import (
    PitRiskCandidate,
    PitRiskOptimizationBudgetError,
    PitRiskOptimizationError,
    PitRiskOptimizer,
    PitRiskSearchConfig,
    expected_ranking_key,
    nominal_ranking_key,
    risk_ranking_key,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitProbabilityEvidence,
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_integration import (
    PitUncertaintyEvaluator,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioFactors,
    PitScenarioGenerator,
    PitScenarioSet,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)

source_hierarchy = race_time_fixtures.hierarchy


@pytest.fixture
def hierarchy(request):
    return request.getfixturevalue("source_hierarchy")


def make_optimizer(hierarchy, **changes):
    configuration = PitOptimizationConfig(
        minimum_stops=0,
        maximum_stops=1,
        minimum_pit_lap=21,
        maximum_pit_lap=25,
        top_k=3,
    )

    return PitStrategyOptimizer(
        race_time_fixtures.make_evaluator(hierarchy),
        replace(configuration, **changes),
    )


def make_scenarios():
    return PitScenarioSet(
        scenarios=(
            PitJointScenario(
                PitScenarioProbability("nominal", 0.5),
                PitScenarioFactors(),
            ),
            PitJointScenario(
                PitScenarioProbability("favourable", 0.25),
                PitScenarioFactors(
                    degradation_multiplier=0.75,
                    pit_loss_position=-1.0,
                ),
            ),
            PitJointScenario(
                PitScenarioProbability("adverse", 0.25),
                PitScenarioFactors(
                    degradation_multiplier=1.5,
                    pit_loss_position=1.0,
                ),
            ),
        ),
        evidence=PitProbabilityEvidence.SYNTHETIC,
    )


def make_risk_configuration():
    return PitRiskConfig(
        objective=PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
        confidence_level=0.9,
    )


def optimize(hierarchy, **changes):
    plan = race_time_fixtures.make_plan()

    return PitRiskOptimizer(
        make_optimizer(hierarchy, **changes),
        make_risk_configuration(),
    ).optimize(
        plan.race_state,
        plan.inventory,
        make_scenarios(),
    )


@pytest.fixture
def result(hierarchy):
    return optimize(hierarchy)


def enumerate_candidates(
    optimizer,
    race_state,
    inventory,
    scenario_set,
    risk_configuration,
):
    evaluator = PitUncertaintyEvaluator(risk_configuration)

    candidates = []

    for plan in optimizer.generator.generate(
        race_state,
        inventory,
    ):
        outcome = optimizer.evaluate_candidate(plan)

        if outcome.status != PitCandidateStatus.EVALUATED:
            continue

        assert outcome.result is not None

        baseline = PitUncertaintyBaseline.from_race_time(outcome.result)

        candidates.append(
            PitRiskCandidate(
                plan,
                evaluator.evaluate(
                    baseline,
                    scenario_set,
                ),
            )
        )

    return tuple(candidates)


@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, True],
)
def test_invalid_scenario_budget(value):
    with pytest.raises(TyreDegradationError):
        PitRiskSearchConfig(maximum_scenario_evaluations=value)


def test_search_configuration_fingerprint():
    first = PitRiskSearchConfig(100)
    second = PitRiskSearchConfig(100)
    third = PitRiskSearchConfig(101)

    assert first.fingerprint() == second.fingerprint()
    assert first.fingerprint() != third.fingerprint()


def test_candidate_accounting(result):
    assert result.generated_candidates == (
        result.evaluated_candidates + result.infeasible_candidates + result.model_domain_candidates
    )

    assert result.generated_candidates > 0
    assert result.evaluated_candidates > 0


def test_scenario_accounting(result):
    assert result.scenario_evaluations == (result.evaluated_candidates * 3)


def test_retained_count(result):
    assert len(result.ranked_results) == min(
        result.evaluated_candidates,
        result.configuration.top_k,
    )


def test_complete_search(result):
    assert result.search_complete

    assert result.all_feasible_candidates_scored == (result.model_domain_candidates == 0)


def test_risk_ranking(result):
    assert result.ranked_results == tuple(
        sorted(
            result.ranked_results,
            key=risk_ranking_key,
        )
    )


def test_best_strategy(result):
    assert result.best_strategy is not None
    assert result.best_strategy == result.ranked_results[0]


def test_reference_winners(result):
    assert result.nominal_best is not None
    assert result.expected_best is not None


def test_unique_ranked_strategies(result):
    identifiers = {candidate.plan.fingerprint() for candidate in result.ranked_results}

    assert len(identifiers) == len(result.ranked_results)


def test_common_scenario_set(result):
    for candidate in result.ranked_results:
        assert candidate.uncertainty.scenario_set.fingerprint() == result.scenario_set.fingerprint()

        assert len(candidate.uncertainty.forecasts) == 3


def test_common_risk_configuration(result):
    for candidate in result.ranked_results:
        assert candidate.uncertainty.configuration == result.risk_configuration


def test_candidate_provenance(result):
    for candidate in result.ranked_results:
        assert candidate.plan.fingerprint() == candidate.uncertainty.baseline.strategy_fingerprint


def test_candidate_horizon(result):
    expected = tuple(
        range(
            result.race_state.completed_laps + 1,
            result.race_state.scheduled_laps + 1,
        )
    )

    for candidate in result.ranked_results:
        actual = tuple(lap.race_lap for lap in candidate.uncertainty.baseline.laps)

        assert actual == expected


def test_exhaustive_risk_ranking(hierarchy, result):
    candidates = enumerate_candidates(
        make_optimizer(hierarchy),
        result.race_state,
        result.inventory,
        result.scenario_set,
        result.risk_configuration,
    )

    expected = tuple(
        sorted(
            candidates,
            key=risk_ranking_key,
        )[: result.configuration.top_k]
    )

    assert len(candidates) == result.evaluated_candidates
    assert result.ranked_results == expected


def test_exhaustive_nominal_winner(hierarchy, result):
    candidates = enumerate_candidates(
        make_optimizer(hierarchy),
        result.race_state,
        result.inventory,
        result.scenario_set,
        result.risk_configuration,
    )

    assert result.nominal_best == min(
        candidates,
        key=nominal_ranking_key,
    )


def test_exhaustive_expected_winner(hierarchy, result):
    candidates = enumerate_candidates(
        make_optimizer(hierarchy),
        result.race_state,
        result.inventory,
        result.scenario_set,
        result.risk_configuration,
    )

    assert result.expected_best == min(
        candidates,
        key=expected_ranking_key,
    )


def test_top_k_does_not_change_winner(hierarchy, result):
    reduced = optimize(
        hierarchy,
        top_k=1,
    )

    assert len(reduced.ranked_results) == 1

    assert reduced.best_strategy == result.best_strategy
    assert reduced.nominal_best == result.nominal_best
    assert reduced.expected_best == result.expected_best

    assert reduced.evaluated_candidates == result.evaluated_candidates

    assert reduced.scenario_evaluations == result.scenario_evaluations


def test_nominal_scenario_matches_deterministic(hierarchy):
    optimizer = make_optimizer(hierarchy)

    plan = race_time_fixtures.make_plan()

    deterministic = optimizer.optimize(
        plan.race_state,
        plan.inventory,
    )

    uncertain = PitRiskOptimizer(optimizer).optimize(
        plan.race_state,
        plan.inventory,
        PitScenarioGenerator().generate(()),
    )

    assert deterministic.best_strategy is not None
    assert uncertain.best_strategy is not None

    assert uncertain.best_strategy.plan == deterministic.best_strategy.plan

    assert uncertain.best_strategy.expected_time_seconds == (
        pytest.approx(deterministic.best_strategy.remaining_race_time_seconds)
    )

    assert uncertain.best_strategy.standard_deviation_seconds == 0.0


def test_nominal_scenario_has_no_risk_premium(hierarchy):
    plan = race_time_fixtures.make_plan()

    result = PitRiskOptimizer(
        make_optimizer(hierarchy),
        make_risk_configuration(),
    ).optimize(
        plan.race_state,
        plan.inventory,
        PitScenarioGenerator().generate(()),
    )

    assert not result.risk_changes_nominal_preference
    assert not result.risk_changes_expected_preference
    assert result.expected_time_premium_seconds == 0.0
    assert result.risk_improvement_seconds == 0.0


def test_risk_tradeoff_nonnegative(result):
    assert result.expected_time_premium_seconds is not None
    assert result.risk_improvement_seconds is not None

    assert result.expected_time_premium_seconds >= 0.0
    assert result.risk_improvement_seconds >= 0.0


def test_risk_preference_flags(result):
    assert result.best_strategy is not None
    assert result.nominal_best is not None
    assert result.expected_best is not None

    assert result.risk_changes_nominal_preference == (
        result.best_strategy.plan != result.nominal_best.plan
    )

    assert result.risk_changes_expected_preference == (
        result.best_strategy.plan != result.expected_best.plan
    )


def test_candidate_risk_metrics(result):
    for candidate in result.ranked_results:
        assert (
            candidate.best_case_seconds
            <= candidate.expected_time_seconds
            <= candidate.worst_case_seconds
        )

        assert candidate.standard_deviation_seconds >= 0.0

        assert candidate.risk_score_seconds == pytest.approx(
            candidate.conditional_value_at_risk_seconds
        )


def test_scenario_budget_exceeded(hierarchy):
    plan = race_time_fixtures.make_plan()

    optimizer = PitRiskOptimizer(
        make_optimizer(hierarchy),
        search_configuration=PitRiskSearchConfig(maximum_scenario_evaluations=2),
    )

    with pytest.raises(PitRiskOptimizationBudgetError):
        optimizer.optimize(
            plan.race_state,
            plan.inventory,
            make_scenarios(),
        )


def test_exact_scenario_budget(hierarchy, result):
    optimizer = PitRiskOptimizer(
        make_optimizer(hierarchy),
        result.risk_configuration,
        PitRiskSearchConfig(maximum_scenario_evaluations=(result.scenario_evaluations)),
    )

    exact = optimizer.optimize(
        result.race_state,
        result.inventory,
        result.scenario_set,
    )

    assert exact.scenario_evaluations == result.scenario_evaluations

    assert exact.best_strategy == result.best_strategy


def test_invalid_candidate_accounting(result):
    with pytest.raises(PitRiskOptimizationError):
        replace(
            result,
            generated_candidates=(result.generated_candidates + 1),
        )


def test_invalid_scenario_accounting(result):
    with pytest.raises(PitRiskOptimizationError):
        replace(
            result,
            scenario_evaluations=(result.scenario_evaluations + 1),
        )


def test_invalid_retained_count(result):
    with pytest.raises(PitRiskOptimizationError):
        replace(
            result,
            ranked_results=(),
        )


def test_duplicate_ranked_candidate(result):
    assert len(result.ranked_results) >= 2

    with pytest.raises(PitRiskOptimizationError):
        replace(
            result,
            ranked_results=(
                result.ranked_results[0],
                result.ranked_results[0],
                *result.ranked_results[2:],
            ),
        )


def test_invalid_ranking(result):
    assert len(result.ranked_results) >= 2

    with pytest.raises(PitRiskOptimizationError):
        replace(
            result,
            ranked_results=tuple(reversed(result.ranked_results)),
        )


def test_missing_nominal_winner(result):
    with pytest.raises(PitRiskOptimizationError):
        replace(
            result,
            nominal_best=None,
        )


def test_missing_expected_winner(result):
    with pytest.raises(PitRiskOptimizationError):
        replace(
            result,
            expected_best=None,
        )


def test_mismatched_scenario_set(result):
    with pytest.raises(PitRiskOptimizationError):
        replace(
            result,
            scenario_set=PitScenarioGenerator().generate(()),
        )


def test_mismatched_strategy_fingerprint(result):
    candidate = result.ranked_results[0]

    baseline = replace(
        candidate.uncertainty.baseline,
        strategy_fingerprint="f" * 64,
    )

    uncertainty = PitUncertaintyEvaluator(result.risk_configuration).evaluate(
        baseline,
        result.scenario_set,
    )

    with pytest.raises(PitRiskOptimizationError):
        PitRiskCandidate(
            candidate.plan,
            uncertainty,
        )


def test_deterministic_optimization(hierarchy, result):
    repeated = optimize(hierarchy)

    assert repeated.fingerprint() == result.fingerprint()


def test_scenario_order_independence(hierarchy, result):
    reordered = replace(
        result.scenario_set,
        scenarios=tuple(reversed(result.scenario_set.scenarios)),
    )

    repeated = PitRiskOptimizer(
        make_optimizer(hierarchy),
        result.risk_configuration,
    ).optimize(
        result.race_state,
        result.inventory,
        reordered,
    )

    assert repeated.fingerprint() == result.fingerprint()


def test_empty_result_contract(result):
    empty = replace(
        result,
        generated_candidates=0,
        evaluated_candidates=0,
        infeasible_candidates=0,
        model_domain_candidates=0,
        scenario_evaluations=0,
        ranked_results=(),
        nominal_best=None,
        expected_best=None,
    )

    assert empty.best_strategy is None
    assert empty.expected_time_premium_seconds is None
    assert empty.risk_improvement_seconds is None
    assert not empty.risk_changes_nominal_preference
    assert not empty.risk_changes_expected_preference


def test_deployment_evidence_boundary(result):
    assert not result.deployment_authorized

    assert result.payload()["probabilities_calibrated"] is False

    for candidate in result.ranked_results:
        assert not candidate.deployment_authorized
