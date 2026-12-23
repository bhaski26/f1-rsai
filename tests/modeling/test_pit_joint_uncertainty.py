"""Verify conditional probability expansion and forecast integration."""

from dataclasses import replace
from math import fsum

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_integrated_scenario_optimizer import (
    PitIntegratedScenarioError,
    PitIntegratedScenarioOptimizer,
    PitScenarioEnvironment,
)
from f1_rsai.modeling.pit_joint_uncertainty import (
    PitConditionalEnvironment,
    PitJointEnvironment,
    PitJointEnvironmentSet,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_scenario_adapters import (
    PitScenarioForecastRouter,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustScenario,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertainLap,
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioFactors,
    PitScenarioSet,
)


@pytest.fixture
def hierarchy():
    return race_time_fixtures.hierarchy.__wrapped__()


def make_scenarios(adverse_probability):
    return PitScenarioSet(
        scenarios=(
            PitJointScenario(
                PitScenarioProbability(
                    "nominal",
                    1.0 - adverse_probability,
                ),
                PitScenarioFactors(),
            ),
            PitJointScenario(
                PitScenarioProbability(
                    "adverse",
                    adverse_probability,
                ),
                PitScenarioFactors(additional_lap_seconds=5.0),
            ),
        )
    )


def make_baseline(plan, time=90.0):
    return PitUncertaintyBaseline(
        strategy_fingerprint=plan.fingerprint(),
        forecast_fingerprint="a" * 64,
        laps=(
            PitUncertainLap(
                race_lap=21,
                driving_time_seconds=time,
                degradation_change_seconds=0.0,
                compound_change_seconds=0.0,
                fuel_change_seconds=0.0,
                track_change_seconds=0.0,
            ),
        ),
        source_kind="explicit_components",
    )


def make_parents():
    return (
        PitConditionalEnvironment(
            environment=PitScenarioEnvironment(
                PitRobustScenario("green", 0.8),
                "a" * 64,
            ),
            scenario_set=make_scenarios(0.1),
            baseline=make_baseline,
        ),
        PitConditionalEnvironment(
            environment=PitScenarioEnvironment(
                PitRobustScenario("neutralized", 0.2),
                "b" * 64,
            ),
            scenario_set=make_scenarios(0.5),
            baseline=lambda plan: make_baseline(
                plan,
                time=120.0,
            ),
            prohibited_pit_laps=(21,),
        ),
    )


@pytest.fixture
def joint():
    return PitJointEnvironmentSet(make_parents())


def test_scenario_count(joint):
    assert joint.scenario_count == 4
    assert len(joint.environments) == 4
    assert len(joint.bindings) == 4


def test_probability_conservation(joint):
    assert fsum(item.probability for item in joint.joint_environments) == pytest.approx(1.0)


def test_conditional_probabilities(joint):
    probabilities = {
        (
            item.parent.environment.scenario.scenario_id,
            item.scenario.scenario_id,
        ): item.probability
        for item in joint.joint_environments
    }

    assert probabilities == pytest.approx(
        {
            ("green", "nominal"): 0.72,
            ("green", "adverse"): 0.08,
            ("neutralized", "nominal"): 0.10,
            ("neutralized", "adverse"): 0.10,
        }
    )


def test_unique_joint_identifiers(joint):
    assert len({item.scenario_id for item in joint.joint_environments}) == 4


def test_joint_expected_time(joint):
    plan = race_time_fixtures.make_plan()

    expected = fsum(
        item.probability
        * _complete_synthetic_joint_horizon(item, plan).forecast(plan).remaining_time_seconds
        for item in joint.joint_environments
    )

    assert expected == pytest.approx(96.9)


def test_joint_forecast_values(joint):
    plan = race_time_fixtures.make_plan()

    times = {
        (
            item.parent.environment.scenario.scenario_id,
            item.scenario.scenario_id,
        ): _complete_synthetic_joint_horizon(item, plan)
        .forecast(plan)
        .remaining_time_seconds
        for item in joint.joint_environments
    }

    assert times == {
        ("green", "nominal"): 90.0,
        ("green", "adverse"): 95.0,
        ("neutralized", "nominal"): 120.0,
        ("neutralized", "adverse"): 125.0,
    }


def test_pit_closure_propagation(joint):
    for item in joint.joint_environments:
        assert item.binding().prohibited_pit_laps == item.parent.prohibited_pit_laps


def test_environment_identity(joint):
    for item in joint.joint_environments:
        assert item.environment.environment_fingerprint == item.fingerprint()


def test_deterministic_fingerprint(joint):
    assert PitJointEnvironmentSet(make_parents()).fingerprint() == joint.fingerprint()


def test_parent_order_independence(joint):
    reordered = PitJointEnvironmentSet(tuple(reversed(joint.parents)))

    assert reordered.fingerprint() == joint.fingerprint()


def test_exact_scenario_budget():
    result = PitJointEnvironmentSet(
        make_parents(),
        maximum_joint_scenarios=4,
    )

    assert result.scenario_count == 4


def test_scenario_budget_exceeded():
    with pytest.raises(PitIntegratedScenarioError):
        PitJointEnvironmentSet(
            make_parents(),
            maximum_joint_scenarios=3,
        )


def test_empty_parents():
    with pytest.raises(PitIntegratedScenarioError):
        PitJointEnvironmentSet(())


def test_duplicate_parents():
    parent = make_parents()[0]

    with pytest.raises(PitIntegratedScenarioError):
        PitJointEnvironmentSet((parent, parent))


def test_invalid_parent_probability_sum():
    with pytest.raises(PitIntegratedScenarioError):
        PitJointEnvironmentSet((make_parents()[0],))


def test_wrong_conditional_scenario():
    parent = make_parents()[0]

    altered = PitJointScenario(
        PitScenarioProbability("nominal", 0.9),
        PitScenarioFactors(additional_lap_seconds=10.0),
    )

    with pytest.raises(PitIntegratedScenarioError):
        PitJointEnvironment(parent, altered)


def test_wrong_baseline_strategy():
    plan = race_time_fixtures.make_plan()

    def wrong_baseline(candidate):
        return replace(
            make_baseline(candidate),
            strategy_fingerprint="f" * 64,
        )

    parent = replace(
        make_parents()[0],
        baseline=wrong_baseline,
    )

    environment = PitJointEnvironment(
        parent,
        parent.scenario_set.scenarios[0],
    )

    with pytest.raises(PitIntegratedScenarioError):
        environment.forecast(plan)


def test_real_race_time_joint_optimization(hierarchy):
    configuration = PitOptimizationConfig(
        minimum_stops=0,
        maximum_stops=1,
        minimum_pit_lap=21,
        maximum_pit_lap=22,
        top_k=1,
    )

    optimizer = PitStrategyOptimizer(
        race_time_fixtures.make_evaluator(hierarchy),
        configuration,
    )

    def baseline(plan):
        return PitUncertaintyBaseline.from_race_time(optimizer.evaluator.evaluate(plan))

    parents = tuple(replace(parent, baseline=baseline) for parent in make_parents())

    joint = PitJointEnvironmentSet(parents)

    router = PitScenarioForecastRouter(
        optimizer,
        joint.bindings,
    )

    plan = race_time_fixtures.make_plan()

    result = PitIntegratedScenarioOptimizer(
        configuration,
        router,
    ).optimize(
        plan.race_state,
        plan.inventory,
        joint.environments,
    )

    assert result.generated_candidates == 7
    assert result.scenario_evaluations == 28
    assert result.robustly_feasible_candidates == 3
    assert result.rejected_candidates == 4
    assert result.model_domain_candidates == 2
    assert not result.all_candidates_have_known_domain
    assert (
        result.generated_candidates
        == result.robustly_feasible_candidates + result.rejected_candidates
    )
    assert result.infeasible_candidates == 3
    assert result.expected_best_plan is not None
    assert result.robustness is not None

    for candidate in result.candidates:
        assert len(candidate.outcomes) == 4

        if any(stop.pit_lap == 21 for stop in candidate.plan.stops):
            assert not candidate.robustly_feasible


def test_deployment_boundary(joint):
    assert not joint.deployment_authorized

    assert joint.payload()["probabilities_calibrated"] is False


def _complete_synthetic_joint_horizon(environment, plan):
    """Expand a synthetic aggregate into a complete lap-level baseline."""

    from dataclasses import replace

    parent = environment.parent
    original = parent.baseline(plan)

    expected_laps = tuple(
        range(
            plan.race_state.completed_laps + 1,
            plan.race_state.scheduled_laps + 1,
        )
    )

    if tuple(lap.race_lap for lap in original.laps) == expected_laps:
        return environment

    if len(original.laps) != 1 or not expected_laps:
        raise AssertionError("Expected a legacy single-lap synthetic aggregate.")

    aggregate = original.laps[0]
    count = len(expected_laps)

    def provider(candidate):
        if candidate.fingerprint() != plan.fingerprint():
            raise AssertionError("Synthetic strategy identity mismatch.")

        laps = tuple(
            replace(
                aggregate,
                race_lap=race_lap,
                driving_time_seconds=aggregate.driving_time_seconds / count,
                degradation_change_seconds=(aggregate.degradation_change_seconds / count),
                compound_change_seconds=(aggregate.compound_change_seconds / count),
                fuel_change_seconds=aggregate.fuel_change_seconds / count,
                track_change_seconds=aggregate.track_change_seconds / count,
                pit_loss_seconds=aggregate.pit_loss_seconds / count,
                lower_pit_loss_seconds=(aggregate.lower_pit_loss_seconds / count),
                upper_pit_loss_seconds=(aggregate.upper_pit_loss_seconds / count),
                traffic_loss_seconds=aggregate.traffic_loss_seconds / count,
            )
            for race_lap in expected_laps
        )

        return replace(original, laps=laps)

    factors = environment.scenario.factors

    scenario = replace(
        environment.scenario,
        factors=replace(
            factors,
            additional_lap_seconds=factors.additional_lap_seconds / count,
        ),
    )

    scenario_set = replace(
        parent.scenario_set,
        scenarios=tuple(
            scenario if item.scenario_id == scenario.scenario_id else item
            for item in parent.scenario_set.scenarios
        ),
    )

    corrected_parent = replace(
        parent,
        baseline=provider,
        scenario_set=scenario_set,
    )

    return replace(
        environment,
        parent=corrected_parent,
        scenario=scenario,
    )
