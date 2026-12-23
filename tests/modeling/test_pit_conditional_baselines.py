"""Integration tests for concrete conditional uncertainty forecasts."""

from dataclasses import replace
from math import fsum

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_conditional_baselines import (
    green_baseline_provider,
    neutralization_baseline_provider,
    traffic_baseline_provider,
    validate_baseline,
)
from f1_rsai.modeling.pit_dynamic_scenario import (
    PitDynamicScenarioAdapter,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_integrated_scenario_optimizer import (
    PitScenarioEnvironment,
)
from f1_rsai.modeling.pit_joint_uncertainty import (
    PitConditionalEnvironment,
    PitJointEnvironmentSet,
)
from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionInterval,
    PitConditionScenario,
)
from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecaster,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_scenario_adapters import (
    PitScenarioForecastRouter,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustScenario,
)
from f1_rsai.modeling.pit_traffic_contract import (
    PitOpponentForecast,
    PitTrafficContext,
)
from f1_rsai.modeling.pit_traffic_integration import (
    PitTrafficForecaster,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioProbability,
    PitUncertaintyError,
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
def plan():
    return race_time_fixtures.make_plan()


@pytest.fixture
def optimizer(hierarchy):
    return PitStrategyOptimizer(
        race_time_fixtures.make_evaluator(hierarchy),
        PitOptimizationConfig(
            minimum_stops=0,
            maximum_stops=0,
            top_k=1,
        ),
    )


@pytest.fixture
def neutralization(hierarchy, plan):
    forecaster = PitNeutralizationForecaster(
        race_time_fixtures.make_evaluator(hierarchy),
        race_time_fixtures.make_pit_loss(),
    )

    scenario = PitConditionScenario(
        plan.race_state,
        intervals=(
            PitConditionInterval(
                23,
                25,
                PitTrackCondition.SAFETY_CAR,
            ),
        ),
    )

    return forecaster, scenario


@pytest.fixture
def traffic_context(plan):
    state = plan.race_state

    opponent = PitOpponentForecast(
        driver_id="OPPONENT",
        first_lap=state.completed_laps,
        passage_times_seconds=tuple(
            1799.5 + index * 90.0 for index in range(state.remaining_laps + 1)
        ),
    )

    return PitTrafficContext(
        driver_id=state.driver_id,
        circuit_id=state.circuit_id,
        completed_laps=state.completed_laps,
        elapsed_time_seconds=1800.0,
        opponents=(opponent,),
    )


@pytest.fixture
def nominal_scenarios():
    return PitScenarioSet(
        (
            PitJointScenario(
                PitScenarioProbability(
                    "nominal",
                    1.0,
                ),
                PitScenarioFactors(),
            ),
        )
    )


def test_green_provider(optimizer, plan):
    baseline = green_baseline_provider(optimizer)(plan)

    outcome = optimizer.evaluate_candidate(plan)

    assert outcome.result is not None

    assert baseline.nominal_time_seconds == pytest.approx(
        outcome.result.remaining_race_time_seconds
    )

    assert baseline.strategy_fingerprint == (plan.fingerprint())


def test_traffic_provider(
    optimizer,
    plan,
    traffic_context,
):
    forecaster = PitTrafficForecaster()

    baseline = traffic_baseline_provider(
        optimizer,
        forecaster,
        traffic_context,
    )(plan)

    outcome = optimizer.evaluate_candidate(plan)

    assert outcome.result is not None

    forecast = forecaster.evaluate(
        outcome.result,
        traffic_context,
    )

    assert baseline.nominal_time_seconds == pytest.approx(forecast.remaining_race_time_seconds)

    assert fsum(lap.traffic_loss_seconds for lap in baseline.laps) == pytest.approx(
        forecast.total_traffic_loss_seconds
    )


def test_neutralization_provider(
    plan,
    neutralization,
):
    forecaster, scenario = neutralization

    baseline = neutralization_baseline_provider(
        forecaster,
        scenario,
    )(plan)

    forecast = forecaster.evaluate(
        plan,
        scenario,
    )

    assert baseline.nominal_time_seconds == pytest.approx(forecast.remaining_race_time_seconds)

    assert baseline.forecast_fingerprint == (forecast.fingerprint())


def test_neutralization_changes_forecast(
    optimizer,
    plan,
    neutralization,
):
    forecaster, scenario = neutralization

    green = green_baseline_provider(optimizer)(plan)

    neutralized = neutralization_baseline_provider(
        forecaster,
        scenario,
    )(plan)

    assert neutralized.nominal_time_seconds > (green.nominal_time_seconds)


def test_wrong_strategy_identity(
    optimizer,
    plan,
):
    baseline = green_baseline_provider(optimizer)(plan)

    with pytest.raises(PitUncertaintyError):
        validate_baseline(
            plan,
            replace(
                baseline,
                strategy_fingerprint="f" * 64,
            ),
        )


def test_incomplete_horizon(
    optimizer,
    plan,
):
    baseline = green_baseline_provider(optimizer)(plan)

    with pytest.raises(PitUncertaintyError):
        validate_baseline(
            plan,
            replace(
                baseline,
                laps=baseline.laps[:-1],
            ),
        )


def test_stale_neutralization_scenario(
    plan,
    neutralization,
):
    forecaster, scenario = neutralization

    modified = replace(
        plan,
        race_state=replace(
            plan.race_state,
            track_condition=PitTrackCondition.SAFETY_CAR,
        ),
    )

    with pytest.raises(PitUncertaintyError):
        neutralization_baseline_provider(
            forecaster,
            scenario,
        )(modified)


def make_joint_environments(
    optimizer,
    neutralization,
    nominal_scenarios,
):
    forecaster, scenario = neutralization

    green = PitConditionalEnvironment(
        environment=PitScenarioEnvironment(
            PitRobustScenario("green", 0.8),
            "b" * 64,
        ),
        scenario_set=nominal_scenarios,
        baseline=green_baseline_provider(optimizer),
    )

    neutralized = PitConditionalEnvironment(
        environment=PitScenarioEnvironment(
            PitRobustScenario("neutralized", 0.2),
            "c" * 64,
        ),
        scenario_set=nominal_scenarios,
        baseline=neutralization_baseline_provider(
            forecaster,
            scenario,
        ),
    )

    return PitJointEnvironmentSet((green, neutralized))


def test_real_joint_expected_time(
    optimizer,
    plan,
    neutralization,
    nominal_scenarios,
):
    joint = make_joint_environments(
        optimizer,
        neutralization,
        nominal_scenarios,
    )

    green = green_baseline_provider(optimizer)(plan)

    forecaster, scenario = neutralization

    neutralized = neutralization_baseline_provider(
        forecaster,
        scenario,
    )(plan)

    expected = fsum(
        item.probability * item.forecast(plan).remaining_time_seconds
        for item in joint.joint_environments
    )

    assert expected == pytest.approx(
        0.8 * green.nominal_time_seconds + 0.2 * neutralized.nominal_time_seconds
    )


@pytest.mark.parametrize(
    "objective",
    [
        PitRiskObjective.EXPECTED_TIME,
        PitRiskObjective.WORST_CASE,
        PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
    ],
)
def test_real_dynamic_joint_replanning(
    optimizer,
    plan,
    neutralization,
    nominal_scenarios,
    objective,
):
    joint = make_joint_environments(
        optimizer,
        neutralization,
        nominal_scenarios,
    )

    snapshot = PitRaceSnapshot(
        plan.race_state,
        plan.inventory,
        1800.0,
    )

    router = PitScenarioForecastRouter(
        optimizer,
        joint.bindings,
    )

    adapter = PitDynamicScenarioAdapter(
        snapshot,
        optimizer.configuration,
        joint.environments,
        router,
        joint.fingerprint(),
        risk_configuration=PitRiskConfig(
            objective=objective,
            confidence_level=0.9,
        ),
    )

    decision = adapter.replanner().replan(snapshot)

    assert decision.selected is not None

    expected = fsum(
        item.probability * item.forecast(decision.selected.plan).remaining_time_seconds
        for item in joint.joint_environments
    )

    worst = max(
        item.forecast(decision.selected.plan).remaining_time_seconds
        for item in joint.joint_environments
    )

    if objective == PitRiskObjective.EXPECTED_TIME:
        assert decision.selected.score_seconds == pytest.approx(expected)
    else:
        assert decision.selected.score_seconds == pytest.approx(worst)

    assert not decision.deployment_authorized
