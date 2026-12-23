"""Phase 6 end-to-end strategy optimization acceptance tests."""

from math import fsum

import pytest
import test_pit_neutralized_field as field_fixtures
import test_pit_strict_compound_integration as compound_fixtures

from f1_rsai.modeling.pit_field_uncertainty import (
    field_baseline_provider,
    field_uncertainty_baseline,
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
)
from f1_rsai.modeling.pit_neutralized_field_integration import (
    PitNeutralizedFieldForecaster,
)
from f1_rsai.modeling.pit_neutralized_uncertainty import (
    neutralized_uncertainty_baseline,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    PlannedPitStop,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustScenario,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitScenarioForecaster,
)
from f1_rsai.modeling.pit_uncertainty_integration import (
    PitUncertaintyEvaluator,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioFactors,
    PitScenarioSet,
)


@pytest.fixture(scope="module")
def hierarchy():
    return field_fixtures.hierarchy.__wrapped__()


@pytest.fixture(scope="module")
def models():
    return compound_fixtures.models.__wrapped__()


@pytest.fixture
def field_result(hierarchy):
    return field_fixtures.make_integrated_result(
        hierarchy,
        intervals=(
            PitConditionInterval(
                23,
                25,
                PitTrackCondition.SAFETY_CAR,
            ),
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
                    degradation_multiplier=1.2,
                    additional_lap_seconds=0.5,
                ),
            ),
        )
    )


def test_actual_field_absolute_time(field_result):
    baseline = field_uncertainty_baseline(field_result)

    assert baseline.nominal_time_seconds == pytest.approx(field_result.remaining_race_time_seconds)


def test_actual_field_complete_horizon(field_result):
    baseline = field_uncertainty_baseline(field_result)

    state = field_result.forecast.plan.race_state

    assert tuple(lap.race_lap for lap in baseline.laps) == tuple(
        range(
            state.completed_laps + 1,
            state.scheduled_laps + 1,
        )
    )


def test_actual_field_compression_accounting(field_result):
    baseline = field_uncertainty_baseline(field_result)

    original = neutralized_uncertainty_baseline(field_result.forecast)

    assert (baseline.nominal_time_seconds - original.nominal_time_seconds) == pytest.approx(
        field_result.total_restart_loss_seconds
    )

    assert field_result.safety_car_compression_steps == 3


def test_actual_field_forecast_identity(field_result):
    baseline = field_uncertainty_baseline(field_result)

    assert baseline.forecast_fingerprint == (field_result.fingerprint())

    assert baseline.strategy_fingerprint == (field_result.forecast.plan.fingerprint())


def test_actual_field_provider(hierarchy, field_result):
    forecast = field_result.forecast

    provider = field_baseline_provider(
        field_fixtures.make_forecaster(hierarchy),
        PitNeutralizedFieldForecaster(field_result.configuration),
        forecast.scenario,
        field_result.context,
    )

    baseline = provider(forecast.plan)

    assert baseline == field_uncertainty_baseline(field_result)


def test_actual_field_nominal_scenario(field_result):
    baseline = field_uncertainty_baseline(field_result)

    nominal = PitJointScenario(
        PitScenarioProbability("nominal", 1.0),
        PitScenarioFactors(),
    )

    forecast = PitScenarioForecaster().evaluate(
        baseline,
        nominal,
    )

    assert forecast.remaining_time_seconds == pytest.approx(
        field_result.remaining_race_time_seconds
    )


@pytest.mark.parametrize(
    "objective",
    tuple(PitRiskObjective),
)
def test_actual_field_risk_objectives(
    field_result,
    scenarios,
    objective,
):
    baseline = field_uncertainty_baseline(field_result)

    result = PitUncertaintyEvaluator(
        PitRiskConfig(
            objective=objective,
            confidence_level=0.9,
            risk_aversion=0.5,
        )
    ).evaluate(
        baseline,
        scenarios,
    )

    assert result.risk.risk_score_seconds >= 0.0

    assert result.risk.expected_time_seconds == pytest.approx(
        fsum(
            scenarios.distribution.probability_for(scenario.scenario_id)
            * PitScenarioForecaster().evaluate(baseline, scenario).remaining_time_seconds
            for scenario in scenarios.scenarios
        )
    )

    assert not result.deployment_authorized


def test_actual_field_joint_uncertainty(
    hierarchy,
    field_result,
    scenarios,
):
    forecast = field_result.forecast

    provider = field_baseline_provider(
        field_fixtures.make_forecaster(hierarchy),
        PitNeutralizedFieldForecaster(field_result.configuration),
        forecast.scenario,
        field_result.context,
    )

    parent = PitConditionalEnvironment(
        environment=PitScenarioEnvironment(
            PitRobustScenario("field", 1.0),
            field_result.fingerprint(),
        ),
        scenario_set=scenarios,
        baseline=provider,
    )

    joint = PitJointEnvironmentSet((parent,))

    expected = fsum(
        environment.probability * environment.forecast(forecast.plan).remaining_time_seconds
        for environment in joint.joint_environments
    )

    direct = PitUncertaintyEvaluator().evaluate(
        field_uncertainty_baseline(field_result),
        scenarios,
    )

    assert expected == pytest.approx(direct.risk.expected_time_seconds)

    assert not joint.deployment_authorized


@pytest.mark.parametrize(
    "tyre_set_id",
    (
        "STRICT_MEDIUM",
        "STRICT_SOFT",
        "STRICT_USED",
    ),
)
def test_strict_cross_compound_forecast(
    models,
    tyre_set_id,
):
    plan = compound_fixtures.make_strict_plan(
        PlannedPitStop(
            25,
            tyre_set_id,
        )
    )

    evaluator = compound_fixtures.make_evaluator(models)

    forecast = evaluator.evaluate(plan)

    assert forecast.future_pit_stops == 1

    assert forecast.remaining_race_time_seconds > 0.0

    assert forecast.plan.fingerprint() == (plan.fingerprint())


def test_field_deployment_boundary(field_result):
    assert not field_result.deployment_authorized
