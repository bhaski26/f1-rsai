"""Verify sequential field uncertainty and absolute time conservation."""

from dataclasses import replace
from math import fsum
from types import SimpleNamespace

import pytest
import test_pit_race_time as race_time_fixtures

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
    PitConditionScenario,
)
from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecaster,
)
from f1_rsai.modeling.pit_neutralized_uncertainty import (
    neutralized_uncertainty_baseline,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustScenario,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitScenarioProbability,
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitScenarioForecaster,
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
def scenario(plan):
    return PitConditionScenario(
        plan.race_state,
        intervals=(
            PitConditionInterval(
                23,
                25,
                PitTrackCondition.SAFETY_CAR,
            ),
        ),
    )


@pytest.fixture
def neutralization_forecaster(hierarchy):
    return PitNeutralizationForecaster(
        race_time_fixtures.make_evaluator(hierarchy),
        race_time_fixtures.make_pit_loss(),
    )


@pytest.fixture
def neutralized(
    plan,
    scenario,
    neutralization_forecaster,
):
    return neutralization_forecaster.evaluate(
        plan,
        scenario,
    )


def make_field_result(
    forecast,
    restart_loss=2.0,
    compression=10.0,
):
    """Synthetic field transition boundary for accounting tests."""

    transitions = tuple(
        SimpleNamespace(
            before=SimpleNamespace(
                race_lap=lap.race_lap - 1,
            ),
            after=SimpleNamespace(
                race_lap=lap.race_lap,
            ),
            restart_loss_seconds=(restart_loss if lap.race_lap == 26 else 0.0),
            compression_seconds=(compression if lap.race_lap == 23 else 0.0),
        )
        for lap in forecast.laps
    )

    return SimpleNamespace(
        forecast=forecast,
        transitions=transitions,
        remaining_race_time_seconds=(
            forecast.remaining_race_time_seconds
            + fsum(item.restart_loss_seconds for item in transitions)
        ),
        fingerprint=lambda: DIGEST,
    )


def test_combined_absolute_time(neutralized):
    result = make_field_result(neutralized)

    baseline = field_uncertainty_baseline(result)

    assert baseline.nominal_time_seconds == pytest.approx(
        neutralized.remaining_race_time_seconds + 2.0
    )


def test_compression_not_subtracted(neutralized):
    first = make_field_result(
        neutralized,
        compression=10.0,
    )

    second = make_field_result(
        neutralized,
        compression=100.0,
    )

    assert field_uncertainty_baseline(first).nominal_time_seconds == pytest.approx(
        field_uncertainty_baseline(second).nominal_time_seconds
    )


def test_zero_restart_loss(neutralized):
    result = make_field_result(
        neutralized,
        restart_loss=0.0,
    )

    baseline = field_uncertainty_baseline(result)

    assert baseline.nominal_time_seconds == pytest.approx(neutralized.remaining_race_time_seconds)


def test_restart_loss_on_correct_lap(neutralized):
    original = neutralized_uncertainty_baseline(neutralized)

    combined = field_uncertainty_baseline(make_field_result(neutralized))

    for before, after in zip(
        original.laps,
        combined.laps,
        strict=True,
    ):
        expected = 2.0 if before.race_lap == 26 else 0.0

        assert (after.driving_time_seconds - before.driving_time_seconds) == pytest.approx(expected)


def test_preserve_uncertainty_components(neutralized):
    original = neutralized_uncertainty_baseline(neutralized)

    combined = field_uncertainty_baseline(make_field_result(neutralized))

    for before, after in zip(
        original.laps,
        combined.laps,
        strict=True,
    ):
        assert (
            replace(
                after,
                driving_time_seconds=(before.driving_time_seconds),
            )
            == before
        )


def test_strategy_identity(neutralized):
    baseline = field_uncertainty_baseline(make_field_result(neutralized))

    assert baseline.strategy_fingerprint == (neutralized.plan.fingerprint())


def test_combined_forecast_identity(neutralized):
    baseline = field_uncertainty_baseline(make_field_result(neutralized))

    assert baseline.forecast_fingerprint == DIGEST


def test_incomplete_transitions_rejected(neutralized):
    result = make_field_result(neutralized)

    result.transitions = result.transitions[:-1]

    with pytest.raises(
        PitUncertaintyError,
        match="horizon",
    ):
        field_uncertainty_baseline(result)


def test_wrong_transition_lap_rejected(neutralized):
    result = make_field_result(neutralized)

    result.transitions[0].after.race_lap += 1

    with pytest.raises(
        PitUncertaintyError,
        match="lap mismatch",
    ):
        field_uncertainty_baseline(result)


def test_wrong_transition_origin_rejected(neutralized):
    result = make_field_result(neutralized)

    result.transitions[0].before.race_lap -= 1

    with pytest.raises(
        PitUncertaintyError,
        match="origin mismatch",
    ):
        field_uncertainty_baseline(result)


def test_negative_restart_loss_rejected(neutralized):
    result = make_field_result(
        neutralized,
        restart_loss=-1.0,
    )

    with pytest.raises(
        PitUncertaintyError,
        match="negative",
    ):
        field_uncertainty_baseline(result)


def test_inconsistent_total_rejected(neutralized):
    result = make_field_result(neutralized)

    result.remaining_race_time_seconds += 5.0

    with pytest.raises(
        PitUncertaintyError,
        match="time accounting",
    ):
        field_uncertainty_baseline(result)


def test_nominal_uncertainty_conserves_time(neutralized):
    result = make_field_result(neutralized)

    baseline = field_uncertainty_baseline(result)

    scenario = PitJointScenario(
        PitScenarioProbability("nominal", 1.0),
        PitScenarioFactors(),
    )

    forecast = PitScenarioForecaster().evaluate(
        baseline,
        scenario,
    )

    assert forecast.remaining_time_seconds == pytest.approx(result.remaining_race_time_seconds)


def test_restart_loss_preserved_under_uncertainty(
    neutralized,
):
    original = neutralized_uncertainty_baseline(neutralized)

    combined = field_uncertainty_baseline(make_field_result(neutralized))

    scenario = PitJointScenario(
        PitScenarioProbability("adverse", 1.0),
        PitScenarioFactors(
            degradation_multiplier=1.5,
            fuel_multiplier=1.2,
            track_evolution_multiplier=1.1,
            additional_lap_seconds=0.5,
        ),
    )

    forecaster = PitScenarioForecaster()

    first = forecaster.evaluate(
        original,
        scenario,
    )

    second = forecaster.evaluate(
        combined,
        scenario,
    )

    assert (second.remaining_time_seconds - first.remaining_time_seconds) == pytest.approx(2.0)


def test_joint_field_forecast(neutralized, plan):
    result = make_field_result(neutralized)

    scenarios = PitScenarioSet(
        (
            PitJointScenario(
                PitScenarioProbability("nominal", 1.0),
                PitScenarioFactors(),
            ),
        )
    )

    def provider(candidate):
        assert candidate == plan

        return field_uncertainty_baseline(result)

    parent = PitConditionalEnvironment(
        environment=PitScenarioEnvironment(
            PitRobustScenario("field", 1.0),
            DIGEST,
        ),
        scenario_set=scenarios,
        baseline=provider,
    )

    joint = PitJointEnvironmentSet((parent,))

    forecast = joint.joint_environments[0].forecast(plan)

    assert forecast.remaining_time_seconds == pytest.approx(result.remaining_race_time_seconds)


def test_provider_rejects_stale_field(
    plan,
    scenario,
    neutralization_forecaster,
):
    context = SimpleNamespace(
        initial_field=SimpleNamespace(
            race_lap=plan.race_state.completed_laps - 1,
        ),
        subject_driver_id=plan.race_state.driver_id,
    )

    provider = field_baseline_provider(
        neutralization_forecaster,
        None,
        scenario,
        context,
    )

    with pytest.raises(
        PitUncertaintyError,
        match="stale race boundary",
    ):
        provider(plan)


def test_provider_rejects_wrong_driver(
    plan,
    scenario,
    neutralization_forecaster,
):
    context = SimpleNamespace(
        initial_field=SimpleNamespace(
            race_lap=plan.race_state.completed_laps,
        ),
        subject_driver_id="OTHER",
    )

    provider = field_baseline_provider(
        neutralization_forecaster,
        None,
        scenario,
        context,
    )

    with pytest.raises(
        PitUncertaintyError,
        match="subject driver mismatch",
    ):
        provider(plan)
