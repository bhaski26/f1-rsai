"""Verify final dynamic strategy integrity safeguards."""

from dataclasses import replace

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_dynamic_forecast_context import (
    PitDynamicForecastContext,
)
from f1_rsai.modeling.pit_dynamic_replanning import (
    PitDynamicReplanner,
    PitReplanningCandidate,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateEngine,
    PitDynamicStateError,
    PitObservedUpdate,
    PitRaceSnapshot,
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
from f1_rsai.modeling.pit_race_time_contract import (
    PitPaceAnchor,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    PlannedPitStop,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitScenarioForecaster,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioFactors,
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


def test_wrong_incumbent_strategy_rejected(snapshot):
    continuation = race_time_fixtures.make_plan()

    alternative = replace(
        continuation,
        stops=(PlannedPitStop(25, "H02"),),
    )

    candidate = PitReplanningCandidate(
        alternative,
        900.0,
        DIGEST,
        DIGEST,
    )

    replanner = PitDynamicReplanner(
        lambda _: candidate,
        lambda _: candidate,
        DIGEST,
    )

    with pytest.raises(
        PitDynamicStateError,
        match="different strategy",
    ):
        replanner.replan(
            snapshot,
            continuation=continuation,
        )


def test_transition_policy_provenance(snapshot):
    update = PitObservedUpdate(
        21,
        1890.0,
        PitTrackCondition.GREEN,
    )

    first = PitDynamicStateEngine(
        PitInventoryPolicy(
            allow_remounting=False,
        )
    ).advance(snapshot, update)

    second = PitDynamicStateEngine(
        PitInventoryPolicy(
            allow_remounting=True,
        )
    ).advance(snapshot, update)

    assert first.after == second.after

    assert first.fingerprint() != second.fingerprint()


def test_current_anchor_after_observation(snapshot):
    transition = PitDynamicStateEngine().advance(
        snapshot,
        PitObservedUpdate(
            21,
            1890.0,
            PitTrackCondition.GREEN,
        ),
    )

    state = transition.after.race_state

    context = PitDynamicForecastContext(
        transition.after,
        PitPaceAnchor(
            state.driver_id,
            state.circuit_id,
            state.completed_laps,
            90.0,
            state.current_tyre.age_laps,
        ),
        DIGEST,
    )

    assert context.anchor.race_lap == 21

    assert context.anchor.tyre_age_laps == state.current_tyre.age_laps

    with pytest.raises(PitDynamicStateError):
        replace(
            context,
            snapshot=snapshot,
        )


def test_neutralized_nominal_accounting(hierarchy):
    plan = race_time_fixtures.make_plan()

    evaluator = race_time_fixtures.make_evaluator(hierarchy)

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

    forecast = PitNeutralizationForecaster(
        evaluator,
        race_time_fixtures.make_pit_loss(),
    ).evaluate(
        plan,
        scenario,
    )

    baseline = neutralized_uncertainty_baseline(forecast)

    assert baseline.strategy_fingerprint == (plan.fingerprint())

    assert baseline.forecast_fingerprint == (forecast.fingerprint())

    assert baseline.nominal_time_seconds == pytest.approx(forecast.remaining_race_time_seconds)

    nominal = PitJointScenario(
        PitScenarioProbability("nominal", 1.0),
        PitScenarioFactors(),
    )

    result = PitScenarioForecaster().evaluate(
        baseline,
        nominal,
    )

    assert result.remaining_time_seconds == pytest.approx(forecast.remaining_race_time_seconds)


def test_neutralized_component_scaling(hierarchy):
    plan = race_time_fixtures.make_plan()

    forecast = PitNeutralizationForecaster(
        race_time_fixtures.make_evaluator(hierarchy),
        race_time_fixtures.make_pit_loss(),
    ).evaluate(
        plan,
        PitConditionScenario(
            plan.race_state,
            intervals=(
                PitConditionInterval(
                    23,
                    25,
                    PitTrackCondition.SAFETY_CAR,
                ),
            ),
        ),
    )

    baseline = neutralized_uncertainty_baseline(forecast)

    for original, adjusted, uncertain in zip(
        forecast.baseline.laps,
        forecast.laps,
        baseline.laps,
        strict=True,
    ):
        assert uncertain.driving_time_seconds == pytest.approx(adjusted.adjusted_driving_seconds)

        assert uncertain.degradation_change_seconds == pytest.approx(
            original.degradation_change_seconds * adjusted.driving_time_multiplier
        )
