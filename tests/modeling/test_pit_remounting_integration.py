"""End-to-end physical tyre remounting verification."""

from dataclasses import replace

import pytest
from test_pit_race_time import make_evaluator, make_plan
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationBudgetError,
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_candidates import (
    PitStrategyCandidateGenerator,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
    PitStrategyPlan,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_strategy_optimizer import PitStrategyOptimizer
from f1_rsai.modeling.pit_strategy_stints import build_strategy_stints
from f1_rsai.modeling.tyre_degradation_contract import TyreDegradationCompound

HARD = TyreDegradationCompound.HARD


@pytest.fixture(scope="module")
def hierarchy():
    engine = make_inference_engine()

    return type(engine)(replace(engine.artifact, allow_extrapolation=True))


def make_inputs():
    state = make_plan().race_state
    inventory = StrategyTyreInventory((StrategyTyreSet("REMOUNT_HARD", HARD, 0),))
    return state, inventory


def make_remount_plan(**changes):
    state, inventory = make_inputs()

    parameters = {
        "race_state": state,
        "inventory": inventory,
        "stops": (
            PlannedPitStop(22, "REMOUNT_HARD"),
            PlannedPitStop(25, state.current_tyre.set_id),
            PlannedPitStop(27, "REMOUNT_HARD"),
        ),
        "allow_remounting": True,
    }

    parameters.update(changes)
    return PitStrategyPlan(**parameters)


def test_remounting_disabled_by_default():
    with pytest.raises(PitStrategyError):
        make_remount_plan(allow_remounting=False)


def test_remounting_preserves_age():
    plan = make_remount_plan()
    tyres = plan.replacement_tyres()

    assert tuple(tyre.age_laps for tyre in tyres) == (0, 12, 3)


def test_remounting_stint_ages():
    stints = build_strategy_stints(make_remount_plan())

    assert tuple(stint.first_lap_tyre_age for stint in stints) == (
        11,
        1,
        13,
        4,
    )

    assert tuple(stint.final_tyre_age for stint in stints) == (
        12,
        3,
        14,
        6,
    )


def test_remounting_lap_partition():
    plan = make_remount_plan()
    stints = build_strategy_stints(plan)

    assert sum(stint.lap_count for stint in stints) == (plan.race_state.remaining_laps)


@pytest.mark.parametrize("maximum_age", [1, 10, 11, 12])
def test_retired_set_cannot_return(maximum_age):
    with pytest.raises(PitStrategyError):
        make_remount_plan(maximum_remount_age_laps=maximum_age)


def test_remount_above_removal_threshold():
    assert make_remount_plan(maximum_remount_age_laps=13).replacement_tyres()[1].age_laps == 12


def test_mounted_set_cannot_replace_itself():
    with pytest.raises(PitStrategyError):
        make_remount_plan(
            stops=(
                PlannedPitStop(22, "REMOUNT_HARD"),
                PlannedPitStop(25, "REMOUNT_HARD"),
            )
        )


def test_original_inventory_unchanged():
    state, inventory = make_inputs()
    before = inventory.fingerprint()

    make_remount_plan(
        race_state=state,
        inventory=inventory,
    ).replacement_tyres()

    assert inventory.fingerprint() == before
    assert inventory.sets[0].age_laps == 0


def test_remount_candidate_count():
    state, inventory = make_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=2,
            maximum_stops=2,
            allow_remounting=True,
        )
    )

    plans = tuple(generator.generate(state, inventory))

    assert len(plans) == 36
    assert all(plan.stops[1].tyre_set_id == state.current_tyre.set_id for plan in plans)


def test_three_stops_with_two_physical_sets():
    state, inventory = make_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=3,
            maximum_stops=3,
            allow_remounting=True,
        )
    )

    plans = tuple(generator.generate(state, inventory))

    assert len(plans) == 84

    assert all(plan.stops[0].tyre_set_id == plan.stops[2].tyre_set_id for plan in plans)


def test_no_remount_candidate_without_permission():
    state, inventory = make_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=2,
            maximum_stops=2,
        )
    )

    assert tuple(generator.generate(state, inventory)) == ()


def test_retirement_prunes_candidates():
    state, inventory = make_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=2,
            maximum_stops=2,
            allow_remounting=True,
            maximum_remount_age_laps=11,
        )
    )

    assert tuple(generator.generate(state, inventory)) == ()


def test_remount_budget_enforced():
    state, inventory = make_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            allow_remounting=True,
            maximum_candidates=2,
            top_k=2,
        )
    )

    with pytest.raises(PitOptimizationBudgetError):
        tuple(generator.generate(state, inventory))


def test_remount_candidate_determinism():
    state, inventory = make_inputs()

    generator = PitStrategyCandidateGenerator(PitOptimizationConfig(allow_remounting=True))

    first = tuple(generator.generate(state, inventory))
    second = tuple(generator.generate(state, inventory))

    assert first == second
    assert len({plan.fingerprint() for plan in first}) == len(first)


def test_remount_forecast(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_remount_plan())

    assert result.future_pit_stops == 3
    assert result.remaining_race_time_seconds > 0

    ages = {lap.race_lap: lap.tyre_age_laps for lap in result.laps}

    assert ages[26] == 13
    assert ages[28] == 4


def test_remount_optimizer(hierarchy):
    state, inventory = make_inputs()

    optimizer = PitStrategyOptimizer(
        make_evaluator(hierarchy),
        PitOptimizationConfig(
            minimum_stops=2,
            maximum_stops=2,
            allow_remounting=True,
        ),
    )

    result = optimizer.optimize(state, inventory)

    assert result.generated_candidates == 36
    assert result.evaluated_candidates == 36
    assert result.best_strategy is not None
    assert result.search_complete
    assert not result.deployment_authorized


def test_policy_fingerprint():
    assert (
        PitOptimizationConfig().fingerprint()
        != PitOptimizationConfig(allow_remounting=True).fingerprint()
    )


def test_plan_fingerprint():
    plan = make_remount_plan()

    assert (
        plan.fingerprint()
        != replace(
            plan,
            maximum_remount_age_laps=50,
        ).fingerprint()
    )
