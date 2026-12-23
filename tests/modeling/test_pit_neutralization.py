"""Verify explicit SC/VSC forecasting and strategy optimization."""

from dataclasses import replace

import pytest
from test_pit_race_time import make_evaluator, make_plan
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_loss_contract import (
    PitLossCircuitProfile,
    PitLossComponents,
    PitLossConditionProfile,
)
from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionInterval,
    PitConditionPace,
    PitConditionScenario,
    PitNeutralizationConfig,
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecaster,
)
from f1_rsai.modeling.pit_neutralization_optimizer import (
    PitNeutralizationOptimizer,
    neutralization_ranking_key,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_race_time import PitRaceTimeEvaluator
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    PlannedPitStop,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)

GREEN = PitTrackCondition.GREEN
YELLOW = PitTrackCondition.YELLOW
SC = PitTrackCondition.SAFETY_CAR
VSC = PitTrackCondition.VIRTUAL_SAFETY_CAR


@pytest.fixture(scope="module")
def hierarchy():
    engine = make_inference_engine()

    return type(engine)(
        replace(
            engine.artifact,
            allow_extrapolation=True,
        )
    )


def make_pit_loss():
    profiles = tuple(
        PitLossConditionProfile(
            condition=condition,
            components=PitLossComponents(
                transit_seconds=30.0,
                stationary_seconds=2.5,
                delay_seconds=0.5,
                reference_seconds=reference,
            ),
            uncertainty_radius_seconds=1.0,
        )
        for condition, reference in (
            (GREEN, 12.0),
            (YELLOW, 16.0),
            (SC, 22.0),
            (VSC, 19.0),
        )
    )

    return PitLossModel(
        PitLossCircuitProfile(
            circuit_id="circuit_a",
            profiles=profiles,
        )
    )


def make_models(hierarchy):
    original = make_evaluator(hierarchy)
    pit_loss = make_pit_loss()

    evaluator = PitRaceTimeEvaluator(
        original.pace,
        pit_loss,
        constraints=original.feasibility.constraints,
    )

    return evaluator, pit_loss


def make_forecaster(hierarchy):
    evaluator, pit_loss = make_models(hierarchy)

    return PitNeutralizationForecaster(
        evaluator,
        pit_loss,
    )


def make_scenario(
    *intervals,
    plan=None,
    default=GREEN,
):
    if plan is None:
        plan = make_plan()

    return PitConditionScenario(
        race_state=plan.race_state,
        intervals=intervals,
        default_condition=default,
    )


@pytest.mark.parametrize(
    "multiplier",
    [
        -1.0,
        0.0,
        0.99,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_multiplier(multiplier):
    with pytest.raises(TyreDegradationError):
        PitConditionPace(SC, multiplier)


def test_green_multiplier_must_equal_one():
    with pytest.raises(PitNeutralizationError):
        PitConditionPace(GREEN, 1.1)


@pytest.mark.parametrize(
    "condition",
    [
        PitTrackCondition.RED,
        PitTrackCondition.UNKNOWN,
    ],
)
def test_unsupported_condition(condition):
    with pytest.raises(PitNeutralizationError):
        PitConditionPace(condition, 1.5)


def test_default_multipliers():
    configuration = PitNeutralizationConfig()

    assert configuration.multiplier_for(GREEN) == 1.0
    assert configuration.multiplier_for(YELLOW) == 1.05
    assert configuration.multiplier_for(SC) == 1.5
    assert configuration.multiplier_for(VSC) == 1.3


def test_missing_condition_profile():
    configuration = PitNeutralizationConfig()

    with pytest.raises(PitNeutralizationError):
        replace(
            configuration,
            profiles=configuration.profiles[:-1],
        )


def test_duplicate_condition_profile():
    configuration = PitNeutralizationConfig()

    with pytest.raises(PitNeutralizationError):
        replace(
            configuration,
            profiles=(
                *configuration.profiles,
                configuration.profiles[0],
            ),
        )


@pytest.mark.parametrize(
    ("first", "last"),
    [
        (0, 3),
        (25, 24),
        (-1, 3),
    ],
)
def test_invalid_interval(first, last):
    with pytest.raises(TyreDegradationError):
        PitConditionInterval(first, last, SC)


def test_scenario_condition_lookup():
    scenario = make_scenario(
        PitConditionInterval(22, 24, SC),
        PitConditionInterval(27, 28, VSC),
    )

    assert scenario.condition_at(21) == GREEN
    assert scenario.condition_at(22) == SC
    assert scenario.condition_at(24) == SC
    assert scenario.condition_at(25) == GREEN
    assert scenario.condition_at(27) == VSC
    assert scenario.condition_at(28) == VSC
    assert scenario.condition_at(29) == GREEN
    assert scenario.neutralized_laps == 5


def test_default_condition():
    scenario = make_scenario(
        PitConditionInterval(25, 26, GREEN),
        default=VSC,
    )

    assert scenario.condition_at(21) == VSC
    assert scenario.condition_at(25) == GREEN
    assert scenario.neutralized_laps == 8


def test_overlapping_intervals():
    with pytest.raises(PitNeutralizationError):
        make_scenario(
            PitConditionInterval(22, 25, SC),
            PitConditionInterval(25, 27, VSC),
        )


def test_unordered_intervals():
    with pytest.raises(PitNeutralizationError):
        make_scenario(
            PitConditionInterval(27, 28, SC),
            PitConditionInterval(22, 23, VSC),
        )


@pytest.mark.parametrize(
    ("first", "last"),
    [
        (19, 22),
        (20, 22),
        (29, 31),
    ],
)
def test_interval_outside_race_horizon(first, last):
    with pytest.raises(PitNeutralizationError):
        make_scenario(PitConditionInterval(first, last, SC))


@pytest.mark.parametrize("race_lap", [19, 20, 31])
def test_condition_lookup_outside_horizon(race_lap):
    with pytest.raises(PitNeutralizationError):
        make_scenario().condition_at(race_lap)


def test_scenario_fingerprint():
    first = make_scenario(PitConditionInterval(22, 24, SC))

    second = make_scenario(PitConditionInterval(22, 24, VSC))

    assert first.fingerprint() != second.fingerprint()


def test_green_reference_equivalence(hierarchy):
    plan = make_plan(PlannedPitStop(25, "H02"))

    result = make_forecaster(hierarchy).evaluate(
        plan,
        make_scenario(plan=plan),
    )

    assert result.remaining_race_time_seconds == pytest.approx(
        result.baseline.remaining_race_time_seconds
    )

    assert result.total_neutralization_delay_seconds == 0
    assert result.pit_loss_saving_seconds == 0
    assert result.neutralized_pit_stops == 0


@pytest.mark.parametrize(
    ("condition", "expected_loss", "expected_saving"),
    [
        (GREEN, 21.0, 0.0),
        (YELLOW, 17.0, 4.0),
        (SC, 11.0, 10.0),
        (VSC, 14.0, 7.0),
    ],
)
def test_condition_specific_pit_loss(
    hierarchy,
    condition,
    expected_loss,
    expected_saving,
):
    plan = make_plan(PlannedPitStop(25, "H02"))

    scenario = make_scenario(
        PitConditionInterval(25, 25, condition),
        plan=plan,
    )

    result = make_forecaster(hierarchy).evaluate(
        plan,
        scenario,
    )

    assert result.total_pit_loss_seconds == pytest.approx(expected_loss)

    assert result.pit_loss_saving_seconds == pytest.approx(expected_saving)


def test_safety_car_driving_multiplier(hierarchy):
    plan = make_plan()

    scenario = make_scenario(
        PitConditionInterval(22, 24, SC),
        plan=plan,
    )

    result = make_forecaster(hierarchy).evaluate(
        plan,
        scenario,
    )

    for lap in result.laps:
        expected = 1.5 if 22 <= lap.race_lap <= 24 else 1.0

        assert lap.driving_time_multiplier == expected

        assert lap.adjusted_driving_seconds == pytest.approx(
            lap.baseline_driving_seconds * expected
        )


def test_vsc_driving_multiplier(hierarchy):
    plan = make_plan()

    result = make_forecaster(hierarchy).evaluate(
        plan,
        make_scenario(
            PitConditionInterval(22, 24, VSC),
            plan=plan,
        ),
    )

    assert result.laps[1].driving_time_multiplier == 1.3
    assert result.total_neutralization_delay_seconds > 0


def test_forecast_accounting(hierarchy):
    plan = make_plan(PlannedPitStop(23, "H02"))

    result = make_forecaster(hierarchy).evaluate(
        plan,
        make_scenario(
            PitConditionInterval(22, 24, SC),
            plan=plan,
        ),
    )

    assert result.remaining_race_time_seconds == pytest.approx(
        result.baseline.remaining_race_time_seconds
        + result.total_neutralization_delay_seconds
        - result.pit_loss_saving_seconds
    )


def test_two_stop_mixed_conditions(hierarchy):
    plan = make_plan(
        PlannedPitStop(23, "H02"),
        PlannedPitStop(27, "H03"),
    )

    result = make_forecaster(hierarchy).evaluate(
        plan,
        make_scenario(
            PitConditionInterval(22, 24, SC),
            PitConditionInterval(26, 28, VSC),
            plan=plan,
        ),
    )

    assert result.total_pit_loss_seconds == pytest.approx(25.0)

    assert result.pit_loss_saving_seconds == pytest.approx(17.0)

    assert result.neutralized_pit_stops == 2


def test_active_safety_car_state(hierarchy):
    original = make_plan(PlannedPitStop(21, "H02"))

    plan = replace(
        original,
        race_state=replace(
            original.race_state,
            track_condition=SC,
        ),
    )

    scenario = make_scenario(
        PitConditionInterval(21, 23, SC),
        plan=plan,
    )

    result = make_forecaster(hierarchy).evaluate(
        plan,
        scenario,
    )

    assert result.plan.race_state.track_condition == SC
    assert result.baseline.plan.race_state.track_condition == GREEN
    assert result.neutralized_pit_stops == 1


def test_original_plan_not_modified(hierarchy):
    plan = make_plan()
    before = plan.fingerprint()

    make_forecaster(hierarchy).evaluate(
        plan,
        make_scenario(
            PitConditionInterval(22, 24, SC),
            plan=plan,
        ),
    )

    assert plan.fingerprint() == before


def test_forecast_scenario_mismatch(hierarchy):
    plan = make_plan()

    scenario = replace(
        make_scenario(),
        race_state=replace(
            plan.race_state,
            track_condition=SC,
        ),
    )

    with pytest.raises(PitNeutralizationError):
        make_forecaster(hierarchy).evaluate(
            plan,
            scenario,
        )


def test_missing_forecast_lap(hierarchy):
    plan = make_plan()

    result = make_forecaster(hierarchy).evaluate(
        plan,
        make_scenario(plan=plan),
    )

    with pytest.raises(PitNeutralizationError):
        replace(
            result,
            laps=result.laps[:-1],
        )


def test_tampered_multiplier(hierarchy):
    plan = make_plan()

    result = make_forecaster(hierarchy).evaluate(
        plan,
        make_scenario(
            PitConditionInterval(21, 23, SC),
            plan=plan,
        ),
    )

    modified = replace(
        result.laps[0],
        driving_time_multiplier=2.0,
    )

    with pytest.raises(PitNeutralizationError):
        replace(
            result,
            laps=(modified, *result.laps[1:]),
        )


def test_tampered_baseline_driving_time(hierarchy):
    plan = make_plan()

    result = make_forecaster(hierarchy).evaluate(
        plan,
        make_scenario(plan=plan),
    )

    modified = replace(
        result.laps[0],
        baseline_driving_seconds=100.0,
    )

    with pytest.raises(PitNeutralizationError):
        replace(
            result,
            laps=(modified, *result.laps[1:]),
        )


def test_forecast_determinism(hierarchy):
    plan = make_plan(PlannedPitStop(23, "H02"))

    scenario = make_scenario(
        PitConditionInterval(22, 24, SC),
        plan=plan,
    )

    forecaster = make_forecaster(hierarchy)

    first = forecaster.evaluate(plan, scenario)
    second = forecaster.evaluate(plan, scenario)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def make_optimizer(hierarchy, **changes):
    evaluator, pit_loss = make_models(hierarchy)

    parameters = {
        "minimum_stops": 1,
        "maximum_stops": 1,
        "minimum_pit_lap": 21,
        "maximum_pit_lap": 27,
        "top_k": 3,
    }

    parameters.update(changes)

    optimizer = PitStrategyOptimizer(
        evaluator,
        PitOptimizationConfig(**parameters),
    )

    return PitNeutralizationOptimizer(
        optimizer,
        pit_loss,
    )


def test_green_optimizer_equivalence(hierarchy):
    plan = make_plan()

    optimizer = make_optimizer(hierarchy)

    baseline = optimizer.optimizer.optimize(
        plan.race_state,
        plan.inventory,
    )

    adjusted = optimizer.optimize(
        make_scenario(plan=plan),
        plan.inventory,
    )

    assert adjusted.generated_candidates == (baseline.generated_candidates)

    assert adjusted.evaluated_candidates == (baseline.evaluated_candidates)

    assert adjusted.best_strategy is not None
    assert baseline.best_strategy is not None

    assert adjusted.best_strategy.plan == (baseline.best_strategy.plan)

    assert adjusted.best_strategy.remaining_race_time_seconds == (
        pytest.approx(baseline.best_strategy.remaining_race_time_seconds)
    )


def test_safety_car_strategy_search(hierarchy):
    plan = make_plan()

    result = make_optimizer(hierarchy).optimize(
        make_scenario(
            PitConditionInterval(24, 25, SC),
            plan=plan,
        ),
        plan.inventory,
    )

    assert result.best_strategy is not None
    assert result.best_strategy.neutralized_pit_stops == 1

    assert result.best_strategy.plan.stops[0].pit_lap in (
        24,
        25,
    )


def test_vsc_strategy_search(hierarchy):
    plan = make_plan()

    result = make_optimizer(hierarchy).optimize(
        make_scenario(
            PitConditionInterval(24, 25, VSC),
            plan=plan,
        ),
        plan.inventory,
    )

    assert result.best_strategy is not None
    assert result.best_strategy.neutralized_pit_stops == 1


def test_optimizer_candidate_accounting(hierarchy):
    plan = make_plan()

    result = make_optimizer(hierarchy).optimize(
        make_scenario(
            PitConditionInterval(23, 25, SC),
            plan=plan,
        ),
        plan.inventory,
    )

    assert result.generated_candidates == (
        result.evaluated_candidates + result.infeasible_candidates + result.model_domain_candidates
    )

    assert result.search_complete

    assert result.ranked_results == tuple(
        sorted(
            result.ranked_results,
            key=neutralization_ranking_key,
        )
    )


def test_top_k_does_not_limit_search(hierarchy):
    plan = make_plan()

    scenario = make_scenario(
        PitConditionInterval(24, 25, SC),
        plan=plan,
    )

    first = make_optimizer(
        hierarchy,
        top_k=1,
    ).optimize(
        scenario,
        plan.inventory,
    )

    second = make_optimizer(
        hierarchy,
        top_k=10,
    ).optimize(
        scenario,
        plan.inventory,
    )

    assert first.generated_candidates == second.generated_candidates
    assert first.evaluated_candidates == second.evaluated_candidates
    assert first.best_strategy == second.best_strategy


def test_optimizer_determinism(hierarchy):
    plan = make_plan()

    scenario = make_scenario(
        PitConditionInterval(24, 25, SC),
        plan=plan,
    )

    optimizer = make_optimizer(hierarchy)

    first = optimizer.optimize(
        scenario,
        plan.inventory,
    )

    second = optimizer.optimize(
        scenario,
        plan.inventory,
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_evidence_boundary(hierarchy):
    plan = make_plan()

    result = make_forecaster(hierarchy).evaluate(
        plan,
        make_scenario(
            PitConditionInterval(22, 24, SC),
            plan=plan,
        ),
    )

    payload = result.payload()

    assert not result.deployment_authorized
    assert payload["historically_validated"] is False
    assert payload["field_compression_modeled"] is False
    assert payload["condition_specific_tyre_wear_modeled"] is False
    assert payload["condition_specific_fuel_burn_modeled"] is False
