"""Differential lap pace and complete strategy race-time tests."""

from dataclasses import replace
from math import fsum

import pytest
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_lap_pace import PitLapPaceEngine
from f1_rsai.modeling.pit_loss_contract import (
    PitLossCircuitProfile,
    PitLossComponents,
    PitLossConditionProfile,
)
from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.pit_race_time import PitRaceTimeEvaluator
from f1_rsai.modeling.pit_race_time_contract import (
    PitPaceAnchor,
    PitRaceTimeConfig,
    PitRaceTimeError,
)
from f1_rsai.modeling.pit_strategy_constraints import (
    PitConstraintError,
    PitStrategyConstraints,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    PitTrackCondition,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
GREEN = PitTrackCondition.GREEN


@pytest.fixture(scope="module")
def hierarchy():
    fitted = make_inference_engine()

    artifact = replace(
        fitted.artifact,
        allow_extrapolation=True,
    )

    return type(fitted)(artifact)


def make_anchor():
    return PitPaceAnchor(
        driver_id="D00",
        circuit_id="circuit_a",
        race_lap=20,
        lap_time_seconds=90.0,
        tyre_age_laps=10,
    )


def make_state():
    return PitRaceState(
        driver_id="D00",
        circuit_id="circuit_a",
        completed_laps=20,
        scheduled_laps=30,
        current_tyre=StrategyTyreSet(
            "H01",
            HARD,
            10,
            False,
        ),
        used_compounds=(HARD,),
    )


def make_plan(*stops):
    return PitStrategyPlan(
        race_state=make_state(),
        inventory=StrategyTyreInventory(
            (
                StrategyTyreSet("H02", HARD, 0),
                StrategyTyreSet("M01", MEDIUM, 0),
                StrategyTyreSet("H03", HARD, 3),
            )
        ),
        stops=tuple(stops),
    )


def make_pit_loss():
    return PitLossModel(
        PitLossCircuitProfile(
            circuit_id="circuit_a",
            profiles=(
                PitLossConditionProfile(
                    GREEN,
                    PitLossComponents(
                        transit_seconds=30.0,
                        stationary_seconds=2.5,
                        delay_seconds=0.5,
                        reference_seconds=12.0,
                    ),
                    1.0,
                ),
            ),
        )
    )


def make_pace(hierarchy, **changes):
    return PitLapPaceEngine(
        hierarchy,
        make_anchor(),
        HARD,
        configuration=PitRaceTimeConfig(**changes),
    )


def make_evaluator(hierarchy, **changes):
    return PitRaceTimeEvaluator(
        make_pace(hierarchy, **changes),
        make_pit_loss(),
        constraints=PitStrategyConstraints(
            minimum_distinct_compounds=1,
        ),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"minimum_lap_time_seconds": 0.0},
        {"maximum_lap_time_seconds": 0.0},
        {"minimum_lap_time_seconds": 300.0},
        {"maximum_absolute_tyre_change_seconds": 0.0},
        {"maximum_absolute_context_change_seconds": 0.0},
        {"fuel_burn_kg_per_lap": -1.0},
        {"fuel_sensitivity_seconds_per_kg": -1.0},
        {"track_evolution_seconds_per_lap": float("nan")},
        {"fuel_burn_kg_per_lap": True},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises(TyreDegradationError):
        PitRaceTimeConfig(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"race_lap": 0},
        {"tyre_age_laps": 0},
        {"lap_time_seconds": 0.0},
        {"lap_time_seconds": float("inf")},
    ],
)
def test_invalid_anchor(changes):
    with pytest.raises(TyreDegradationError):
        replace(make_anchor(), **changes)


def test_fuel_effect():
    config = PitRaceTimeConfig()

    assert config.fuel_effect_seconds_per_lap == pytest.approx(0.063)


def test_no_stop_lap_count(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    assert result.future_laps == 10
    assert result.future_pit_stops == 0


def test_no_stop_lap_boundaries(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    assert result.laps[0].race_lap == 21
    assert result.laps[-1].race_lap == 30


def test_no_stop_tyre_ages(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    assert tuple(lap.tyre_age_laps for lap in result.laps) == tuple(range(11, 21))


def test_no_stop_time_composition(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    assert result.total_pit_loss_seconds == 0.0

    assert result.remaining_race_time_seconds == fsum(lap.lap_time_seconds for lap in result.laps)


def test_fuel_progression(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    assert result.laps[0].fuel_change_seconds == pytest.approx(-0.063)

    assert result.laps[-1].fuel_change_seconds == pytest.approx(-0.63)


def test_track_progression(hierarchy):
    result = make_evaluator(
        hierarchy,
        track_evolution_seconds_per_lap=-0.02,
    ).evaluate(make_plan())

    assert result.laps[0].track_change_seconds == pytest.approx(-0.02)

    assert result.laps[-1].track_change_seconds == pytest.approx(-0.2)


def test_disabled_fuel_effect(hierarchy):
    result = make_evaluator(
        hierarchy,
        fuel_burn_kg_per_lap=0.0,
    ).evaluate(make_plan())

    assert all(lap.fuel_change_seconds == 0.0 for lap in result.laps)


def test_same_compound_change_zero(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    assert all(lap.compound_change_seconds == 0.0 for lap in result.laps)


def test_degradation_difference(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    for lap in result.laps:
        assert lap.degradation_change_seconds == (
            lap.tyre_prediction.degradation_seconds - lap.anchor_prediction.degradation_seconds
        )


def test_one_stop_cost(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan(PlannedPitStop(25, "H02")))

    assert result.future_pit_stops == 1
    assert result.total_pit_loss_seconds == 21.0


def test_one_stop_tyre_reset(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan(PlannedPitStop(25, "H02")))

    assert result.laps[4].race_lap == 25
    assert result.laps[4].tyre_age_laps == 15
    assert result.laps[4].tyre_set_id == "H01"

    assert result.laps[5].race_lap == 26
    assert result.laps[5].tyre_age_laps == 1
    assert result.laps[5].tyre_set_id == "H02"


def test_used_tyre_age_preserved(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan(PlannedPitStop(25, "H03")))

    assert result.laps[5].tyre_age_laps == 4
    assert result.laps[-1].tyre_age_laps == 8


def test_two_stop_cost(hierarchy):
    result = make_evaluator(hierarchy).evaluate(
        make_plan(
            PlannedPitStop(23, "H02"),
            PlannedPitStop(27, "H03"),
        )
    )

    assert result.future_pit_stops == 2
    assert result.total_pit_loss_seconds == 42.0


def test_two_stop_lap_coverage(hierarchy):
    result = make_evaluator(hierarchy).evaluate(
        make_plan(
            PlannedPitStop(23, "H02"),
            PlannedPitStop(27, "H03"),
        )
    )

    assert tuple(lap.race_lap for lap in result.laps) == tuple(range(21, 31))


def test_pit_loss_counted_once(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan(PlannedPitStop(25, "H02")))

    assert result.remaining_race_time_seconds == (result.driving_time_seconds + 21.0)


def test_pit_only_sensitivity(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan(PlannedPitStop(25, "H02")))

    assert result.pit_only_lower_seconds == pytest.approx(result.remaining_race_time_seconds - 1.0)

    assert result.pit_only_upper_seconds == pytest.approx(result.remaining_race_time_seconds + 1.0)


def test_no_stop_pit_only_sensitivity(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    assert (
        result.pit_only_lower_seconds
        == result.remaining_race_time_seconds
        == result.pit_only_upper_seconds
    )


def test_cross_compound_requires_offsets(hierarchy):
    with pytest.raises(
        PitRaceTimeError,
        match="requires offsets",
    ):
        make_evaluator(hierarchy).evaluate(make_plan(PlannedPitStop(25, "M01")))


def test_infeasible_plan_rejected(hierarchy):
    evaluator = PitRaceTimeEvaluator(
        make_pace(hierarchy),
        make_pit_loss(),
    )

    with pytest.raises(PitConstraintError):
        evaluator.evaluate(make_plan())


def test_non_green_race_rejected(hierarchy):
    with pytest.raises(PitRaceTimeError):
        make_evaluator(hierarchy).evaluate(
            make_plan(),
            condition=PitTrackCondition.SAFETY_CAR,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"driver_id": "D99"},
        {"circuit_id": "other_circuit"},
        {"completed_laps": 19},
    ],
)
def test_anchor_state_mismatch(hierarchy, changes):
    plan = replace(
        make_plan(),
        race_state=replace(make_state(), **changes),
    )

    with pytest.raises(PitRaceTimeError):
        make_evaluator(hierarchy).evaluate(plan)


def test_anchor_age_mismatch(hierarchy):
    state = make_state()

    changed = replace(
        state,
        current_tyre=replace(
            state.current_tyre,
            age_laps=9,
        ),
    )

    plan = replace(make_plan(), race_state=changed)

    with pytest.raises(PitRaceTimeError):
        make_evaluator(hierarchy).evaluate(plan)


def test_tampered_lap_time(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    with pytest.raises(PitRaceTimeError):
        replace(
            result.laps[0],
            lap_time_seconds=100.0,
        )


def test_tampered_degradation(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    with pytest.raises(PitRaceTimeError):
        replace(
            result.laps[0],
            degradation_change_seconds=999.0,
        )


def test_tampered_fuel_change(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    with pytest.raises(PitRaceTimeError):
        replace(
            result.laps[0],
            fuel_change_seconds=999.0,
        )


def test_tampered_track_change(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    with pytest.raises(PitRaceTimeError):
        replace(
            result.laps[0],
            track_change_seconds=999.0,
        )


def test_missing_lap_rejected(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    with pytest.raises(PitRaceTimeError):
        replace(result, laps=result.laps[:-1])


def test_reordered_laps_rejected(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    with pytest.raises(PitRaceTimeError):
        replace(
            result,
            laps=tuple(reversed(result.laps)),
        )


def test_missing_pit_loss_rejected(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan(PlannedPitStop(25, "H02")))

    with pytest.raises(PitRaceTimeError):
        replace(result, pit_losses=())


def test_wrong_tyre_set_rejected(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    changed = replace(
        result.laps[0],
        tyre_set_id="OTHER",
    )

    with pytest.raises(PitRaceTimeError):
        replace(
            result,
            laps=(changed, *result.laps[1:]),
        )


def test_context_domain_limit(hierarchy):
    with pytest.raises(PitRaceTimeError):
        make_evaluator(
            hierarchy,
            track_evolution_seconds_per_lap=100.0,
        ).evaluate(make_plan())


def test_deterministic_forecast(hierarchy):
    evaluator = make_evaluator(hierarchy)
    plan = make_plan()

    first = evaluator.evaluate(plan)
    second = evaluator.evaluate(plan)

    assert first.fingerprint() == second.fingerprint()
    assert len(first.fingerprint()) == 64


def test_strategy_fingerprint_changes(hierarchy):
    evaluator = make_evaluator(hierarchy)

    first = evaluator.evaluate(make_plan())

    second = evaluator.evaluate(make_plan(PlannedPitStop(25, "H02")))

    assert first.fingerprint() != second.fingerprint()


def test_evidence_restrictions(hierarchy):
    result = make_evaluator(hierarchy).evaluate(make_plan())

    assert not result.deployment_authorized

    payload = result.payload()

    assert payload["coverage_calibrated"] is False
    assert payload["full_race_uncertainty_available"] is False
    assert payload["historically_validated"] is False
    assert payload["traffic_modeled"] is False
