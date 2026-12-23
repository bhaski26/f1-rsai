"""Strategy constraint configuration and feasibility regression tests."""

from dataclasses import replace

import pytest

from f1_rsai.modeling.pit_strategy_constraints import (
    CompoundAgeLimit,
    PitConstraintCode,
    PitConstraintError,
    PitStrategyConstraints,
    PitWindow,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_strategy_feasibility import (
    PitConstraintViolation,
    PitStrategyFeasibilityEvaluator,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT
WET = TyreDegradationCompound.WET


def make_state():
    return PitRaceState(
        driver_id="D00",
        circuit_id="suzuka",
        completed_laps=20,
        scheduled_laps=53,
        current_tyre=StrategyTyreSet(
            "H01",
            HARD,
            10,
            False,
        ),
        used_compounds=(HARD,),
    )


def make_inventory():
    return StrategyTyreInventory(
        (
            StrategyTyreSet("M01", MEDIUM, 0),
            StrategyTyreSet("S01", SOFT, 3),
            StrategyTyreSet("H02", HARD, 0),
        )
    )


def make_plan(*stops):
    return PitStrategyPlan(
        race_state=make_state(),
        inventory=make_inventory(),
        stops=tuple(stops),
    )


def evaluate(plan, **kwargs):
    return PitStrategyFeasibilityEvaluator(PitStrategyConstraints(**kwargs)).evaluate(plan)


@pytest.mark.parametrize(
    "changes",
    [
        {"minimum_distinct_compounds": 0},
        {"minimum_distinct_compounds": 4},
        {"minimum_distinct_compounds": True},
        {"minimum_total_stops": -1},
        {"maximum_total_stops": -1},
        {"minimum_total_stops": 6},
        {"minimum_future_stint_laps": 0},
        {"required_compounds": (HARD, HARD)},
        {"required_compounds": (WET,)},
        {"required_compounds": [HARD]},
        {"compound_age_limits": (None,)},
        {"compound_age_limits": []},
        {"prohibited_pit_laps": (0,)},
        {"prohibited_pit_laps": (25, 25)},
        {"prohibited_pit_laps": [25]},
        {"permitted_pit_windows": (None,)},
        {"permitted_pit_windows": []},
        {"exempt_initial_stint": 1},
        {"exempt_final_stint": 1},
    ],
)
def test_invalid_constraints(changes):
    with pytest.raises(TyreDegradationError):
        PitStrategyConstraints(**changes)


@pytest.mark.parametrize(
    ("first", "last"),
    [
        (0, 10),
        (10, 9),
        (1, 0),
        (True, 10),
    ],
)
def test_invalid_pit_window(first, last):
    with pytest.raises(TyreDegradationError):
        PitWindow(first, last)


def test_pit_window_inclusive():
    window = PitWindow(25, 35)

    assert window.contains(25)
    assert window.contains(35)
    assert not window.contains(24)
    assert not window.contains(36)


def test_overlapping_windows():
    with pytest.raises(PitConstraintError):
        PitStrategyConstraints(
            permitted_pit_windows=(
                PitWindow(20, 30),
                PitWindow(30, 40),
            )
        )


def test_adjacent_windows():
    constraints = PitStrategyConstraints(
        permitted_pit_windows=(
            PitWindow(20, 30),
            PitWindow(31, 40),
        )
    )

    assert constraints.pit_lap_permitted(30)
    assert constraints.pit_lap_permitted(31)


def test_prohibited_lap_overrides_window():
    constraints = PitStrategyConstraints(
        prohibited_pit_laps=(30,),
        permitted_pit_windows=(PitWindow(25, 35),),
    )

    assert not constraints.pit_lap_permitted(30)
    assert constraints.pit_lap_permitted(29)


def test_invalid_compound_age():
    with pytest.raises(TyreDegradationError):
        CompoundAgeLimit(HARD, 0)


def test_duplicate_compound_limits():
    with pytest.raises(PitConstraintError):
        PitStrategyConstraints(
            compound_age_limits=(
                CompoundAgeLimit(HARD, 30),
                CompoundAgeLimit(HARD, 40),
            )
        )


def test_compound_age_lookup():
    constraints = PitStrategyConstraints(compound_age_limits=(CompoundAgeLimit(HARD, 40),))

    assert constraints.maximum_age_for(HARD) == 40
    assert constraints.maximum_age_for(MEDIUM) is None


def test_default_no_stop_infeasible():
    result = evaluate(make_plan())

    assert not result.feasible
    assert result.violation_codes == (PitConstraintCode.MINIMUM_COMPOUNDS,)


def test_one_stop_feasible():
    result = evaluate(make_plan(PlannedPitStop(30, "M01")))

    assert result.feasible
    assert result.violation_count == 0


def test_same_compound_stop_infeasible():
    result = evaluate(make_plan(PlannedPitStop(30, "H02")))

    assert not result.feasible
    assert PitConstraintCode.MINIMUM_COMPOUNDS in result.violation_codes


def test_two_stop_three_compounds():
    result = evaluate(
        make_plan(
            PlannedPitStop(30, "M01"),
            PlannedPitStop(45, "S01"),
        ),
        minimum_distinct_compounds=3,
    )

    assert result.feasible


def test_three_compound_requirement():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        minimum_distinct_compounds=3,
    )

    assert not result.feasible


def test_required_compound_present():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        required_compounds=(MEDIUM,),
    )

    assert result.feasible


def test_required_compound_missing():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        required_compounds=(SOFT,),
    )

    assert result.violation_codes == (PitConstraintCode.REQUIRED_COMPOUND,)


def test_single_compound_exception_configuration():
    result = evaluate(
        make_plan(),
        minimum_distinct_compounds=1,
    )

    assert result.feasible


def test_historical_compounds_count():
    state = replace(
        make_state(),
        used_compounds=(SOFT, HARD),
        completed_pit_stops=1,
    )

    plan = PitStrategyPlan(
        state,
        make_inventory(),
    )

    assert evaluate(plan).feasible


def test_minimum_total_stops():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        minimum_total_stops=2,
    )

    assert result.violation_codes == (PitConstraintCode.MINIMUM_STOPS,)


def test_maximum_total_stops():
    result = evaluate(
        make_plan(
            PlannedPitStop(30, "M01"),
            PlannedPitStop(45, "S01"),
        ),
        maximum_total_stops=1,
    )

    assert result.violation_codes == (PitConstraintCode.MAXIMUM_STOPS,)


def test_historical_stops_count():
    plan = replace(
        make_plan(PlannedPitStop(30, "M01")),
        race_state=replace(
            make_state(),
            completed_pit_stops=1,
        ),
    )

    result = evaluate(
        plan,
        maximum_total_stops=1,
    )

    assert not result.feasible


def test_prohibited_pit_lap():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        prohibited_pit_laps=(30,),
    )

    assert result.violation_codes == (PitConstraintCode.PROHIBITED_PIT_LAP,)

    assert result.violations[0].race_lap == 30


def test_pit_window_violation():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        permitted_pit_windows=(PitWindow(35, 40),),
    )

    assert result.violation_codes == (PitConstraintCode.PIT_WINDOW,)


def test_pit_window_boundary():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        permitted_pit_windows=(PitWindow(30, 40),),
    )

    assert result.feasible


def test_multiple_pit_windows():
    result = evaluate(
        make_plan(
            PlannedPitStop(30, "M01"),
            PlannedPitStop(45, "S01"),
        ),
        permitted_pit_windows=(
            PitWindow(25, 35),
            PitWindow(40, 48),
        ),
    )

    assert result.feasible


def test_initial_stint_exemption():
    result = evaluate(
        make_plan(PlannedPitStop(21, "M01")),
        minimum_future_stint_laps=5,
    )

    assert result.feasible


def test_initial_stint_not_exempt():
    result = evaluate(
        make_plan(PlannedPitStop(21, "M01")),
        minimum_future_stint_laps=5,
        exempt_initial_stint=False,
    )

    assert result.violation_codes == (PitConstraintCode.MINIMUM_STINT_LENGTH,)


def test_short_middle_stint():
    result = evaluate(
        make_plan(
            PlannedPitStop(30, "M01"),
            PlannedPitStop(32, "S01"),
        ),
        minimum_future_stint_laps=5,
    )

    assert result.violation_codes == (PitConstraintCode.MINIMUM_STINT_LENGTH,)

    assert result.violations[0].tyre_set_id == "M01"


def test_short_final_stint():
    result = evaluate(
        make_plan(PlannedPitStop(52, "M01")),
        minimum_future_stint_laps=5,
    )

    assert not result.feasible


def test_final_stint_exemption():
    result = evaluate(
        make_plan(PlannedPitStop(52, "M01")),
        minimum_future_stint_laps=5,
        exempt_final_stint=True,
    )

    assert result.feasible


def test_maximum_tyre_age():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        compound_age_limits=(CompoundAgeLimit(HARD, 19),),
    )

    assert result.violation_codes == (PitConstraintCode.MAXIMUM_TYRE_AGE,)

    assert result.violations[0].race_lap == 30


def test_exact_maximum_age_allowed():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        compound_age_limits=(
            CompoundAgeLimit(HARD, 20),
            CompoundAgeLimit(MEDIUM, 23),
        ),
    )

    assert result.feasible


def test_used_replacement_tyre_age():
    result = evaluate(
        make_plan(
            PlannedPitStop(30, "M01"),
            PlannedPitStop(45, "S01"),
        ),
        compound_age_limits=(CompoundAgeLimit(SOFT, 10),),
    )

    assert not result.feasible
    assert result.violations[0].race_lap == 53


def test_already_over_age_limit():
    result = evaluate(
        make_plan(PlannedPitStop(30, "M01")),
        compound_age_limits=(CompoundAgeLimit(HARD, 5),),
    )

    assert result.violations[0].race_lap == 21


def test_multiple_violations_collected():
    result = evaluate(
        make_plan(PlannedPitStop(30, "H02")),
        required_compounds=(SOFT,),
        prohibited_pit_laps=(30,),
        maximum_total_stops=0,
    )

    assert result.violation_count == 4


def test_require_feasible_success():
    result = evaluate(make_plan(PlannedPitStop(30, "M01")))

    result.require_feasible()


def test_require_feasible_failure():
    with pytest.raises(
        PitConstraintError,
        match="infeasible",
    ):
        evaluate(make_plan()).require_feasible()


def test_batch_evaluation():
    evaluator = PitStrategyFeasibilityEvaluator()

    plans = (
        make_plan(),
        make_plan(PlannedPitStop(30, "M01")),
    )

    results = evaluator.evaluate_many(plans)

    assert tuple(result.feasible for result in results) == (False, True)


def test_feasible_plan_filtering():
    evaluator = PitStrategyFeasibilityEvaluator()

    valid = make_plan(PlannedPitStop(30, "M01"))

    assert evaluator.feasible_plans((make_plan(), valid)) == (valid,)


def test_empty_batch():
    assert PitStrategyFeasibilityEvaluator().evaluate_many(()) == ()


def test_invalid_batch():
    with pytest.raises(PitConstraintError):
        PitStrategyFeasibilityEvaluator().evaluate_many([])


def test_invalid_violation_code():
    with pytest.raises(PitConstraintError):
        PitConstraintViolation("invalid", "Invalid")


def test_empty_violation_message():
    with pytest.raises(PitConstraintError):
        PitConstraintViolation(
            PitConstraintCode.MINIMUM_STOPS,
            "",
        )


def test_tampered_feasibility_result():
    result = evaluate(make_plan())

    with pytest.raises(PitConstraintError):
        replace(result, violations=())


def test_constraint_fingerprint_order_independent():
    first = PitStrategyConstraints(
        required_compounds=(HARD, SOFT),
        prohibited_pit_laps=(30, 40),
    )

    second = replace(
        first,
        required_compounds=(SOFT, HARD),
        prohibited_pit_laps=(40, 30),
    )

    assert first.fingerprint() == second.fingerprint()


def test_constraint_fingerprint_changes():
    first = PitStrategyConstraints()

    second = replace(
        first,
        maximum_total_stops=3,
    )

    assert first.fingerprint() != second.fingerprint()


def test_feasibility_fingerprint_deterministic():
    plan = make_plan(PlannedPitStop(30, "M01"))

    assert evaluate(plan).fingerprint() == evaluate(plan).fingerprint()


def test_feasibility_evidence_restrictions():
    result = evaluate(make_plan(PlannedPitStop(30, "M01")))

    assert result.feasible
    assert not result.deployment_authorized

    assert result.payload()["regulatory_compliance_certified"] is False

    assert result.payload()["historically_validated"] is False
