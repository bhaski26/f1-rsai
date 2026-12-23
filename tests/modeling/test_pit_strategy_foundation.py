"""Pit-stop strategy foundation and race-lap boundary tests."""

from dataclasses import FrozenInstanceError, replace

import pytest

from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyError,
    PitStrategyObjective,
    PitStrategyPlan,
    PitTrackCondition,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_strategy_stints import (
    StrategyStint,
    StrategyStintSchedule,
    build_strategy_stints,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT
WET = TyreDegradationCompound.WET


def make_tyre():
    return StrategyTyreSet("H01", HARD, 10, False)


def make_state():
    return PitRaceState(
        driver_id="D00",
        circuit_id="suzuka",
        completed_laps=20,
        scheduled_laps=53,
        current_tyre=make_tyre(),
        used_compounds=(HARD,),
    )


def make_inventory():
    return StrategyTyreInventory(
        (
            StrategyTyreSet("M01", MEDIUM, 0),
            StrategyTyreSet("S01", SOFT, 3),
            StrategyTyreSet("H02", HARD, 0, False),
        )
    )


def make_plan(*stops):
    return PitStrategyPlan(
        race_state=make_state(),
        inventory=make_inventory(),
        stops=tuple(stops),
    )


def test_error_inheritance():
    assert issubclass(PitStrategyError, TyreDegradationError)


def test_fresh_tyre():
    assert StrategyTyreSet("M01", MEDIUM, 0).fresh


def test_used_tyre():
    assert not make_tyre().fresh


@pytest.mark.parametrize("identifier", ["", " ", " H01", "H01 "])
def test_invalid_tyre_identifier(identifier):
    with pytest.raises(PitStrategyError):
        StrategyTyreSet(identifier, HARD, 0)


@pytest.mark.parametrize("age", [-1, 1.5, True])
def test_invalid_tyre_age(age):
    with pytest.raises(TyreDegradationError):
        StrategyTyreSet("H01", HARD, age)


def test_unsupported_compound():
    with pytest.raises(PitStrategyError):
        StrategyTyreSet("W01", WET, 0)


def test_invalid_compound_type():
    with pytest.raises(PitStrategyError):
        StrategyTyreSet("H01", "hard", 0)


def test_invalid_availability():
    with pytest.raises(PitStrategyError):
        StrategyTyreSet("H01", HARD, 0, 1)


def test_tyre_immutable():
    tyre = make_tyre()

    with pytest.raises(FrozenInstanceError):
        tyre.age_laps = 20


def test_race_remaining_laps():
    state = make_state()

    assert state.remaining_laps == 33
    assert state.next_lap == 21
    assert not state.race_finished


def test_finished_race():
    state = replace(make_state(), completed_laps=53)

    assert state.remaining_laps == 0
    assert state.next_lap is None
    assert state.race_finished


@pytest.mark.parametrize(
    "changes",
    [
        {"completed_laps": -1},
        {"completed_laps": 54},
        {"scheduled_laps": 0},
        {"completed_pit_stops": -1},
        {"completed_pit_stops": 21},
        {"driver_id": ""},
        {"circuit_id": ""},
        {"used_compounds": ()},
        {"used_compounds": (MEDIUM,)},
        {"used_compounds": (HARD, HARD)},
        {"used_compounds": (HARD, MEDIUM)},
        {"used_compounds": (HARD, WET)},
        {"used_compounds": [HARD]},
        {"track_condition": "green"},
        {"current_tyre": None},
    ],
)
def test_invalid_race_state(changes):
    with pytest.raises(TyreDegradationError):
        replace(make_state(), **changes)


def test_mounted_tyre_cannot_be_available():
    with pytest.raises(PitStrategyError):
        replace(
            make_state(),
            current_tyre=replace(make_tyre(), available=True),
        )


def test_track_condition_preserved():
    state = replace(
        make_state(),
        track_condition=PitTrackCondition.SAFETY_CAR,
    )

    assert state.payload()["track_condition"] == "safety_car"


def test_available_inventory():
    inventory = make_inventory()

    assert len(inventory.available_sets) == 2
    assert inventory.set_for("M01").compound == MEDIUM
    assert inventory.available_for(HARD) == ()


def test_compound_inventory():
    inventory = make_inventory()

    assert len(inventory.available_for(MEDIUM)) == 1
    assert len(inventory.available_for(SOFT)) == 1


def test_unknown_tyre_set():
    with pytest.raises(PitStrategyError):
        make_inventory().set_for("UNKNOWN")


def test_duplicate_inventory():
    tyre = StrategyTyreSet("M01", MEDIUM, 0)

    with pytest.raises(PitStrategyError):
        StrategyTyreInventory((tyre, tyre))


def test_empty_inventory():
    assert StrategyTyreInventory(()).available_sets == ()


def test_invalid_inventory_entry():
    with pytest.raises(PitStrategyError):
        StrategyTyreInventory((None,))


def test_inventory_order_independent_fingerprint():
    inventory = make_inventory()

    reversed_inventory = StrategyTyreInventory(tuple(reversed(inventory.sets)))

    assert inventory.fingerprint() == reversed_inventory.fingerprint()


def test_no_stop_plan():
    plan = make_plan()

    assert plan.future_pit_stops == 0
    assert plan.total_pit_stops == 0
    assert plan.final_compounds == (HARD,)


def test_one_stop_plan():
    plan = make_plan(PlannedPitStop(30, "M01"))

    assert plan.future_pit_stops == 1
    assert plan.total_pit_stops == 1
    assert plan.final_compounds == (HARD, MEDIUM)


def test_two_stop_plan():
    plan = make_plan(
        PlannedPitStop(30, "M01"),
        PlannedPitStop(45, "S01"),
    )

    assert plan.future_pit_stops == 2
    assert plan.final_compounds == (HARD, MEDIUM, SOFT)


@pytest.mark.parametrize("lap", [1, 19, 20, 53, 54])
def test_invalid_pit_lap(lap):
    with pytest.raises(PitStrategyError):
        make_plan(PlannedPitStop(lap, "M01"))


@pytest.mark.parametrize("lap", [0, -1, 1.5, True])
def test_invalid_stop_contract(lap):
    with pytest.raises(TyreDegradationError):
        PlannedPitStop(lap, "M01")


def test_duplicate_stop_lap():
    with pytest.raises(PitStrategyError):
        make_plan(
            PlannedPitStop(30, "M01"),
            PlannedPitStop(30, "S01"),
        )


def test_unordered_stops():
    with pytest.raises(PitStrategyError):
        make_plan(
            PlannedPitStop(40, "M01"),
            PlannedPitStop(30, "S01"),
        )


def test_reused_tyre_set():
    with pytest.raises(PitStrategyError):
        make_plan(
            PlannedPitStop(30, "M01"),
            PlannedPitStop(40, "M01"),
        )


def test_unavailable_tyre_set():
    with pytest.raises(PitStrategyError):
        make_plan(PlannedPitStop(30, "H02"))


def test_unknown_planned_tyre():
    with pytest.raises(PitStrategyError):
        make_plan(PlannedPitStop(30, "UNKNOWN"))


def test_mounted_tyre_in_inventory():
    with pytest.raises(PitStrategyError):
        PitStrategyPlan(
            make_state(),
            StrategyTyreInventory((make_tyre(),)),
        )


def test_invalid_objective():
    with pytest.raises(PitStrategyError):
        replace(make_plan(), objective="minimum_race_time")


def test_objective_changes_fingerprint():
    plan = make_plan()

    changed = replace(
        plan,
        objective=PitStrategyObjective.RISK_ADJUSTED_RACE_TIME,
    )

    assert plan.fingerprint() != changed.fingerprint()


def test_strategy_fingerprint_deterministic():
    first = make_plan(PlannedPitStop(30, "M01"))
    second = make_plan(PlannedPitStop(30, "M01"))

    assert first.fingerprint() == second.fingerprint()
    assert len(first.fingerprint()) == 64


def test_strategy_fingerprint_changes_with_pit_lap():
    first = make_plan(PlannedPitStop(30, "M01"))
    second = make_plan(PlannedPitStop(31, "M01"))

    assert first.fingerprint() != second.fingerprint()


def test_strategy_not_deployment_authorized():
    plan = make_plan()

    assert not plan.deployment_authorized
    assert plan.payload()["deployment_authorized"] is False


def test_no_stop_stint():
    stints = build_strategy_stints(make_plan())

    assert len(stints) == 1
    assert stints[0].start_lap == 21
    assert stints[0].end_lap == 53
    assert stints[0].lap_count == 33
    assert stints[0].first_lap_tyre_age == 11
    assert stints[0].final_tyre_age == 43


def test_one_stop_stints():
    plan = make_plan(PlannedPitStop(30, "M01"))
    first, second = build_strategy_stints(plan)

    assert (first.start_lap, first.end_lap) == (21, 30)
    assert (second.start_lap, second.end_lap) == (31, 53)
    assert first.final_tyre_age == 20
    assert second.first_lap_tyre_age == 1
    assert second.final_tyre_age == 23


def test_two_stop_stints():
    plan = make_plan(
        PlannedPitStop(30, "M01"),
        PlannedPitStop(45, "S01"),
    )

    first, second, third = build_strategy_stints(plan)

    assert first.lap_count == 10
    assert second.lap_count == 15
    assert third.lap_count == 8
    assert third.first_lap_tyre_age == 4
    assert third.final_tyre_age == 11


def test_stint_lap_partition():
    plan = make_plan(
        PlannedPitStop(30, "M01"),
        PlannedPitStop(45, "S01"),
    )

    stints = build_strategy_stints(plan)

    laps = [lap for stint in stints for lap in range(stint.start_lap, stint.end_lap + 1)]

    assert laps == list(range(21, 54))


def test_earliest_future_stop():
    plan = make_plan(PlannedPitStop(21, "M01"))
    first, second = build_strategy_stints(plan)

    assert first.lap_count == 1
    assert second.start_lap == 22


def test_latest_future_stop():
    plan = make_plan(PlannedPitStop(52, "M01"))
    first, second = build_strategy_stints(plan)

    assert first.end_lap == 52
    assert second.lap_count == 1
    assert second.start_lap == 53


def test_finished_race_has_no_future_stints():
    plan = replace(
        make_plan(),
        race_state=replace(make_state(), completed_laps=53),
    )

    assert build_strategy_stints(plan) == ()


def test_stint_age_at_lap():
    stint = StrategyStint(21, 30, make_tyre())

    assert stint.tyre_age_at(21) == 11
    assert stint.tyre_age_at(25) == 15
    assert stint.tyre_age_at(30) == 20


@pytest.mark.parametrize("lap", [20, 31, 0])
def test_stint_age_outside_domain(lap):
    stint = StrategyStint(21, 30, make_tyre())

    with pytest.raises(TyreDegradationError):
        stint.tyre_age_at(lap)


def test_invalid_stint_boundary():
    with pytest.raises(PitStrategyError):
        StrategyStint(30, 21, make_tyre())


def test_schedule_total_laps():
    schedule = StrategyStintSchedule.from_plan(make_plan(PlannedPitStop(30, "M01")))

    assert schedule.total_laps == 33


def test_schedule_stint_lookup():
    schedule = StrategyStintSchedule.from_plan(make_plan(PlannedPitStop(30, "M01")))

    assert schedule.stint_for(30).tyre.compound == HARD
    assert schedule.stint_for(31).tyre.compound == MEDIUM


def test_schedule_lookup_outside_domain():
    schedule = StrategyStintSchedule.from_plan(make_plan())

    with pytest.raises(PitStrategyError):
        schedule.stint_for(20)


def test_schedule_rejects_tampered_stints():
    plan = make_plan()

    with pytest.raises(PitStrategyError):
        StrategyStintSchedule(plan, ())


def test_schedule_fingerprint_deterministic():
    plan = make_plan(PlannedPitStop(30, "M01"))

    first = StrategyStintSchedule.from_plan(plan)
    second = StrategyStintSchedule.from_plan(plan)

    assert first.fingerprint() == second.fingerprint()


def test_schedule_fingerprint_changes():
    first = StrategyStintSchedule.from_plan(make_plan(PlannedPitStop(30, "M01")))

    second = StrategyStintSchedule.from_plan(make_plan(PlannedPitStop(31, "M01")))

    assert first.fingerprint() != second.fingerprint()
