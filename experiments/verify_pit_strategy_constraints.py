"""Offline verification of strategy feasibility and tyre inventory."""

from f1_rsai.modeling.pit_strategy_constraints import (
    CompoundAgeLimit,
    PitConstraintCode,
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
    PitStrategyFeasibilityEvaluator,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
    PitInventoryState,
    PitTyreInventoryEngine,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT


def main() -> int:
    print("=" * 72)
    print("F1-RSAI PHASE 6.3 - STRATEGY CONSTRAINTS AND INVENTORY")
    print("=" * 72)

    state = PitRaceState(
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

    inventory = StrategyTyreInventory(
        (
            StrategyTyreSet("M01", MEDIUM, 0),
            StrategyTyreSet("S01", SOFT, 3),
            StrategyTyreSet("H02", HARD, 0),
        )
    )

    constraints = PitStrategyConstraints(
        minimum_distinct_compounds=2,
        maximum_total_stops=2,
        minimum_future_stint_laps=5,
        compound_age_limits=(
            CompoundAgeLimit(HARD, 35),
            CompoundAgeLimit(MEDIUM, 30),
            CompoundAgeLimit(SOFT, 20),
        ),
        prohibited_pit_laps=(35,),
        permitted_pit_windows=(PitWindow(25, 48),),
    )

    evaluator = PitStrategyFeasibilityEvaluator(constraints)

    scenarios = (
        ("NO_STOP", (), False),
        (
            "ONE_STOP",
            (PlannedPitStop(30, "M01"),),
            True,
        ),
        (
            "TWO_STOP",
            (
                PlannedPitStop(30, "M01"),
                PlannedPitStop(45, "S01"),
            ),
            True,
        ),
        (
            "SAME_COMPOUND",
            (PlannedPitStop(30, "H02"),),
            False,
        ),
        (
            "PROHIBITED_LAP",
            (PlannedPitStop(35, "M01"),),
            False,
        ),
        (
            "OUTSIDE_WINDOW",
            (PlannedPitStop(49, "M01"),),
            False,
        ),
    )

    passed = 0
    feasible_count = 0

    for name, stops, expected in scenarios:
        plan = PitStrategyPlan(
            race_state=state,
            inventory=inventory,
            stops=stops,
        )

        result = evaluator.evaluate(plan)

        print()
        print(name)
        print("-" * 72)
        print(f"Feasible: {result.feasible}")
        print(f"Violations: {result.violation_count}")

        for violation in result.violations:
            print(f"  {violation.code.value}: " f"{violation.message}")

        assert result.feasible is expected
        passed += 1

        assert result.fingerprint() == (evaluator.evaluate(plan).fingerprint())
        passed += 1

        assert not result.deployment_authorized
        passed += 1

        if result.feasible:
            feasible_count += 1

        if name == "NO_STOP":
            assert PitConstraintCode.MINIMUM_COMPOUNDS in result.violation_codes
            assert PitConstraintCode.MAXIMUM_TYRE_AGE in result.violation_codes
            passed += 2

    assert feasible_count == 2
    passed += 1

    print()
    print("PHYSICAL TYRE INVENTORY")
    print("-" * 72)

    initial = PitInventoryState(
        race_state=state,
        inventory=inventory,
    )

    engine = PitTyreInventoryEngine()

    first = engine.pit(
        initial,
        pit_lap=30,
        replacement_set_id="M01",
    )

    second = engine.pit(
        first.after,
        pit_lap=45,
        replacement_set_id="S01",
    )

    assert first.removed_tyre.age_laps == 20
    passed += 1

    assert first.mounted_tyre.age_laps == 0
    passed += 1

    assert second.removed_tyre.age_laps == 15
    passed += 1

    assert second.mounted_tyre.age_laps == 3
    passed += 1

    assert second.after.total_tyre_sets == 4
    passed += 1

    assert second.after.race_state.completed_pit_stops == 2
    passed += 1

    assert not first.removed_tyre_reusable
    passed += 1

    finished = engine.advance(
        second.after,
        completed_laps=53,
    )

    assert finished.race_state.current_tyre.age_laps == 11
    passed += 1

    print(f"Initial physical tyre sets: {initial.total_tyre_sets}")
    print(f"Final physical tyre sets: {finished.total_tyre_sets}")
    print(f"Completed pit stops: {finished.race_state.completed_pit_stops}")
    print(f"Final tyre age: {finished.race_state.current_tyre.age_laps}")

    print()
    print("OPTIONAL REMOUNTING")
    print("-" * 72)

    remount_engine = PitTyreInventoryEngine(PitInventoryPolicy(allow_remounting=True))

    removed = remount_engine.pit(
        initial,
        pit_lap=30,
        replacement_set_id="M01",
    )

    remounted = remount_engine.pit(
        removed.after,
        pit_lap=40,
        replacement_set_id="H01",
    )

    assert removed.removed_tyre_reusable
    passed += 1

    assert remounted.mounted_tyre.age_laps == 20
    passed += 1

    assert remounted.after.total_tyre_sets == 4
    passed += 1

    remount_finished = remount_engine.advance(
        remounted.after,
        completed_laps=53,
    )

    assert remount_finished.race_state.current_tyre.age_laps == 33
    passed += 1

    print(f"Remounted set: {remounted.mounted_tyre.set_id}")
    print(f"Preserved age: {remounted.mounted_tyre.age_laps}")
    print("Final accumulated age: " f"{remount_finished.race_state.current_tyre.age_laps}")

    print()
    print("=" * 72)
    print(f"VERIFICATION: {passed}/33 CHECKS PASSED")
    print("Regulatory compliance certification: NOT ESTABLISHED")
    print("Historical strategy acceptance: NOT ESTABLISHED")
    print("Deployment authorization: NOT GRANTED")
    print("=" * 72)

    assert passed == 33

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
