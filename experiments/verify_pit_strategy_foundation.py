"""Offline verification of the pit-stop strategy foundation."""

from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_strategy_stints import (
    StrategyStintSchedule,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT


def main() -> int:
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
        )
    )

    scenarios = {
        "NO_STOP": (),
        "ONE_STOP": (PlannedPitStop(30, "M01"),),
        "TWO_STOP": (
            PlannedPitStop(30, "M01"),
            PlannedPitStop(45, "S01"),
        ),
    }

    print("=" * 72)
    print("F1-RSAI PHASE 6.1 - PIT STRATEGY FOUNDATION")
    print("=" * 72)

    print(f"Driver: {state.driver_id}")
    print(f"Circuit: {state.circuit_id}")
    print(f"Completed laps: {state.completed_laps}")
    print(f"Scheduled laps: {state.scheduled_laps}")
    print(f"Remaining laps: {state.remaining_laps}")

    passed = 0

    for name, stops in scenarios.items():
        plan = PitStrategyPlan(
            race_state=state,
            inventory=inventory,
            stops=stops,
        )

        schedule = StrategyStintSchedule.from_plan(plan)

        print()
        print(name)
        print("-" * 72)

        for index, stint in enumerate(schedule.stints, start=1):
            print(
                f"Stint {index}: "
                f"laps {stint.start_lap}-{stint.end_lap}, "
                f"compound={stint.tyre.compound.value}, "
                f"set={stint.tyre.set_id}, "
                f"age={stint.first_lap_tyre_age}"
                f"-{stint.final_tyre_age}"
            )

        assert schedule.total_laps == state.remaining_laps
        passed += 1

        assert len(schedule.stints) == len(stops) + 1
        passed += 1

        laps = [
            lap for stint in schedule.stints for lap in range(stint.start_lap, stint.end_lap + 1)
        ]

        assert laps == list(range(state.completed_laps + 1, state.scheduled_laps + 1))
        passed += 1

        assert schedule.fingerprint() == (StrategyStintSchedule.from_plan(plan).fingerprint())
        passed += 1

        assert not plan.deployment_authorized
        passed += 1

        print(f"Total future laps: {schedule.total_laps}")
        print(f"Future pit stops: {plan.future_pit_stops}")
        print(f"Strategy fingerprint: {plan.fingerprint()}")
        print(f"Schedule fingerprint: {schedule.fingerprint()}")
        print("Status: PASS")

    print()
    print("=" * 72)
    print(f"VERIFICATION: {passed}/15 CHECKS PASSED")
    print("Historical strategy acceptance: NOT ESTABLISHED")
    print("Deployment authorization: NOT GRANTED")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
