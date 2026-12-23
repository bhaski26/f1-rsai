"""Verify dynamic strategy stability and forced recommendation changes."""

from f1_rsai.modeling.pit_dynamic_replanning import (
    PitDynamicReplanner,
    PitReplanningCandidate,
    PitReplanningConfig,
    PitReplanningStatus,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateEngine,
    PitObservedUpdate,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    PitTrackCondition,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_strategy_revision import (
    PitStrategyReconciler,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)

CONTEXT = "a" * 64
FORECAST = "b" * 64


def main() -> None:
    hard = TyreDegradationCompound.HARD

    mounted = StrategyTyreSet(
        "H01",
        hard,
        10,
        available=False,
    )

    inventory = StrategyTyreInventory(
        (
            StrategyTyreSet("H02", hard, 0),
            StrategyTyreSet("H03", hard, 3),
        )
    )

    snapshot = PitRaceSnapshot(
        race_state=PitRaceState(
            driver_id="D00",
            circuit_id="circuit_a",
            completed_laps=20,
            scheduled_laps=30,
            current_tyre=mounted,
            used_compounds=(hard,),
        ),
        inventory=inventory,
        elapsed_time_seconds=1800.0,
    )

    previous_plan = PitStrategyPlan(
        snapshot.race_state,
        snapshot.inventory,
        (
            PlannedPitStop(21, "H02"),
            PlannedPitStop(25, "H03"),
        ),
    )

    transition = PitDynamicStateEngine().advance(
        snapshot,
        PitObservedUpdate(
            completed_laps=21,
            elapsed_time_seconds=1910.0,
            track_condition=PitTrackCondition.GREEN,
            executed_stops=(PlannedPitStop(21, "H02"),),
        ),
    )

    revision = PitStrategyReconciler().reconcile(
        previous_plan,
        transition,
    )

    continuation = revision.continuation

    if continuation is None:
        raise RuntimeError("Expected a valid continuation strategy.")

    alternative = PitStrategyPlan(
        transition.after.race_state,
        transition.after.inventory,
        (PlannedPitStop(26, "H03"),),
    )

    incumbent = PitReplanningCandidate(
        continuation,
        830.0,
        FORECAST,
        CONTEXT,
    )

    def decision_for(score: float):
        candidate = PitReplanningCandidate(
            alternative,
            score,
            FORECAST,
            CONTEXT,
        )

        return PitDynamicReplanner(
            lambda _: candidate,
            lambda _: incumbent,
            CONTEXT,
            PitReplanningConfig(0.5),
        ).replan(
            transition.after,
            continuation=continuation,
        )

    small_improvement = decision_for(829.8)
    large_improvement = decision_for(828.0)

    forced = PitDynamicReplanner(
        lambda _: PitReplanningCandidate(
            alternative,
            835.0,
            FORECAST,
            CONTEXT,
        ),
        lambda _: None,
        CONTEXT,
    ).replan(
        transition.after,
        previous_strategy_available=True,
    )

    checks = (
        (
            "Race advanced by one lap",
            transition.laps_advanced == 1,
        ),
        (
            "Elapsed race time reconciled",
            transition.elapsed_delta_seconds == 110.0,
        ),
        (
            "Executed pit stop recorded",
            transition.executed_stop_count == 1,
        ),
        (
            "Mounted tyre identity updated",
            transition.after.race_state.current_tyre.set_id == "H02",
        ),
        (
            "Fresh tyre age preserved",
            transition.after.race_state.current_tyre.age_laps == 0,
        ),
        (
            "Executed planned stop matched",
            len(revision.matched_stops) == 1,
        ),
        (
            "Future stop preserved",
            continuation.stops == (PlannedPitStop(25, "H03"),),
        ),
        (
            "Small improvement retains incumbent",
            small_improvement.status == PitReplanningStatus.RETAINED,
        ),
        (
            "Meaningful improvement changes strategy",
            large_improvement.status == PitReplanningStatus.IMPROVED,
        ),
        (
            "Selected score improvement",
            large_improvement.realized_score_improvement_seconds == 2.0,
        ),
        (
            "Unavailable incumbent forces replacement",
            forced.status == PitReplanningStatus.FORCED,
        ),
        (
            "Deployment evidence boundary",
            not large_improvement.deployment_authorized,
        ),
    )

    print("=" * 76)
    print("F1-RSAI | PHASE 6.11 | DYNAMIC STRATEGY REPLANNING")
    print("=" * 76)

    print(
        "Completed laps: "
        f"{snapshot.race_state.completed_laps} -> "
        f"{transition.after.race_state.completed_laps}"
    )

    print(
        "Mounted tyre: "
        f"{snapshot.race_state.current_tyre.set_id} -> "
        f"{transition.after.race_state.current_tyre.set_id}"
    )

    print(f"Executed stops: {transition.executed_stop_count}")

    print("-" * 76)

    print("Small improvement: " f"{small_improvement.status.value}")

    print("Large improvement: " f"{large_improvement.status.value}")

    print("Unavailable incumbent: " f"{forced.status.value}")

    print("-" * 76)

    for name, passed in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    passed_count = sum(passed for _, passed in checks)

    print("=" * 76)

    print(f"Verification: {passed_count}/{len(checks)} passed")

    print("Evidence: SYNTHETIC")
    print("Live race validation: NOT ESTABLISHED")
    print("Deployment authorized: NO")

    if passed_count != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
