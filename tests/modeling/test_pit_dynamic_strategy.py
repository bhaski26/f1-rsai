"""Verify observation-driven strategy replanning and decision history."""

from dataclasses import replace

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_decision_history import (
    PitDecisionHistory,
)
from f1_rsai.modeling.pit_dynamic_replanning import (
    PitDeterministicReplanningAdapter,
    PitDynamicReplanner,
    PitReplanningCandidate,
    PitReplanningConfig,
    PitReplanningStatus,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateEngine,
    PitDynamicStateError,
    PitObservedUpdate,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_dynamic_strategy import (
    PitDynamicStrategyEngine,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PitTrackCondition,
    PlannedPitStop,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_strategy_revision import (
    PitRevisionStatus,
    PitStrategyReconciler,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)

CONTEXT = "a" * 64
FORECAST = "b" * 64


@pytest.fixture
def hierarchy():
    return race_time_fixtures.hierarchy.__wrapped__()


def make_snapshot():
    plan = race_time_fixtures.make_plan()

    return PitRaceSnapshot(
        plan.race_state,
        plan.inventory,
        elapsed_time_seconds=1800.0,
    )


def make_update(
    completed_laps=21,
    elapsed_time_seconds=1890.0,
    condition=PitTrackCondition.GREEN,
    stops=(),
):
    return PitObservedUpdate(
        completed_laps=completed_laps,
        elapsed_time_seconds=elapsed_time_seconds,
        track_condition=condition,
        executed_stops=stops,
    )


def make_plan(snapshot, stops=()):
    return PitStrategyPlan(
        snapshot.race_state,
        snapshot.inventory,
        stops,
    )


def make_candidate(
    plan,
    score,
    context=CONTEXT,
):
    return PitReplanningCandidate(
        plan,
        score,
        FORECAST,
        context,
    )


@pytest.fixture
def snapshot():
    return make_snapshot()


def test_snapshot_identity(snapshot):
    assert snapshot.revision == 0
    assert not snapshot.race_finished
    assert snapshot.fingerprint() == make_snapshot().fingerprint()


def test_single_lap_advancement(snapshot):
    result = PitDynamicStateEngine().advance(
        snapshot,
        make_update(),
    )

    assert result.laps_advanced == 1
    assert result.elapsed_delta_seconds == 90.0
    assert result.after.revision == 1

    assert (
        result.after.race_state.current_tyre.age_laps
        == snapshot.race_state.current_tyre.age_laps + 1
    )


def test_multiple_lap_advancement(snapshot):
    result = PitDynamicStateEngine().advance(
        snapshot,
        make_update(23, 2070.0),
    )

    assert result.laps_advanced == 3

    assert (
        result.after.race_state.current_tyre.age_laps
        == snapshot.race_state.current_tyre.age_laps + 3
    )


def test_observed_pit_stop(snapshot):
    result = PitDynamicStateEngine().advance(
        snapshot,
        make_update(
            21,
            1910.0,
            stops=(PlannedPitStop(21, "H02"),),
        ),
    )

    assert result.executed_stop_count == 1

    assert result.after.race_state.current_tyre.set_id == "H02"

    assert result.after.race_state.current_tyre.age_laps == 0

    assert (
        result.after.race_state.completed_pit_stops == snapshot.race_state.completed_pit_stops + 1
    )


def test_advance_after_pit_stop(snapshot):
    result = PitDynamicStateEngine().advance(
        snapshot,
        make_update(
            23,
            2090.0,
            stops=(PlannedPitStop(21, "H02"),),
        ),
    )

    assert result.after.race_state.current_tyre.age_laps == 2


def test_multiple_observed_stops(snapshot):
    result = PitDynamicStateEngine().advance(
        snapshot,
        make_update(
            24,
            2200.0,
            stops=(
                PlannedPitStop(21, "H02"),
                PlannedPitStop(23, "M01"),
            ),
        ),
    )

    assert result.executed_stop_count == 2

    assert result.after.race_state.current_tyre.set_id == "M01"

    assert result.after.race_state.current_tyre.age_laps == 1


def test_condition_change_without_lap_advancement(snapshot):
    result = PitDynamicStateEngine().advance(
        snapshot,
        make_update(
            20,
            1800.0,
            PitTrackCondition.SAFETY_CAR,
        ),
    )

    assert result.condition_changed
    assert result.laps_advanced == 0

    assert result.after.race_state.track_condition == PitTrackCondition.SAFETY_CAR


def test_elapsed_time_update(snapshot):
    result = PitDynamicStateEngine().advance(
        snapshot,
        make_update(20, 1810.0),
    )

    assert result.laps_advanced == 0
    assert result.elapsed_delta_seconds == 10.0


@pytest.mark.parametrize(
    ("lap", "elapsed"),
    [
        (19, 1890.0),
        (31, 3000.0),
        (21, 1700.0),
        (21, 1800.0),
        (20, 1800.0),
    ],
)
def test_invalid_observation(snapshot, lap, elapsed):
    with pytest.raises(PitDynamicStateError):
        PitDynamicStateEngine().advance(
            snapshot,
            make_update(lap, elapsed),
        )


def test_stale_executed_stop(snapshot):
    with pytest.raises(PitDynamicStateError):
        PitDynamicStateEngine().advance(
            snapshot,
            make_update(
                stops=(PlannedPitStop(20, "H02"),),
            ),
        )


def test_future_executed_stop():
    with pytest.raises(PitDynamicStateError):
        make_update(
            stops=(PlannedPitStop(22, "H02"),),
        )


def test_duplicate_executed_stop():
    with pytest.raises(PitDynamicStateError):
        make_update(
            stops=(
                PlannedPitStop(21, "H02"),
                PlannedPitStop(21, "M01"),
            ),
        )


def test_final_lap_stop_rejected(snapshot):
    with pytest.raises(PitDynamicStateError):
        PitDynamicStateEngine().advance(
            snapshot,
            make_update(
                30,
                2800.0,
                stops=(PlannedPitStop(30, "H02"),),
            ),
        )


def test_race_completion(snapshot):
    result = PitDynamicStateEngine().advance(
        snapshot,
        make_update(30, 2700.0),
    )

    assert result.after.race_finished

    with pytest.raises(PitDynamicStateError):
        PitDynamicStateEngine().advance(
            result.after,
            make_update(30, 2710.0),
        )


def test_transition_integrity(snapshot):
    result = PitDynamicStateEngine().advance(
        snapshot,
        make_update(),
    )

    with pytest.raises(PitDynamicStateError):
        replace(
            result,
            after=replace(
                result.after,
                revision=99,
            ),
        )


def test_matched_stop_reconciliation(snapshot):
    previous = make_plan(
        snapshot,
        (
            PlannedPitStop(21, "H02"),
            PlannedPitStop(25, "M01"),
        ),
    )

    transition = PitDynamicStateEngine().advance(
        snapshot,
        make_update(
            21,
            1910.0,
            stops=(PlannedPitStop(21, "H02"),),
        ),
    )

    revision = PitStrategyReconciler().reconcile(
        previous,
        transition,
    )

    assert len(revision.matched_stops) == 1
    assert not revision.execution_deviated
    assert revision.status == PitRevisionStatus.CONTINUABLE

    assert revision.continuation is not None

    assert revision.continuation.stops == (PlannedPitStop(25, "M01"),)


def test_missed_stop_reconciliation(snapshot):
    previous = make_plan(
        snapshot,
        (PlannedPitStop(21, "H02"),),
    )

    transition = PitDynamicStateEngine().advance(
        snapshot,
        make_update(),
    )

    revision = PitStrategyReconciler().reconcile(
        previous,
        transition,
    )

    assert len(revision.missed_stops) == 1
    assert revision.execution_deviated
    assert revision.future_stops == ()


def test_unexpected_stop_reconciliation(snapshot):
    previous = make_plan(snapshot)

    transition = PitDynamicStateEngine().advance(
        snapshot,
        make_update(
            21,
            1910.0,
            stops=(PlannedPitStop(21, "H02"),),
        ),
    )

    revision = PitStrategyReconciler().reconcile(
        previous,
        transition,
    )

    assert len(revision.unexpected_stops) == 1
    assert revision.execution_deviated


def test_finished_race_revision(snapshot):
    transition = PitDynamicStateEngine().advance(
        snapshot,
        make_update(30, 2700.0),
    )

    revision = PitStrategyReconciler().reconcile(
        make_plan(snapshot),
        transition,
    )

    assert revision.status == PitRevisionStatus.RACE_FINISHED
    assert revision.continuation is None


def test_initial_recommendation(snapshot):
    candidate = make_candidate(
        make_plan(snapshot),
        900.0,
    )

    decision = PitDynamicReplanner(
        lambda _: candidate,
        lambda _: None,
        CONTEXT,
    ).replan(snapshot)

    assert decision.status == PitReplanningStatus.INITIAL
    assert decision.selected == candidate


@pytest.mark.parametrize(
    ("best_score", "expected_status"),
    [
        (899.8, PitReplanningStatus.RETAINED),
        (899.5, PitReplanningStatus.IMPROVED),
        (899.0, PitReplanningStatus.IMPROVED),
        (900.0, PitReplanningStatus.RETAINED),
        (901.0, PitReplanningStatus.RETAINED),
    ],
)
def test_recommendation_hysteresis(
    snapshot,
    best_score,
    expected_status,
):
    incumbent_plan = make_plan(snapshot)

    alternative_plan = make_plan(
        snapshot,
        (PlannedPitStop(25, "H02"),),
    )

    incumbent = make_candidate(
        incumbent_plan,
        900.0,
    )

    best = make_candidate(
        alternative_plan,
        best_score,
    )

    decision = PitDynamicReplanner(
        lambda _: best,
        lambda _: incumbent,
        CONTEXT,
        PitReplanningConfig(0.5),
    ).replan(
        snapshot,
        continuation=incumbent_plan,
    )

    assert decision.status == expected_status

    expected = best if expected_status == PitReplanningStatus.IMPROVED else incumbent

    assert decision.selected == expected


def test_forced_strategy_change(snapshot):
    best = make_candidate(
        make_plan(snapshot),
        900.0,
    )

    decision = PitDynamicReplanner(
        lambda _: best,
        lambda _: None,
        CONTEXT,
    ).replan(
        snapshot,
        previous_strategy_available=True,
    )

    assert decision.status == PitReplanningStatus.FORCED
    assert decision.strategy_changed


def test_no_feasible_strategy(snapshot):
    decision = PitDynamicReplanner(
        lambda _: None,
        lambda _: None,
        CONTEXT,
    ).replan(snapshot)

    assert decision.status == PitReplanningStatus.NO_FEASIBLE_STRATEGY

    assert decision.selected is None


def test_retain_incumbent_without_alternative(snapshot):
    plan = make_plan(snapshot)
    incumbent = make_candidate(plan, 900.0)

    decision = PitDynamicReplanner(
        lambda _: None,
        lambda _: incumbent,
        CONTEXT,
    ).replan(
        snapshot,
        continuation=plan,
    )

    assert decision.status == PitReplanningStatus.RETAINED
    assert decision.selected == incumbent


def test_stale_continuation_rejected(snapshot):
    updated = (
        PitDynamicStateEngine()
        .advance(
            snapshot,
            make_update(),
        )
        .after
    )

    with pytest.raises(PitDynamicStateError):
        PitDynamicReplanner(
            lambda _: None,
            lambda _: None,
            CONTEXT,
        ).replan(
            updated,
            continuation=make_plan(snapshot),
        )


def test_context_mismatch_rejected(snapshot):
    candidate = make_candidate(
        make_plan(snapshot),
        900.0,
        context="c" * 64,
    )

    with pytest.raises(PitDynamicStateError):
        PitDynamicReplanner(
            lambda _: candidate,
            lambda _: None,
            CONTEXT,
        ).replan(snapshot)


def test_inconsistent_identical_plan_scores(snapshot):
    plan = make_plan(snapshot)

    with pytest.raises(PitDynamicStateError):
        PitDynamicReplanner(
            lambda _: make_candidate(plan, 899.0),
            lambda _: make_candidate(plan, 900.0),
            CONTEXT,
        ).replan(
            snapshot,
            continuation=plan,
        )


def synthetic_factory(snapshot):
    context = degradation_fingerprint(
        {
            "snapshot": snapshot.fingerprint(),
            "model": "synthetic",
        }
    )

    def evaluate(plan):
        score = plan.race_state.remaining_laps * 90.0 + plan.future_pit_stops * 20.0

        return make_candidate(
            plan,
            score,
            context,
        )

    def best(current):
        return evaluate(make_plan(current))

    return PitDynamicReplanner(
        best,
        evaluate,
        context,
    )


def test_history_initialization(snapshot):
    history = PitDynamicStrategyEngine(synthetic_factory).initialize(snapshot)

    assert history.decision_count == 1
    assert history.latest is not None
    assert history.latest.sequence == 0


def test_history_update(snapshot):
    engine = PitDynamicStrategyEngine(synthetic_factory)

    initial = engine.initialize(snapshot)

    updated = engine.update(
        initial,
        make_update(),
    )

    assert initial.decision_count == 1
    assert updated.decision_count == 2

    assert updated.latest is not None
    assert initial.latest is not None

    assert updated.latest.previous_record_fingerprint == initial.latest.fingerprint()

    assert updated.latest.revision is not None


def test_history_replay(snapshot):
    engine = PitDynamicStrategyEngine(synthetic_factory)

    observations = (
        make_update(21, 1890.0),
        make_update(22, 1980.0),
        make_update(23, 2070.0),
    )

    first = engine.replay(
        snapshot,
        observations,
    )

    second = engine.replay(
        snapshot,
        observations,
    )

    assert first.decision_count == 4
    assert first.fingerprint() == second.fingerprint()


def test_history_execution_deviation(snapshot):
    engine = PitDynamicStrategyEngine(synthetic_factory)

    history = engine.replay(
        snapshot,
        (
            make_update(
                21,
                1910.0,
                stops=(PlannedPitStop(21, "H02"),),
            ),
        ),
    )

    assert history.execution_deviation_count == 1
    assert history.executed_stop_count == 1


def test_history_chain_integrity(snapshot):
    engine = PitDynamicStrategyEngine(synthetic_factory)

    history = engine.replay(
        snapshot,
        (make_update(),),
    )

    corrupted = replace(
        history.records[1],
        previous_record_fingerprint="f" * 64,
    )

    with pytest.raises(PitDynamicStateError):
        PitDecisionHistory(
            (
                history.records[0],
                corrupted,
            )
        )


def test_history_requires_initialization():
    engine = PitDynamicStrategyEngine(synthetic_factory)

    with pytest.raises(PitDynamicStateError):
        engine.update(
            PitDecisionHistory(),
            make_update(),
        )


def test_finished_race_skips_optimizer(snapshot):
    calls = []

    def factory(current):
        calls.append(current.revision)
        return synthetic_factory(current)

    engine = PitDynamicStrategyEngine(factory)

    history = engine.replay(
        snapshot,
        (make_update(30, 2700.0),),
    )

    assert calls == [0]

    decision = engine.latest_decision(history)

    assert decision.status == PitReplanningStatus.RACE_FINISHED
    assert decision.selected is None


def test_real_deterministic_replanning_adapter(
    snapshot,
    hierarchy,
):
    optimizer = PitStrategyOptimizer(
        race_time_fixtures.make_evaluator(hierarchy),
        PitOptimizationConfig(
            minimum_stops=0,
            maximum_stops=1,
            minimum_pit_lap=21,
            maximum_pit_lap=23,
            top_k=1,
        ),
    )

    adapter = PitDeterministicReplanningAdapter(
        optimizer,
        CONTEXT,
    )

    decision = adapter.replanner().replan(snapshot)

    direct = optimizer.optimize(
        snapshot.race_state,
        snapshot.inventory,
    )

    assert direct.best_strategy is not None
    assert decision.selected is not None

    assert decision.selected.score_seconds == pytest.approx(
        direct.best_strategy.remaining_race_time_seconds
    )

    assert decision.selected.plan == direct.best_strategy.plan


def test_deployment_boundary(snapshot):
    history = PitDynamicStrategyEngine(synthetic_factory).initialize(snapshot)

    assert history.latest is not None

    assert not history.latest.decision.deployment_authorized

    assert history.payload()["deployment_authorized"] is False
