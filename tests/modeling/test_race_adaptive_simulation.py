"""Regression tests for adaptive race strategy simulation."""

from dataclasses import replace

import pytest
import test_race_vehicle_simulation as fixtures

from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    PlannedPitStop,
)
from f1_rsai.modeling.race_adaptive_simulation import (
    AdaptiveSimulationEngine,
    AdaptiveSimulationResult,
)
from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyConfig,
    SimulationStrategyStatus,
    apply_strategy_decisions,
    retain_strategy,
)
from f1_rsai.modeling.race_event_simulation import (
    EventSimulationEngine,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventSchedule,
    SimulationIncident,
    SimulationIncidentKind,
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_strategy_optimizer_adapter import (
    simulated_pace_anchor,
    simulated_race_snapshot,
)


def make_engine(
    provider=retain_strategy,
    configuration=None,
):
    return AdaptiveSimulationEngine(
        EventSimulationEngine(fixtures.make_engine()),
        provider,
        configuration,
    )


def make_schedule(*events):
    return SimulationEventSchedule(
        10,
        tuple(events),
    )


def test_retained_strategy():
    state = fixtures.make_state()

    decision = retain_strategy(
        state,
        SimulationRaceEvent(1),
        "D00",
    )

    assert decision.status == SimulationStrategyStatus.RETAINED
    assert not decision.strategy_changed


def test_revised_strategy():
    state = fixtures.make_state()

    decision = replace(
        retain_strategy(
            state,
            SimulationRaceEvent(1),
            "D00",
        ),
        recommended_stops=(PlannedPitStop(4, "D00_HARD"),),
    )

    assert decision.status == SimulationStrategyStatus.REVISED
    assert decision.strategy_changed


def test_unavailable_strategy():
    state = fixtures.make_state()

    decision = replace(
        retain_strategy(
            state,
            SimulationRaceEvent(1),
            "D00",
        ),
        recommended_stops=None,
    )

    assert decision.status == SimulationStrategyStatus.UNAVAILABLE


def test_unavailable_strategy_retains_incumbent():
    state = fixtures.make_state()
    event = SimulationRaceEvent(1)

    decision = replace(
        retain_strategy(state, event, "D00"),
        recommended_stops=None,
    )

    assert (
        apply_strategy_decisions(
            state,
            event,
            (decision,),
        )
        == state
    )


def test_stale_strategy_rejected():
    state = fixtures.make_state()
    event = SimulationRaceEvent(1)

    decision = replace(
        retain_strategy(state, event, "D00"),
        state_fingerprint="a" * 64,
    )

    with pytest.raises(
        RaceSimulationError,
        match="stale state",
    ):
        apply_strategy_decisions(
            state,
            event,
            (decision,),
        )


def test_wrong_event_rejected():
    state = fixtures.make_state()

    decision = retain_strategy(
        state,
        SimulationRaceEvent(1),
        "D00",
    )

    with pytest.raises(
        RaceSimulationError,
        match="another event",
    ):
        apply_strategy_decisions(
            state,
            SimulationRaceEvent(2),
            (decision,),
        )


def test_duplicate_decisions_rejected():
    state = fixtures.make_state()
    event = SimulationRaceEvent(1)

    decision = retain_strategy(
        state,
        event,
        "D00",
    )

    with pytest.raises(RaceSimulationError):
        apply_strategy_decisions(
            state,
            event,
            (decision, decision),
        )


def test_final_lap_stop_rejected():
    state = fixtures.make_state()
    event = SimulationRaceEvent(1)

    decision = replace(
        retain_strategy(state, event, "D00"),
        recommended_stops=(PlannedPitStop(10, "D00_HARD"),),
    )

    with pytest.raises(RaceSimulationError):
        apply_strategy_decisions(
            state,
            event,
            (decision,),
        )


def test_closed_lane_recommendation_rejected():
    state = fixtures.make_state()
    event = SimulationRaceEvent(
        1,
        pit_lane_closed=True,
    )

    decision = replace(
        retain_strategy(state, event, "D00"),
        recommended_stops=(PlannedPitStop(1, "D00_HARD"),),
    )

    with pytest.raises(
        RaceSimulationError,
        match="closed pit lane",
    ):
        apply_strategy_decisions(
            state,
            event,
            (decision,),
        )


def test_complete_adaptive_simulation():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(),
    )

    assert result.race_finished
    assert result.review_count == 30
    assert result.strategy_change_count == 0
    assert result.executed_stop_count == 1


def test_retained_strategy_matches_event_engine():
    state = fixtures.make_state()
    schedule = make_schedule()

    adaptive = make_engine().run(
        state,
        schedule,
    )

    fixed = EventSimulationEngine(fixtures.make_engine()).run(state, schedule)

    assert adaptive.final_state == fixed.final_state


def test_review_interval():
    result = make_engine(
        configuration=SimulationStrategyConfig(
            review_interval_laps=3,
        )
    ).run(
        fixtures.make_state(),
        make_schedule(),
    )

    assert result.review_count == 12


def test_neutralization_triggers_review():
    result = make_engine(
        configuration=SimulationStrategyConfig(
            review_interval_laps=100,
        )
    ).run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(
                3,
                condition=PitTrackCondition.SAFETY_CAR,
            ),
        ),
    )

    assert len(result.transitions[2].decisions) == 3
    assert len(result.transitions[3].decisions) == 3


def test_weather_change_triggers_review():
    result = make_engine(
        configuration=SimulationStrategyConfig(
            review_interval_laps=100,
        )
    ).run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(
                3,
                weather=SimulationWeather.WET,
            ),
        ),
    )

    assert len(result.transitions[2].decisions) == 3
    assert len(result.transitions[3].decisions) == 3


def test_adaptive_stop_revision():
    def provider(state, event, driver_id):
        decision = retain_strategy(
            state,
            event,
            driver_id,
        )

        if driver_id == "D00" and event.race_lap == 2:
            return replace(
                decision,
                recommended_stops=(PlannedPitStop(3, "D00_HARD"),),
            )

        return decision

    result = make_engine(provider).run(
        fixtures.make_state(),
        make_schedule(),
    )

    assert result.strategy_change_count == 1

    assert result.final_state.entry_for("D00").executed_stops == (PlannedPitStop(3, "D00_HARD"),)


def test_closed_lane_stop_rescheduled():
    def provider(state, event, driver_id):
        decision = retain_strategy(
            state,
            event,
            driver_id,
        )

        if driver_id == "D00" and event.pit_lane_closed:
            return replace(
                decision,
                recommended_stops=(PlannedPitStop(6, "D00_HARD"),),
            )

        return decision

    result = make_engine(provider).run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(
                5,
                pit_lane_closed=True,
            ),
        ),
    )

    assert result.strategy_change_count == 1

    assert result.final_state.entry_for("D00").executed_stops == (PlannedPitStop(6, "D00_HARD"),)


def test_retiring_driver_not_reviewed():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(
                3,
                incidents=(
                    SimulationIncident(
                        "D00",
                        SimulationIncidentKind.MECHANICAL,
                        retirement=True,
                    ),
                ),
            ),
        ),
    )

    assert len(result.transitions[2].decisions) == 2
    assert result.review_count == 22


def test_review_budget_rejected():
    engine = make_engine(
        configuration=SimulationStrategyConfig(
            maximum_reviews=2,
        )
    )

    with pytest.raises(
        RaceSimulationError,
        match="budget exceeded",
    ):
        engine.run(
            fixtures.make_state(),
            make_schedule(),
        )


def test_budget_checked_before_callbacks():
    calls = []

    def provider(state, event, driver_id):
        calls.append(driver_id)

        return retain_strategy(
            state,
            event,
            driver_id,
        )

    engine = make_engine(
        provider,
        SimulationStrategyConfig(
            maximum_reviews=2,
        ),
    )

    with pytest.raises(RaceSimulationError):
        engine.run(
            fixtures.make_state(),
            make_schedule(),
        )

    assert not calls


def test_shared_strategy_snapshot():
    observed = []

    def provider(state, event, driver_id):
        observed.append(state.fingerprint())

        return retain_strategy(
            state,
            event,
            driver_id,
        )

    state = fixtures.make_state()

    make_engine(provider).step(
        state,
        SimulationRaceEvent(1),
    )

    assert observed == [state.fingerprint()] * 3


def test_wrong_provider_driver_rejected():
    def provider(state, event, driver_id):
        return retain_strategy(
            state,
            event,
            "D02",
        )

    with pytest.raises(
        RaceSimulationError,
        match="wrong driver",
    ):
        make_engine(provider).step(
            fixtures.make_state(),
            SimulationRaceEvent(1),
        )


def test_deterministic_replay():
    state = fixtures.make_state()
    schedule = make_schedule()

    first = make_engine().run(state, schedule)
    second = make_engine().run(state, schedule)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_partial_simulation():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(),
        maximum_steps=3,
    )

    assert not result.race_finished
    assert result.review_count == 9


def test_zero_step_budget():
    state = fixtures.make_state()

    result = make_engine().run(
        state,
        make_schedule(),
        maximum_steps=0,
    )

    assert result.final_state == state
    assert result.review_count == 0


def test_discontinuous_history_rejected():
    state = fixtures.make_state()
    schedule = make_schedule()

    result = make_engine().run(
        state,
        schedule,
    )

    with pytest.raises(RaceSimulationError):
        AdaptiveSimulationResult(
            state,
            schedule,
            result.configuration,
            result.transitions[1:],
        )


def test_tampered_revision_rejected():
    transition = make_engine().step(
        fixtures.make_state(),
        SimulationRaceEvent(1),
    )

    entry = replace(
        transition.revised_state.entries[0],
        planned_stops=(),
    )

    revised = replace(
        transition.revised_state,
        entries=(
            entry,
            *transition.revised_state.entries[1:],
        ),
    )

    with pytest.raises(RaceSimulationError):
        replace(
            transition,
            revised_state=revised,
        )


def test_model_derived_anchor():
    state = fixtures.make_engine().step(fixtures.make_state()).after

    anchor = simulated_pace_anchor(
        state,
        "D00",
        fixtures.make_vehicle_config(),
    )

    assert anchor.driver_id == "D00"
    assert anchor.race_lap == 1
    assert anchor.tyre_age_laps == 1

    assert anchor.lap_time_seconds == pytest.approx(90.0 + 0.08 + 0.0005 + 16.2 * 0.035)


def test_initial_anchor_rejected():
    with pytest.raises(RaceSimulationError):
        simulated_pace_anchor(
            fixtures.make_state(),
            "D00",
            fixtures.make_vehicle_config(),
        )


def test_simulated_snapshot():
    state = fixtures.make_engine().step(fixtures.make_state()).after

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    assert snapshot.race_state.completed_laps == 1
    assert snapshot.race_state.scheduled_laps == 10
    assert snapshot.race_state.current_tyre.age_laps == 1

    assert snapshot.elapsed_time_seconds == (state.race.driver_for("D00").elapsed_time_seconds)


def test_post_pit_anchor_uses_new_tyre():
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=5,
        )
        .final_state
    )

    vehicle = state.entry_for("D00").vehicle

    assert vehicle.tyre.age_laps == 0
    assert vehicle.tyre.compound == fixtures.HARD

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    assert snapshot.race_state.current_tyre.age_laps == 0

    with pytest.raises(
        RaceSimulationError,
        match="Fresh tyre",
    ):
        simulated_pace_anchor(
            state,
            "D00",
            fixtures.make_vehicle_config(),
        )


def test_post_pit_anchor_recovers_after_first_lap():
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=6,
        )
        .final_state
    )

    vehicle = state.entry_for("D00").vehicle

    anchor = simulated_pace_anchor(
        state,
        "D00",
        fixtures.make_vehicle_config(),
    )

    assert vehicle.tyre.compound == fixtures.HARD
    assert vehicle.tyre.age_laps == 1
    assert anchor.race_lap == 6
    assert anchor.tyre_age_laps == 1


def test_fitted_agent_fresh_tyre_returns_unavailable():
    from types import SimpleNamespace

    from f1_rsai.modeling.race_strategy_optimizer_adapter import (
        SimulationFittedStrategyAgent,
    )

    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=5,
        )
        .final_state
    )

    class GuardedFactory:
        optimization_configuration = SimpleNamespace(
            allow_remounting=False,
        )

        def optimizer(self, context):
            pytest.fail("Unsupported fresh-tyre anchor reached optimizer.")

    agent = SimulationFittedStrategyAgent(
        GuardedFactory(),
        fixtures.make_vehicle_config(),
    )

    decision = agent(
        state,
        SimulationRaceEvent(6),
        "D00",
    )

    assert decision.status == SimulationStrategyStatus.UNAVAILABLE
    assert decision.recommended_stops is None
    assert "Fresh tyre" in decision.reason
    assert decision.forecast_fingerprint is None

    assert (
        apply_strategy_decisions(
            state,
            SimulationRaceEvent(6),
            (decision,),
        )
        == state
    )


def test_deployment_boundary():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(),
    )

    assert not result.deployment_authorized


def test_snapshot_excludes_mounted_tyre_after_pit():
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=5,
        )
        .final_state
    )

    entry = state.entry_for("D00")
    mounted = entry.vehicle.tyre

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    assert snapshot.race_state.current_tyre == mounted

    assert mounted.set_id not in {tyre.set_id for tyre in snapshot.inventory.sets}

    assert snapshot.inventory.sets == tuple(
        tyre for tyre in entry.inventory.sets if tyre.set_id != mounted.set_id
    )


def test_snapshot_preserves_remaining_available_inventory():
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=5,
        )
        .final_state
    )

    entry = state.entry_for("D00")

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    assert snapshot.inventory.available_sets == tuple(
        tyre for tyre in entry.inventory.available_sets if tyre.set_id != entry.vehicle.tyre.set_id
    )


def test_snapshot_does_not_mutate_simulation_inventory():
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=5,
        )
        .final_state
    )

    original_fingerprint = state.fingerprint()

    simulated_race_snapshot(
        state,
        "D00",
    )

    assert state.fingerprint() == original_fingerprint


def test_post_pit_snapshot_preserves_physical_state():
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=5,
        )
        .final_state
    )

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    assert snapshot.race_state.completed_laps == 5
    assert snapshot.race_state.completed_pit_stops == 1
    assert snapshot.race_state.current_tyre.age_laps == 0

    assert snapshot.elapsed_time_seconds == (state.race.driver_for("D00").elapsed_time_seconds)


def test_snapshot_recovers_after_first_post_pit_lap():
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=6,
        )
        .final_state
    )

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    anchor = simulated_pace_anchor(
        state,
        "D00",
        fixtures.make_vehicle_config(),
    )

    assert snapshot.race_state.completed_laps == 6
    assert snapshot.race_state.completed_pit_stops == 1

    assert snapshot.race_state.current_tyre.age_laps == 1
    assert anchor.tyre_age_laps == 1

    assert anchor.race_lap == (snapshot.race_state.completed_laps)


def test_snapshot_compound_history_contains_mounted_compound():
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=5,
        )
        .final_state
    )

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    assert snapshot.race_state.current_tyre.compound in (snapshot.race_state.used_compounds)


def test_starting_compound_history_preserved():
    state = fixtures.make_state()

    entry = state.entry_for("D00")

    assert entry.used_compounds == (entry.vehicle.tyre.compound,)


def test_compound_history_survives_pit_stop():
    initial = fixtures.make_state()

    starting_compound = initial.entry_for("D00").vehicle.tyre.compound

    state = (
        fixtures.make_engine()
        .run(
            initial,
            maximum_steps=5,
        )
        .final_state
    )

    entry = state.entry_for("D00")

    assert entry.used_compounds == (
        starting_compound,
        entry.vehicle.tyre.compound,
    )


def test_optimizer_receives_complete_compound_history():
    initial = fixtures.make_state()

    starting_compound = initial.entry_for("D00").vehicle.tyre.compound

    state = (
        fixtures.make_engine()
        .run(
            initial,
            maximum_steps=6,
        )
        .final_state
    )

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    assert set(snapshot.race_state.used_compounds) == {
        starting_compound,
        state.entry_for("D00").vehicle.tyre.compound,
    }


def test_compound_history_persists_until_race_finish():
    initial = fixtures.make_state()

    starting_compound = initial.entry_for("D00").vehicle.tyre.compound

    result = fixtures.make_engine().run(initial)

    entry = result.final_state.entry_for("D00")

    assert starting_compound in entry.used_compounds
    assert entry.vehicle.tyre.compound in entry.used_compounds


def test_compound_history_in_vehicle_payload():
    entry = fixtures.make_state().entry_for("D00")

    assert entry.payload()["used_compounds"] == [
        entry.vehicle.tyre.compound.value,
    ]


def test_duplicate_compound_history_rejected():
    entry = fixtures.make_state().entry_for("D00")

    with pytest.raises(RaceSimulationError):
        replace(
            entry,
            used_compounds=(
                entry.vehicle.tyre.compound,
                entry.vehicle.tyre.compound,
            ),
        )


def test_missing_executed_compound_history_rejected():
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=5,
        )
        .final_state
    )

    entry = state.entry_for("D00")

    with pytest.raises(RaceSimulationError):
        replace(
            entry,
            used_compounds=(),
        )


def test_adaptive_simulation_preserves_compound_history():
    initial = fixtures.make_state()

    starting_compound = initial.entry_for("D00").vehicle.tyre.compound

    result = make_engine().run(
        initial,
        make_schedule(),
    )

    entry = result.final_state.entry_for("D00")

    assert starting_compound in entry.used_compounds
    assert entry.vehicle.tyre.compound in entry.used_compounds
