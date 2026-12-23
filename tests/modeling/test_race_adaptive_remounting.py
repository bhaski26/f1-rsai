"""Adaptive fitted optimization with physical remounting policies."""

from dataclasses import replace

import pytest
import test_race_fitted_strategy_factory as strategy_fixtures
import test_race_vehicle_inventory as inventory_fixtures
import test_race_vehicle_simulation as vehicle_fixtures

from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PlannedPitStop,
)
from f1_rsai.modeling.pit_tyre_inventory import PitInventoryPolicy
from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyStatus,
    apply_strategy_decisions,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_simulation_events import SimulationRaceEvent
from f1_rsai.modeling.race_strategy_optimizer_adapter import (
    simulated_race_snapshot,
)


def make_factory(*, remounting=True, maximum_age=40):
    factory = strategy_fixtures.make_factory()

    return replace(
        factory,
        optimization_configuration=replace(
            factory.optimization_configuration,
            allow_remounting=remounting,
            maximum_remount_age_laps=maximum_age,
            maximum_stops=2,
        ),
    )


def make_initial_state(*, maximum_age=40):
    state = inventory_fixtures.make_remount_state(
        maximum_age=maximum_age,
    )

    policy = PitInventoryPolicy(
        allow_remounting=True,
        maximum_remount_age_laps=maximum_age,
    )

    return replace(
        state,
        entries=tuple(
            replace(
                entry,
                inventory_policy=policy,
            )
            for entry in state.entries
        ),
    )


def make_state(*, completed_laps=5, maximum_age=40):
    state = make_initial_state(
        maximum_age=maximum_age,
    )

    factory = make_factory(
        maximum_age=maximum_age,
    )

    return (
        factory.race_factory.vehicle_engine()
        .run(
            state,
            maximum_steps=completed_laps,
        )
        .final_state
    )


def test_remounting_agent_construction():
    agent = make_factory().strategy_agent()

    assert agent.factory.optimization_configuration.allow_remounting


def test_removed_tyre_available_to_optimizer():
    state = make_state()

    entry = state.entry_for("D00")

    original = make_initial_state().entry_for("D00").vehicle.tyre

    removed = entry.inventory.set_for(original.set_id)

    assert removed.available
    assert removed.age_laps == original.age_laps + 5


def test_adaptive_remounting_review():
    state = make_state()

    event = SimulationRaceEvent(race_lap=6)

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    assert decision.status in {
        SimulationStrategyStatus.RETAINED,
        SimulationStrategyStatus.REVISED,
    }

    assert decision.forecast_fingerprint is not None


def test_adaptive_remounting_preserves_physical_state():
    state = make_state()

    event = SimulationRaceEvent(race_lap=6)

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    revised = apply_strategy_decisions(
        state,
        event,
        (decision,),
    )

    before = state.entry_for("D00")
    after = revised.entry_for("D00")

    assert before.vehicle == after.vehicle
    assert before.inventory == after.inventory
    assert before.executed_stops == after.executed_stops
    assert before.inventory_policy == after.inventory_policy


def test_adaptive_remounting_plan_is_physically_valid():
    state = make_state()

    event = SimulationRaceEvent(race_lap=6)

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    assert decision.recommended_stops is not None

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    plan = PitStrategyPlan(
        race_state=snapshot.race_state,
        inventory=snapshot.inventory,
        stops=decision.recommended_stops,
        allow_remounting=True,
        maximum_remount_age_laps=40,
    )

    assert plan.allow_remounting


def test_remounting_policy_mismatch_rejected():
    state = make_state()

    event = SimulationRaceEvent(race_lap=6)

    with pytest.raises(
        RaceSimulationError,
        match="remounting policies differ",
    ):
        make_factory(remounting=False).strategy_agent()(
            state,
            event,
            "D00",
        )


def test_optimizer_cannot_enable_unavailable_remounting():
    state = (
        vehicle_fixtures.make_engine()
        .run(
            vehicle_fixtures.make_state(),
            maximum_steps=3,
        )
        .final_state
    )

    event = SimulationRaceEvent(race_lap=4)

    with pytest.raises(
        RaceSimulationError,
        match="remounting policies differ",
    ):
        make_factory().strategy_agent()(
            state,
            event,
            "D00",
        )


def test_remount_age_policy_mismatch_rejected():
    state = make_state(maximum_age=40)

    event = SimulationRaceEvent(race_lap=6)

    with pytest.raises(
        RaceSimulationError,
        match="remount age limits differ",
    ):
        make_factory(maximum_age=30).strategy_agent()(
            state,
            event,
            "D00",
        )


def test_matching_remount_age_policy_accepted():
    state = make_state(maximum_age=6)

    event = SimulationRaceEvent(race_lap=6)

    decision = make_factory(maximum_age=6).strategy_agent()(
        state,
        event,
        "D00",
    )

    assert decision.forecast_fingerprint is not None


def test_snapshot_excludes_currently_mounted_set():
    state = make_state()

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    mounted_id = snapshot.race_state.current_tyre.set_id

    assert all(tyre.set_id != mounted_id for tyre in snapshot.inventory.sets)


def test_snapshot_preserves_removed_tyre_age():
    state = make_state()

    original = make_initial_state().entry_for("D00").vehicle.tyre

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    removed = snapshot.inventory.set_for(original.set_id)

    assert removed.age_laps == original.age_laps + 5
    assert removed.available


def test_adaptive_remounting_reproducibility():
    state = make_state()

    event = SimulationRaceEvent(race_lap=6)

    agent = make_factory().strategy_agent()

    first = agent(state, event, "D00")
    second = agent(state, event, "D00")

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_adaptive_remounting_does_not_mutate_input():
    state = make_state()

    before = state.fingerprint()

    make_factory().strategy_agent()(
        state,
        SimulationRaceEvent(race_lap=6),
        "D00",
    )

    assert state.fingerprint() == before


def test_adaptive_remounting_respects_pit_lane_closure():
    state = make_state()

    event = SimulationRaceEvent(
        race_lap=6,
        pit_lane_closed=True,
    )

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    if decision.recommended_stops is not None:
        assert all(stop.pit_lap != event.race_lap for stop in decision.recommended_stops)


@pytest.mark.parametrize(
    "completed_laps",
    [3, 5, 6, 8],
)
def test_strategy_review_across_remounting_lifecycle(
    completed_laps,
):
    state = make_state(
        completed_laps=completed_laps,
    )

    event = SimulationRaceEvent(race_lap=completed_laps + 1)

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    assert decision.status in {
        SimulationStrategyStatus.RETAINED,
        SimulationStrategyStatus.REVISED,
    }

    assert decision.forecast_fingerprint is not None


def test_remounted_tyre_age_preserved_in_snapshot():
    state = make_state(completed_laps=8)

    original = make_initial_state().entry_for("D00").vehicle.tyre

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    mounted = snapshot.race_state.current_tyre

    assert mounted.set_id == original.set_id
    assert mounted.age_laps == original.age_laps + 5


def test_removed_set_can_be_planned_for_remount():
    state = make_state()

    original = make_initial_state().entry_for("D00").vehicle.tyre

    snapshot = simulated_race_snapshot(
        state,
        "D00",
    )

    plan = PitStrategyPlan(
        race_state=snapshot.race_state,
        inventory=snapshot.inventory,
        stops=(
            PlannedPitStop(
                pit_lap=8,
                tyre_set_id=original.set_id,
            ),
        ),
        allow_remounting=True,
        maximum_remount_age_laps=40,
    )

    replacements = plan.replacement_tyres()

    assert replacements[0].set_id == original.set_id
    assert replacements[0].age_laps == original.age_laps + 5


def test_selected_strategy_can_complete_physical_race():
    state = make_state()

    factory = make_factory()

    event = SimulationRaceEvent(race_lap=6)

    decision = factory.strategy_agent()(
        state,
        event,
        "D00",
    )

    assert decision.recommended_stops is not None

    revised = apply_strategy_decisions(
        state,
        event,
        (decision,),
    )

    result = factory.race_factory.vehicle_engine().run(revised)

    assert result.race_finished

    final = result.final_state.entry_for("D00")

    initial = state.entry_for("D00")

    initial_ids = {
        initial.vehicle.tyre.set_id,
        *(tyre.set_id for tyre in initial.inventory.sets),
    }

    final_ids = {
        final.vehicle.tyre.set_id,
        *(tyre.set_id for tyre in final.inventory.sets),
    }

    assert initial_ids == final_ids


def test_remounting_policy_influences_forecast_provenance():
    first_state = make_state(maximum_age=40)
    second_state = make_state(maximum_age=30)

    event = SimulationRaceEvent(race_lap=6)

    first = make_factory(maximum_age=40).strategy_agent()(
        first_state,
        event,
        "D00",
    )

    second = make_factory(maximum_age=30).strategy_agent()(
        second_state,
        event,
        "D00",
    )

    assert first.forecast_fingerprint is not None
    assert second.forecast_fingerprint is not None

    assert first.forecast_fingerprint != second.forecast_fingerprint


def test_factory_fingerprint_distinguishes_remounting_policy():
    enabled = make_factory(remounting=True)
    disabled = make_factory(remounting=False)

    assert enabled.fingerprint() != disabled.fingerprint()
