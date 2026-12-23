"""Physical inventory and remounting integration regression tests."""

from dataclasses import replace

import pytest
import test_race_vehicle_simulation as fixtures

from f1_rsai.modeling.pit_strategy_contract import (
    PlannedPitStop,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
)
from f1_rsai.modeling.race_vehicle_inventory import (
    exchange_vehicle_inventory,
    off_car_inventory,
    project_vehicle_inventory,
    validate_vehicle_future_stops,
)


def make_remount_state(*, maximum_age=40):
    state = fixtures.make_state()

    entry = state.entry_for("D00")

    first_stop = entry.planned_stops[0]

    revised = replace(
        entry,
        inventory_policy=PitInventoryPolicy(
            allow_remounting=True,
            maximum_remount_age_laps=maximum_age,
        ),
        planned_stops=(
            first_stop,
            PlannedPitStop(
                pit_lap=8,
                tyre_set_id=entry.vehicle.tyre.set_id,
            ),
        ),
    )

    return replace(
        state,
        entries=tuple(
            revised if item.vehicle.driver_id == "D00" else item for item in state.entries
        ),
    )


def test_removed_tyre_preserves_completed_wear():
    state = fixtures.make_state()

    original = state.entry_for("D00").vehicle.tyre

    result = fixtures.make_engine().run(
        state,
        maximum_steps=5,
    )

    entry = result.final_state.entry_for("D00")

    removed = entry.inventory.set_for(original.set_id)

    assert removed.age_laps == original.age_laps + 5
    assert not removed.available


def test_mounted_inventory_record_synchronized():
    state = fixtures.make_state()

    result = fixtures.make_engine().run(
        state,
        maximum_steps=7,
    )

    entry = result.final_state.entry_for("D00")

    assert entry.inventory.set_for(entry.vehicle.tyre.set_id) == entry.vehicle.tyre


def test_initial_available_used_tyre_is_permitted():
    state = fixtures.make_state()

    entry = state.entry_for("D00")

    replacement = replace(
        entry.inventory.available_sets[0],
        age_laps=3,
    )

    inventory = StrategyTyreInventory((replacement,))

    mounted, _ = exchange_vehicle_inventory(
        inventory,
        entry.vehicle.tyre,
        replacement.set_id,
        PitInventoryPolicy(),
    )

    assert mounted.age_laps == 3
    assert not mounted.available


def test_actual_vehicle_remount_preserves_age():
    state = make_remount_state()

    original = state.entry_for("D00").vehicle.tyre

    result = fixtures.make_engine().run(
        state,
        maximum_steps=8,
    )

    entry = result.final_state.entry_for("D00")

    assert entry.vehicle.tyre.set_id == original.set_id

    assert entry.vehicle.tyre.age_laps == original.age_laps + 5

    assert len(entry.executed_stops) == 2


def test_remounted_tyre_continues_ageing():
    state = make_remount_state()

    original = state.entry_for("D00").vehicle.tyre

    result = fixtures.make_engine().run(state)

    entry = result.final_state.entry_for("D00")

    assert result.race_finished

    assert entry.vehicle.tyre.age_laps == original.age_laps + 7


def test_removed_set_does_not_age_off_car():
    state = make_remount_state()

    replacement_id = state.entry_for("D00").planned_stops[0].tyre_set_id

    result = fixtures.make_engine().run(state)

    entry = result.final_state.entry_for("D00")

    assert entry.inventory.set_for(replacement_id).age_laps == 3


def test_inventory_conservation_after_remount():
    state = make_remount_state()

    initial = state.entry_for("D00")

    initial_ids = {tyre.set_id for tyre in initial.inventory.sets}

    initial_ids.add(initial.vehicle.tyre.set_id)

    result = fixtures.make_engine().run(state)

    final = result.final_state.entry_for("D00")

    final_ids = {tyre.set_id for tyre in final.inventory.sets}

    final_ids.add(final.vehicle.tyre.set_id)

    assert final_ids == initial_ids


def test_remount_age_limit_matches_phase6():
    with pytest.raises(ValueError):
        make_remount_state(maximum_age=5)


def test_remount_below_age_limit_permitted():
    state = make_remount_state(maximum_age=6)

    assert fixtures.make_engine().run(state).race_finished


def test_off_car_inventory_excludes_mounted_set():
    state = make_remount_state()

    result = fixtures.make_engine().run(
        state,
        maximum_steps=5,
    )

    entry = result.final_state.entry_for("D00")

    inventory = off_car_inventory(
        entry.inventory,
        entry.vehicle.tyre,
    )

    assert all(tyre.set_id != entry.vehicle.tyre.set_id for tyre in inventory.sets)


def test_phase6_projection_matches_actual_simulation():
    state = make_remount_state()

    entry = state.entry_for("D00")

    driver = state.race.driver_for("D00")

    plan = validate_vehicle_future_stops(
        driver_id="D00",
        circuit_id=state.race.configuration.circuit_id,
        completed_laps=driver.completed_laps,
        scheduled_laps=(state.race.configuration.scheduled_laps),
        mounted=entry.vehicle.tyre,
        inventory=entry.inventory,
        used_compounds=entry.used_compounds,
        completed_pit_stops=0,
        stops=entry.planned_stops,
        policy=entry.inventory_policy,
    )

    projected = project_vehicle_inventory(plan)

    actual = fixtures.make_engine().run(state).final_state.entry_for("D00")

    assert projected.race_state.current_tyre == actual.vehicle.tyre

    assert (
        projected.inventory.fingerprint()
        == off_car_inventory(
            actual.inventory,
            actual.vehicle.tyre,
        ).fingerprint()
    )


def test_repeated_simulation_is_deterministic():
    state = make_remount_state()

    engine = fixtures.make_engine()

    first = engine.run(state)
    second = engine.run(state)

    assert first == second

    assert first.fingerprint() == second.fingerprint()


def test_original_state_remains_immutable():
    state = make_remount_state()

    fingerprint = state.fingerprint()

    fixtures.make_engine().run(state)

    assert state.fingerprint() == fingerprint


def test_inventory_policy_changes_state_fingerprint():
    state = fixtures.make_state()

    entry = state.entry_for("D00")

    revised = replace(
        entry,
        inventory_policy=PitInventoryPolicy(
            allow_remounting=True,
        ),
    )

    assert revised.fingerprint() != entry.fingerprint()
