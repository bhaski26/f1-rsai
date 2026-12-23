"""Regression tests for integrated vehicle and traffic simulation."""

from dataclasses import replace
from math import fsum

import pytest
import test_pit_race_time as pit_fixtures

from f1_rsai.modeling.pit_strategy_contract import (
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationConfig,
    RaceSimulationError,
    RaceSimulationState,
    SimulationDriverState,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_traffic import (
    SimulationTrafficConfig,
    SimulationTrafficModel,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationCompoundProfile,
    SimulationVehicleConfig,
    SimulationVehicleModel,
    SimulationVehicleState,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    SimulationVehicleEntry,
    VehicleSimulationEngine,
    VehicleSimulationResult,
    VehicleSimulationState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)

SOFT = TyreDegradationCompound.SOFT
MEDIUM = TyreDegradationCompound.MEDIUM
HARD = TyreDegradationCompound.HARD


def make_vehicle_config():
    return SimulationVehicleConfig(
        compound_profiles=(
            SimulationCompoundProfile(SOFT, -1.0, 0.15, 0.001),
            SimulationCompoundProfile(MEDIUM, 0.0, 0.08, 0.0005),
            SimulationCompoundProfile(HARD, 0.5, 0.04),
        )
    )


def make_vehicle(
    driver_id="D00",
    fuel=18.0,
    age=0,
    compound=MEDIUM,
    reference=90.0,
):
    return SimulationVehicleState(
        driver_id=driver_id,
        tyre=StrategyTyreSet(
            f"{driver_id}_START",
            compound,
            age,
            False,
        ),
        fuel_kg=fuel,
        reference_lap_time_seconds=reference,
    )


def make_state(with_stop=True):
    race = RaceSimulationState(
        RaceSimulationConfig(
            circuit_id="circuit_a",
            scheduled_laps=10,
        ),
        (
            SimulationDriverState("D00", 1),
            SimulationDriverState("D01", 2),
            SimulationDriverState("D02", 3),
        ),
    )

    entries = []

    for index, driver in enumerate(race.drivers):
        identity = driver.driver_id

        replacement = StrategyTyreSet(
            f"{identity}_HARD",
            HARD,
            0,
        )

        stops = (PlannedPitStop(5, replacement.set_id),) if with_stop and index == 0 else ()

        entries.append(
            SimulationVehicleEntry(
                vehicle=make_vehicle(
                    driver_id=identity,
                    reference=90.0 + index * 0.3,
                ),
                inventory=StrategyTyreInventory((replacement,)),
                planned_stops=stops,
            )
        )

    return VehicleSimulationState(
        race,
        tuple(entries),
    )


def make_engine():
    return VehicleSimulationEngine(
        SimulationVehicleModel(make_vehicle_config()),
        pit_fixtures.make_pit_loss(),
    )


def test_fuel_consumption():
    result = SimulationVehicleModel(make_vehicle_config()).advance(make_vehicle())

    assert result.after.fuel_kg == pytest.approx(16.2)
    assert result.fuel_consumed_kg == pytest.approx(1.8)


def test_tyre_age_progression():
    result = SimulationVehicleModel(make_vehicle_config()).advance(make_vehicle(age=7))

    assert result.after.tyre.age_laps == 8


def test_degradation_increases_with_age():
    model = SimulationVehicleModel(make_vehicle_config())

    fresh = model.advance(make_vehicle(age=0))
    used = model.advance(make_vehicle(age=10))

    assert used.degradation_seconds > fresh.degradation_seconds


def test_fuel_mass_changes_pace():
    model = SimulationVehicleModel(make_vehicle_config())

    heavy = model.advance(make_vehicle(fuel=50.0))
    light = model.advance(make_vehicle(fuel=20.0))

    assert (heavy.driving_time_seconds - light.driving_time_seconds) == pytest.approx(30.0 * 0.035)


def test_compound_changes_pace():
    model = SimulationVehicleModel(make_vehicle_config())

    soft = model.advance(make_vehicle(compound=SOFT))
    hard = model.advance(make_vehicle(compound=HARD))

    assert (hard.driving_time_seconds - soft.driving_time_seconds) == pytest.approx(1.5)


def test_component_accounting():
    lap = SimulationVehicleModel(make_vehicle_config()).advance(make_vehicle(age=10))

    assert lap.driving_time_seconds == pytest.approx(
        lap.before.reference_lap_time_seconds
        + lap.compound_offset_seconds
        + lap.degradation_seconds
        + lap.fuel_effect_seconds
    )


def test_insufficient_fuel_rejected():
    model = SimulationVehicleModel(make_vehicle_config())

    with pytest.raises(
        RaceSimulationError,
        match="Insufficient fuel",
    ):
        model.advance(make_vehicle(fuel=1.0))


def test_excess_fuel_rejected():
    model = SimulationVehicleModel(make_vehicle_config())

    with pytest.raises(
        RaceSimulationError,
        match="maximum fuel",
    ):
        model.advance(make_vehicle(fuel=111.0))


def test_incomplete_compound_profiles():
    configuration = make_vehicle_config()

    with pytest.raises(RaceSimulationError):
        replace(
            configuration,
            compound_profiles=configuration.compound_profiles[:-1],
        )


def test_duplicate_compound_profiles():
    configuration = make_vehicle_config()

    with pytest.raises(RaceSimulationError):
        replace(
            configuration,
            compound_profiles=(
                *configuration.compound_profiles,
                configuration.compound_profiles[0],
            ),
        )


def test_initial_traffic_has_no_artificial_loss():
    result = SimulationTrafficModel().evaluate(make_state().race)

    assert all(exposure.loss_seconds == 0.0 for exposure in result.exposures)


def test_shared_field_traffic():
    race = make_state().race

    race = replace(
        race,
        drivers=tuple(
            replace(
                driver,
                completed_laps=1,
                elapsed_time_seconds=90.0 + index * 0.5,
            )
            for index, driver in enumerate(race.drivers)
        ),
    )

    result = SimulationTrafficModel().evaluate(race)

    assert result.exposure_for("D00").loss_seconds == 0.0

    assert result.exposure_for("D01").loss_seconds == pytest.approx(0.6)

    assert result.exposure_for("D02").loss_seconds == pytest.approx(0.6)

    assert result.exposure_for("D02").ahead_driver_id == "D01"


def test_traffic_outside_threshold():
    race = make_state().race

    race = replace(
        race,
        drivers=tuple(
            replace(
                driver,
                completed_laps=1,
                elapsed_time_seconds=90.0 + index * 5.0,
            )
            for index, driver in enumerate(race.drivers)
        ),
    )

    result = SimulationTrafficModel().evaluate(race)

    assert all(exposure.loss_seconds == 0.0 for exposure in result.exposures)


def test_traffic_order_independence():
    race = make_engine().step(make_state()).after.race

    model = SimulationTrafficModel()

    first = model.evaluate(race)

    second = model.evaluate(
        replace(
            race,
            drivers=tuple(reversed(race.drivers)),
        )
    )

    assert first.fingerprint() == second.fingerprint()


def test_zero_traffic_configuration():
    race = make_engine().step(make_state()).after.race

    model = SimulationTrafficModel(SimulationTrafficConfig(maximum_following_loss_seconds=0.0))

    assert all(item.loss_seconds == 0.0 for item in model.evaluate(race).exposures)


def test_integrated_single_step():
    transition = make_engine().step(make_state())

    assert transition.after.race.revision == 1
    assert len(transition.laps) == 3

    for entry in transition.after.entries:
        assert entry.vehicle.tyre.age_laps == 1
        assert entry.vehicle.fuel_kg == pytest.approx(16.2)


def test_complete_simulation():
    result = make_engine().run(make_state())

    assert result.race_finished
    assert len(result.transitions) == 10


def test_pit_stop_executes_on_scheduled_lap():
    result = make_engine().run(make_state())

    executed = [
        lap
        for transition in result.transitions
        for lap in transition.laps
        if lap.executed_stop is not None
    ]

    assert len(executed) == 1
    assert executed[0].driver_id == "D00"
    assert executed[0].race_lap == 5
    assert executed[0].pit_loss_seconds == pytest.approx(21.0)


def test_pit_lap_uses_old_tyre():
    result = make_engine().run(make_state())

    lap = next(lap for lap in result.transitions[4].laps if lap.driver_id == "D00")

    assert lap.dynamics.before.tyre.compound == MEDIUM
    assert lap.dynamics.after.tyre.age_laps == 5


def test_replacement_tyre_starts_next_lap():
    result = make_engine().run(make_state())

    lap = next(lap for lap in result.transitions[5].laps if lap.driver_id == "D00")

    assert lap.dynamics.before.tyre.compound == HARD
    assert lap.dynamics.before.tyre.age_laps == 0


def test_final_tyre_age():
    result = make_engine().run(make_state())

    entry = result.final_state.entry_for("D00")

    assert entry.vehicle.tyre.compound == HARD
    assert entry.vehicle.tyre.age_laps == 5


def test_replacement_inventory_consumed():
    result = make_engine().run(make_state())

    entry = result.final_state.entry_for("D00")

    assert not entry.inventory.available_sets
    assert not entry.planned_stops
    assert len(entry.executed_stops) == 1


def test_no_stop_strategy():
    result = make_engine().run(make_state(with_stop=False))

    assert all(
        lap.executed_stop is None and lap.pit_loss_seconds == 0.0
        for transition in result.transitions
        for lap in transition.laps
    )


def test_fuel_conservation():
    result = make_engine().run(make_state())

    for entry in result.final_state.entries:
        assert entry.vehicle.fuel_kg == pytest.approx(
            0.0,
            abs=1e-9,
        )


def test_absolute_time_conservation():
    result = make_engine().run(make_state())

    for driver in result.final_state.race.drivers:
        total = fsum(
            lap.total_time_seconds
            for transition in result.transitions
            for lap in transition.laps
            if lap.driver_id == driver.driver_id
        )

        assert driver.elapsed_time_seconds == pytest.approx(total)


def test_deterministic_replay():
    state = make_state()

    first = make_engine().run(state)
    second = make_engine().run(state)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_integrated_order_independence():
    state = make_state()

    reordered = replace(
        state,
        race=replace(
            state.race,
            drivers=tuple(reversed(state.race.drivers)),
        ),
        entries=tuple(reversed(state.entries)),
    )

    assert make_engine().run(state).fingerprint() == make_engine().run(reordered).fingerprint()


def test_partial_simulation():
    result = make_engine().run(
        make_state(),
        maximum_steps=3,
    )

    assert not result.race_finished
    assert len(result.transitions) == 3


def test_zero_step_budget():
    state = make_state()

    result = make_engine().run(
        state,
        maximum_steps=0,
    )

    assert result.final_state == state


@pytest.mark.parametrize(
    "budget",
    [-1, True, 1.5],
)
def test_invalid_step_budget(budget):
    with pytest.raises(RaceSimulationError):
        make_engine().run(
            make_state(),
            maximum_steps=budget,
        )


def test_inactive_vehicle_unchanged():
    state = make_state()

    state = replace(
        state,
        race=replace(
            state.race,
            drivers=(
                state.race.drivers[0],
                state.race.drivers[1],
                replace(
                    state.race.drivers[2],
                    status=SimulationDriverStatus.RETIRED,
                ),
            ),
        ),
    )

    result = make_engine().run(state)

    assert result.final_state.entry_for("D02") == state.entry_for("D02")


def test_missing_vehicle_rejected():
    state = make_state()

    with pytest.raises(RaceSimulationError):
        replace(
            state,
            entries=state.entries[:-1],
        )


def test_final_lap_stop_rejected():
    state = make_state()

    entry = replace(
        state.entries[0],
        planned_stops=(PlannedPitStop(10, "D00_HARD"),),
    )

    with pytest.raises(RaceSimulationError):
        replace(
            state,
            entries=(entry, *state.entries[1:]),
        )


def test_duplicate_tyre_allocation_rejected():
    entry = make_state().entries[0]

    with pytest.raises(RaceSimulationError):
        replace(
            entry,
            planned_stops=(
                PlannedPitStop(3, "D00_HARD"),
                PlannedPitStop(5, "D00_HARD"),
            ),
        )


def test_unavailable_replacement_rejected():
    entry = make_state().entries[0]

    with pytest.raises(TyreDegradationError):
        replace(
            entry,
            inventory=StrategyTyreInventory(
                tuple(replace(tyre, available=False) for tyre in entry.inventory.sets)
            ),
        )


def test_transition_missing_lap_rejected():
    transition = make_engine().step(make_state())

    with pytest.raises(RaceSimulationError):
        replace(
            transition,
            laps=transition.laps[:-1],
        )


def test_discontinuous_history_rejected():
    state = make_state()

    result = make_engine().run(state)

    with pytest.raises(RaceSimulationError):
        VehicleSimulationResult(
            state,
            result.transitions[1:],
        )


def test_completed_race_rejected():
    result = make_engine().run(make_state())

    with pytest.raises(RaceSimulationError):
        make_engine().step(result.final_state)


def test_deployment_boundary():
    result = make_engine().run(make_state())

    assert not result.deployment_authorized
