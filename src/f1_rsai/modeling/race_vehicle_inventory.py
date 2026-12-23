"""Shared physical inventory operations for vehicle simulation."""

from dataclasses import replace

from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
    PitInventoryState,
    PitTyreInventoryEngine,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)


def synchronize_vehicle_inventory(
    inventory: StrategyTyreInventory,
    mounted: StrategyTyreSet,
) -> StrategyTyreInventory:
    """Synchronize the mounted record without ageing off-car tyres."""

    if mounted.available:
        raise RaceSimulationError("Mounted tyre cannot be available.")

    records = []

    for tyre in inventory.sets:
        if tyre.set_id != mounted.set_id:
            records.append(tyre)
            continue

        if tyre.compound != mounted.compound:
            raise RaceSimulationError("Mounted tyre compound mismatch.")

        if tyre.available:
            raise RaceSimulationError("Mounted tyre cannot be available in inventory.")

        records.append(mounted)

    return StrategyTyreInventory(tuple(records))


def off_car_inventory(
    inventory: StrategyTyreInventory,
    mounted: StrategyTyreSet,
) -> StrategyTyreInventory:
    """Return the Phase 6 representation of physical inventory."""

    synchronized = synchronize_vehicle_inventory(
        inventory,
        mounted,
    )

    return StrategyTyreInventory(
        tuple(tyre for tyre in synchronized.sets if tyre.set_id != mounted.set_id)
    )


def exchange_vehicle_inventory(
    inventory: StrategyTyreInventory,
    mounted: StrategyTyreSet,
    replacement_set_id: str,
    policy: PitInventoryPolicy,
) -> tuple[StrategyTyreSet, StrategyTyreInventory]:
    """Exchange physical sets using Phase 6 availability semantics."""

    if replacement_set_id == mounted.set_id:
        raise RaceSimulationError("Cannot remount the currently mounted tyre.")

    synchronized = synchronize_vehicle_inventory(
        inventory,
        mounted,
    )

    replacement = synchronized.set_for(replacement_set_id)

    if not replacement.available:
        raise RaceSimulationError("Replacement tyre is unavailable.")

    removed = replace(
        mounted,
        available=(policy.allow_remounting and mounted.age_laps < policy.maximum_remount_age_laps),
    )

    next_mounted = replace(
        replacement,
        available=False,
    )

    records = {tyre.set_id: tyre for tyre in synchronized.sets}

    original_ids = {
        *records,
        mounted.set_id,
    }

    records[removed.set_id] = removed
    records[next_mounted.set_id] = next_mounted

    if set(records) != original_ids:
        raise RaceSimulationError("Physical tyre inventory conservation failed.")

    next_inventory = StrategyTyreInventory(
        tuple(records[identifier] for identifier in sorted(records))
    )

    return next_mounted, next_inventory


def validate_vehicle_future_stops(
    *,
    driver_id: str,
    circuit_id: str,
    completed_laps: int,
    scheduled_laps: int,
    mounted: StrategyTyreSet,
    inventory: StrategyTyreInventory,
    used_compounds: tuple[TyreDegradationCompound, ...],
    completed_pit_stops: int,
    stops: tuple[PlannedPitStop, ...],
    policy: PitInventoryPolicy,
) -> PitStrategyPlan:
    """Validate the complete future physical tyre allocation."""

    race_state = PitRaceState(
        driver_id=driver_id,
        circuit_id=circuit_id,
        completed_laps=completed_laps,
        scheduled_laps=scheduled_laps,
        current_tyre=mounted,
        used_compounds=used_compounds,
        completed_pit_stops=completed_pit_stops,
    )

    return PitStrategyPlan(
        race_state=race_state,
        inventory=off_car_inventory(
            inventory,
            mounted,
        ),
        stops=stops,
        allow_remounting=policy.allow_remounting,
        maximum_remount_age_laps=(policy.maximum_remount_age_laps),
    )


def project_vehicle_inventory(
    plan: PitStrategyPlan,
) -> PitInventoryState:
    """Project inventory through every future stop and race completion."""

    engine = PitTyreInventoryEngine(
        PitInventoryPolicy(
            allow_remounting=plan.allow_remounting,
            maximum_remount_age_laps=(plan.maximum_remount_age_laps),
        )
    )

    state = PitInventoryState(
        plan.race_state,
        plan.inventory,
    )

    for stop in plan.stops:
        state = engine.pit(
            state,
            pit_lap=stop.pit_lap,
            replacement_set_id=stop.tyre_set_id,
        ).after

    return engine.advance(
        state,
        completed_laps=plan.race_state.scheduled_laps,
    )
