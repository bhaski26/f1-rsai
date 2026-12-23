"""Integrated vehicle, tyre inventory and pit execution simulation."""

from dataclasses import dataclass, replace
from math import isclose

from f1_rsai.modeling.pit_loss_contract import (
    PitLossRequest,
)
from f1_rsai.modeling.pit_loss_model import (
    PitLossModel,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PlannedPitStop,
    StrategyTyreInventory,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    RaceSimulationState,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_engine import (
    RaceSimulationEngine,
    SimulationTransition,
)
from f1_rsai.modeling.race_simulation_traffic import (
    SimulationTrafficModel,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationVehicleLap,
    SimulationVehicleModel,
    SimulationVehicleState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class SimulationVehicleEntry:
    vehicle: SimulationVehicleState
    inventory: StrategyTyreInventory
    planned_stops: tuple[PlannedPitStop, ...] = ()
    executed_stops: tuple[PlannedPitStop, ...] = ()

    used_compounds: tuple[TyreDegradationCompound, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.planned_stops, tuple):
            raise RaceSimulationError("Planned stops must be immutable.")

        if not isinstance(self.executed_stops, tuple):
            raise RaceSimulationError("Executed stops must be immutable.")

        all_stops = self.executed_stops + self.planned_stops

        laps = tuple(stop.pit_lap for stop in all_stops)

        if laps != tuple(sorted(set(laps))):
            raise RaceSimulationError("Pit stops must be unique and chronological.")

        sets = tuple(stop.tyre_set_id for stop in all_stops)

        if len(sets) != len(set(sets)):
            raise RaceSimulationError("Repeated tyre allocation is unsupported.")

        if any(tyre.set_id == self.vehicle.tyre.set_id for tyre in self.inventory.available_sets):
            raise RaceSimulationError("Mounted tyre is available in inventory.")

        for stop in self.planned_stops:
            tyre = self.inventory.set_for(stop.tyre_set_id)

            if not tyre.available:
                raise RaceSimulationError("Planned replacement tyre is unavailable.")

        if not isinstance(self.used_compounds, tuple):
            raise RaceSimulationError("Compound history must be immutable.")

        if not self.used_compounds:
            if self.executed_stops:
                raise RaceSimulationError(
                    "Starting compound history is required " "for a vehicle with executed stops."
                )

            object.__setattr__(
                self,
                "used_compounds",
                (self.vehicle.tyre.compound,),
            )

        if any(
            not isinstance(compound, TyreDegradationCompound) or compound not in DRY_TYRE_COMPOUNDS
            for compound in self.used_compounds
        ):
            raise RaceSimulationError("Invalid compound history.")

        if len(self.used_compounds) != len(set(self.used_compounds)):
            raise RaceSimulationError("Compound history contains duplicates.")

        if self.vehicle.tyre.compound not in self.used_compounds:
            raise RaceSimulationError("Mounted compound missing from history.")

        for stop in self.executed_stops:
            compound = self.inventory.set_for(stop.tyre_set_id).compound

            if compound not in self.used_compounds:
                raise RaceSimulationError("Executed compound missing from history.")

    def payload(self) -> dict[str, object]:
        return {
            "used_compounds": [compound.value for compound in self.used_compounds],
            "vehicle": self.vehicle.fingerprint(),
            "inventory": [
                {
                    "set_id": tyre.set_id,
                    "compound": tyre.compound.value,
                    "age_laps": tyre.age_laps,
                    "available": tyre.available,
                }
                for tyre in sorted(
                    self.inventory.sets,
                    key=lambda item: item.set_id,
                )
            ],
            "planned_stops": [
                {
                    "pit_lap": stop.pit_lap,
                    "tyre_set_id": stop.tyre_set_id,
                }
                for stop in self.planned_stops
            ],
            "executed_stops": [
                {
                    "pit_lap": stop.pit_lap,
                    "tyre_set_id": stop.tyre_set_id,
                }
                for stop in self.executed_stops
            ],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class VehicleSimulationState:
    race: RaceSimulationState
    entries: tuple[SimulationVehicleEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise RaceSimulationError("Vehicle entries must be immutable.")

        identities = tuple(entry.vehicle.driver_id for entry in self.entries)

        expected = {driver.driver_id for driver in self.race.drivers}

        if set(identities) != expected or len(identities) != len(expected):
            raise RaceSimulationError("Vehicle field does not match race field.")

        for entry in self.entries:
            driver = self.race.driver_for(entry.vehicle.driver_id)

            for stop in entry.planned_stops:
                if not (
                    driver.completed_laps < stop.pit_lap < self.race.configuration.scheduled_laps
                ):
                    raise RaceSimulationError("Invalid future pit-stop boundary.")

            if any(stop.pit_lap > driver.completed_laps for stop in entry.executed_stops):
                raise RaceSimulationError("Executed stop belongs to a future lap.")

    def entry_for(
        self,
        driver_id: str,
    ) -> SimulationVehicleEntry:
        for entry in self.entries:
            if entry.vehicle.driver_id == driver_id:
                return entry

        raise RaceSimulationError("Unknown simulation vehicle.")

    def payload(self) -> dict[str, object]:
        return {
            "race": self.race.fingerprint(),
            "entries": [
                entry.payload()
                for entry in sorted(
                    self.entries,
                    key=lambda item: item.vehicle.driver_id,
                )
            ],
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def execute_vehicle_stop(
    entry: SimulationVehicleEntry,
    stop: PlannedPitStop,
) -> SimulationVehicleEntry:
    if not entry.planned_stops or entry.planned_stops[0] != stop:
        raise RaceSimulationError("Pit stop does not match next planned stop.")

    replacement = entry.inventory.set_for(stop.tyre_set_id)

    if not replacement.available:
        raise RaceSimulationError("Replacement tyre is unavailable.")

    inventory = StrategyTyreInventory(
        tuple(
            replace(tyre, available=False) if tyre.set_id == replacement.set_id else tyre
            for tyre in entry.inventory.sets
        )
    )

    return replace(
        entry,
        vehicle=replace(
            entry.vehicle,
            tyre=replace(
                replacement,
                available=False,
            ),
        ),
        inventory=inventory,
        planned_stops=entry.planned_stops[1:],
        used_compounds=tuple(
            dict.fromkeys(
                (
                    *entry.used_compounds,
                    entry.inventory.set_for(stop.tyre_set_id).compound,
                )
            )
        ),
        executed_stops=entry.executed_stops + (stop,),
    )


@dataclass(frozen=True, slots=True)
class VehicleSimulationLap:
    race_lap: int
    dynamics: SimulationVehicleLap
    traffic_loss_seconds: float
    pit_loss_seconds: float = 0.0
    executed_stop: PlannedPitStop | None = None

    def __post_init__(self) -> None:
        if type(self.race_lap) is not int or self.race_lap < 1:
            raise RaceSimulationError("Invalid vehicle lap.")

        validate_finite_number(
            "traffic_loss_seconds",
            self.traffic_loss_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "pit_loss_seconds",
            self.pit_loss_seconds,
        )

        if self.executed_stop is None:
            if self.pit_loss_seconds != 0.0:
                raise RaceSimulationError("Pit loss without an executed stop.")
        elif self.executed_stop.pit_lap != self.race_lap:
            raise RaceSimulationError("Executed stop lap mismatch.")

        validate_finite_number(
            "total_time_seconds",
            self.total_time_seconds,
            minimum=0.001,
        )

    @property
    def driver_id(self) -> str:
        return self.dynamics.before.driver_id

    @property
    def total_time_seconds(self) -> float:
        return (
            self.dynamics.driving_time_seconds + self.traffic_loss_seconds + self.pit_loss_seconds
        )

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "dynamics": self.dynamics.fingerprint(),
            "traffic_loss_seconds": self.traffic_loss_seconds,
            "pit_loss_seconds": self.pit_loss_seconds,
            "executed_stop": (
                {
                    "pit_lap": self.executed_stop.pit_lap,
                    "tyre_set_id": self.executed_stop.tyre_set_id,
                }
                if self.executed_stop is not None
                else None
            ),
            "total_time_seconds": self.total_time_seconds,
        }


@dataclass(frozen=True, slots=True)
class VehicleSimulationTransition:
    before: VehicleSimulationState
    after: VehicleSimulationState
    race_transition: SimulationTransition
    laps: tuple[VehicleSimulationLap, ...]

    def __post_init__(self) -> None:
        if (
            self.race_transition.before != self.before.race
            or self.race_transition.after != self.after.race
        ):
            raise RaceSimulationError("Vehicle and race transition mismatch.")

        lap_map = {lap.driver_id: lap for lap in self.laps}

        expected_ids = {driver.driver_id for driver in self.before.race.running_drivers}

        if set(lap_map) != expected_ids or len(lap_map) != len(self.laps):
            raise RaceSimulationError("Incomplete vehicle lap outcomes.")

        for driver in self.before.race.drivers:
            previous = self.before.entry_for(driver.driver_id)
            current = self.after.entry_for(driver.driver_id)

            if driver.status != SimulationDriverStatus.RUNNING:
                if current != previous:
                    raise RaceSimulationError("Inactive vehicle state changed.")

                continue

            lap = lap_map[driver.driver_id]

            if lap.dynamics.before != previous.vehicle:
                raise RaceSimulationError("Vehicle dynamics origin mismatch.")

            if lap.race_lap != driver.completed_laps + 1:
                raise RaceSimulationError("Vehicle lap boundary mismatch.")

            expected = replace(
                previous,
                vehicle=lap.dynamics.after,
            )

            due_stop = (
                previous.planned_stops[0]
                if previous.planned_stops and previous.planned_stops[0].pit_lap == lap.race_lap
                else None
            )

            if lap.executed_stop != due_stop:
                raise RaceSimulationError("Scheduled pit execution mismatch.")

            if due_stop is not None:
                expected = execute_vehicle_stop(
                    expected,
                    due_stop,
                )

            if current != expected:
                raise RaceSimulationError("Vehicle transition state mismatch.")

        for outcome in self.race_transition.outcomes:
            lap = lap_map[outcome.driver_id]

            if not isclose(
                outcome.lap_time_seconds,
                lap.total_time_seconds,
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise RaceSimulationError("Vehicle lap time accounting mismatch.")

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "before": self.before.fingerprint(),
                "after": self.after.fingerprint(),
                "race_transition": (self.race_transition.fingerprint()),
                "laps": [
                    lap.payload()
                    for lap in sorted(
                        self.laps,
                        key=lambda item: item.driver_id,
                    )
                ],
            }
        )


@dataclass(frozen=True, slots=True)
class VehicleSimulationResult:
    initial_state: VehicleSimulationState
    transitions: tuple[VehicleSimulationTransition, ...]

    def __post_init__(self) -> None:
        previous = self.initial_state

        for transition in self.transitions:
            if transition.before != previous:
                raise RaceSimulationError("Discontinuous vehicle simulation history.")

            previous = transition.after

    @property
    def final_state(self) -> VehicleSimulationState:
        if not self.transitions:
            return self.initial_state

        return self.transitions[-1].after

    @property
    def race_finished(self) -> bool:
        return self.final_state.race.race_finished

    @property
    def deployment_authorized(self) -> bool:
        return False

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "initial_state": self.initial_state.fingerprint(),
                "transitions": [transition.fingerprint() for transition in self.transitions],
                "deployment_authorized": False,
            }
        )


class VehicleSimulationEngine:
    def __init__(
        self,
        vehicle_model: SimulationVehicleModel,
        pit_loss_model: PitLossModel,
        traffic_model: SimulationTrafficModel | None = None,
    ) -> None:
        self.vehicle_model = vehicle_model
        self.pit_loss_model = pit_loss_model
        self.traffic_model = traffic_model or SimulationTrafficModel()

    def step(
        self,
        state: VehicleSimulationState,
    ) -> VehicleSimulationTransition:
        if state.race.race_finished:
            raise RaceSimulationError("Cannot advance a completed race.")

        traffic = self.traffic_model.evaluate(state.race)

        entries = []
        laps = []

        for driver in sorted(
            state.race.drivers,
            key=lambda item: item.driver_id,
        ):
            entry = state.entry_for(driver.driver_id)

            if driver.status != SimulationDriverStatus.RUNNING:
                entries.append(entry)
                continue

            race_lap = driver.completed_laps + 1

            dynamics = self.vehicle_model.advance(entry.vehicle)

            updated = replace(
                entry,
                vehicle=dynamics.after,
            )

            stop = (
                entry.planned_stops[0]
                if entry.planned_stops and entry.planned_stops[0].pit_lap == race_lap
                else None
            )

            pit_loss = 0.0

            if stop is not None:
                estimate = self.pit_loss_model.predict(
                    PitLossRequest(
                        circuit_id=state.race.configuration.circuit_id,
                        race_lap=race_lap,
                        condition=state.race.track_condition,
                    )
                )

                pit_loss = estimate.loss_seconds

                updated = execute_vehicle_stop(
                    updated,
                    stop,
                )

            laps.append(
                VehicleSimulationLap(
                    race_lap=race_lap,
                    dynamics=dynamics,
                    traffic_loss_seconds=(traffic.exposure_for(driver.driver_id).loss_seconds),
                    pit_loss_seconds=pit_loss,
                    executed_stop=stop,
                )
            )

            entries.append(updated)

        lap_times = {lap.driver_id: lap.total_time_seconds for lap in laps}

        race_transition = RaceSimulationEngine(
            lambda snapshot, driver: lap_times[driver.driver_id]
        ).step(state.race)

        after = VehicleSimulationState(
            race_transition.after,
            tuple(entries),
        )

        return VehicleSimulationTransition(
            state,
            after,
            race_transition,
            tuple(laps),
        )

    def run(
        self,
        initial_state: VehicleSimulationState,
        *,
        maximum_steps: int | None = None,
    ) -> VehicleSimulationResult:
        limit = (
            initial_state.race.configuration.scheduled_laps
            if maximum_steps is None
            else maximum_steps
        )

        if type(limit) is not int or limit < 0:
            raise RaceSimulationError("Invalid simulation step budget.")

        state = initial_state
        transitions = []

        for _ in range(limit):
            if state.race.race_finished:
                break

            transition = self.step(state)

            transitions.append(transition)
            state = transition.after

        return VehicleSimulationResult(
            initial_state,
            tuple(transitions),
        )
