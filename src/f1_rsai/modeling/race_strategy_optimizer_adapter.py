"""Bridge simulated vehicle states to fitted Phase 6 optimization."""

from dataclasses import replace

from f1_rsai.modeling.pit_dynamic_forecast_context import (
    PitDynamicForecastContext,
)
from f1_rsai.modeling.pit_dynamic_forecast_factory import (
    PitDynamicForecastFactory,
)
from f1_rsai.modeling.pit_dynamic_state import PitRaceSnapshot
from f1_rsai.modeling.pit_race_time_contract import PitPaceAnchor
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    PitTrackCondition,
    PlannedPitStop,
)
from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyDecision,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationVehicleConfig,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


def simulated_pace_anchor(
    state: VehicleSimulationState,
    driver_id: str,
    configuration: SimulationVehicleConfig,
) -> PitPaceAnchor:
    """Construct a model-derived pace anchor for the mounted tyre."""

    driver = state.race.driver_for(driver_id)
    vehicle = state.entry_for(driver_id).vehicle

    if driver.completed_laps < 1:
        raise RaceSimulationError("Strategy anchor requires a completed lap.")

    if vehicle.tyre.age_laps == 0:
        raise RaceSimulationError("Fresh tyre has no supported fitted pace anchor.")

    profile = configuration.profile_for(vehicle.tyre.compound)

    pace = (
        vehicle.reference_lap_time_seconds
        + profile.pace_offset_seconds
        + profile.degradation_at(vehicle.tyre.age_laps)
        + vehicle.fuel_kg * configuration.fuel_sensitivity_seconds_per_kg
    )

    validate_finite_number(
        "simulated_anchor_pace",
        pace,
        minimum=configuration.minimum_driving_time_seconds,
        maximum=configuration.maximum_driving_time_seconds,
    )

    return PitPaceAnchor(
        driver_id=driver_id,
        circuit_id=state.race.configuration.circuit_id,
        race_lap=driver.completed_laps,
        lap_time_seconds=pace,
        tyre_age_laps=vehicle.tyre.age_laps,
    )


def simulated_race_snapshot(
    state: VehicleSimulationState,
    driver_id: str,
) -> PitRaceSnapshot:
    """Translate simulation inventory into Phase 6 inventory."""

    driver = state.race.driver_for(driver_id)
    entry = state.entry_for(driver_id)

    if driver.status != SimulationDriverStatus.RUNNING:
        raise RaceSimulationError("Inactive driver cannot be optimized.")

    mounted = entry.vehicle.tyre

    used_compounds = set(entry.used_compounds)

    off_car_inventory = replace(
        entry.inventory,
        sets=tuple(tyre for tyre in entry.inventory.sets if tyre.set_id != mounted.set_id),
    )

    race_state = PitRaceState(
        driver_id=driver_id,
        circuit_id=state.race.configuration.circuit_id,
        completed_laps=driver.completed_laps,
        scheduled_laps=state.race.configuration.scheduled_laps,
        current_tyre=mounted,
        used_compounds=tuple(
            sorted(
                used_compounds,
                key=lambda compound: compound.value,
            )
        ),
        completed_pit_stops=len(entry.executed_stops),
        track_condition=PitTrackCondition.GREEN,
    )

    return PitRaceSnapshot(
        race_state=race_state,
        inventory=off_car_inventory,
        elapsed_time_seconds=driver.elapsed_time_seconds,
        revision=state.race.revision,
    )


class SimulationFittedStrategyAgent:
    """Optimize future stops using the fitted Phase 6 forecast factory."""

    def __init__(
        self,
        factory: PitDynamicForecastFactory,
        vehicle_configuration: SimulationVehicleConfig,
        *,
        minimum_improvement_seconds: float = 0.5,
    ) -> None:
        validate_finite_number(
            "minimum_improvement_seconds",
            minimum_improvement_seconds,
            minimum=0.0,
        )

        if factory.optimization_configuration.allow_remounting:
            raise RaceSimulationError("Simulation does not yet support tyre remounting.")

        self.factory = factory
        self.vehicle_configuration = vehicle_configuration
        self.minimum_improvement_seconds = minimum_improvement_seconds

    def __call__(
        self,
        state: VehicleSimulationState,
        event: SimulationRaceEvent,
        driver_id: str,
    ) -> SimulationStrategyDecision:
        entry = state.entry_for(driver_id)
        driver = state.race.driver_for(driver_id)

        def decision(
            stops: tuple[PlannedPitStop, ...] | None,
            reason: str,
            forecast_fingerprint: str | None = None,
        ) -> SimulationStrategyDecision:
            return SimulationStrategyDecision(
                driver_id=driver_id,
                state_fingerprint=state.fingerprint(),
                event_fingerprint=event.fingerprint(),
                previous_stops=entry.planned_stops,
                recommended_stops=stops,
                reason=reason,
                forecast_fingerprint=forecast_fingerprint,
            )

        if driver.status != SimulationDriverStatus.RUNNING:
            raise RaceSimulationError("Inactive driver cannot be optimized.")

        if event.race_lap != driver.completed_laps + 1:
            raise RaceSimulationError("Strategy event does not match the next race lap.")

        if driver.completed_laps < 1:
            return decision(
                None,
                "No completed-lap strategy anchor.",
            )

        if event.condition != PitTrackCondition.GREEN or event.weather != SimulationWeather.DRY:
            return decision(
                None,
                "Fitted green-dry forecast unavailable " "for current conditions.",
            )

        if entry.vehicle.tyre.age_laps == 0:
            return decision(
                None,
                "Fresh tyre has no supported fitted pace anchor.",
            )

        snapshot = simulated_race_snapshot(
            state,
            driver_id,
        )

        anchor = simulated_pace_anchor(
            state,
            driver_id,
            self.vehicle_configuration,
        )

        source_fingerprint = degradation_fingerprint(
            {
                "simulation_state": state.fingerprint(),
                "vehicle_configuration": (self.vehicle_configuration.fingerprint()),
                "anchor_source": "model_derived",
                "observed_anchor": False,
            }
        )

        context = PitDynamicForecastContext(
            snapshot=snapshot,
            anchor=anchor,
            source_fingerprint=source_fingerprint,
        )

        factory = self.factory

        if event.pit_lane_closed:
            prohibited = tuple(
                sorted(
                    {
                        *factory.constraints.prohibited_pit_laps,
                        event.race_lap,
                    }
                )
            )

            factory = replace(
                factory,
                constraints=replace(
                    factory.constraints,
                    prohibited_pit_laps=prohibited,
                ),
            )

        optimizer = factory.optimizer(context)

        result = optimizer.optimize(
            snapshot.race_state,
            snapshot.inventory,
        )

        best = result.best_strategy

        if best is None:
            return decision(
                None,
                "No feasible fitted-model strategy.",
                result.fingerprint(),
            )

        incumbent = PitStrategyPlan(
            race_state=snapshot.race_state,
            inventory=snapshot.inventory,
            stops=entry.planned_stops,
        )

        incumbent_outcome = optimizer.evaluate_candidate(incumbent)

        incumbent_result = incumbent_outcome.result

        if incumbent_result is not None:
            improvement = (
                incumbent_result.remaining_race_time_seconds - best.remaining_race_time_seconds
            )

            if improvement <= 0.0 or improvement < self.minimum_improvement_seconds:
                return decision(
                    entry.planned_stops,
                    "Incumbent retained within improvement threshold.",
                    incumbent_result.fingerprint(),
                )

        return decision(
            best.plan.stops,
            "Selected fitted-model minimum-time strategy.",
            best.fingerprint(),
        )
