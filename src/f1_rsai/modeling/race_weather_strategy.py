"""Weather-responsive strategy selection using physical tyre inventory."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_loss_contract import PitLossRequest
from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.pit_strategy_constraints import PitStrategyConstraints
from f1_rsai.modeling.pit_strategy_contract import (
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyDecision,
    SimulationStrategyProvider,
    validate_strategy_decision,
)
from f1_rsai.modeling.race_physical_tyre_plan import (
    PhysicalTyrePlan,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationState,
    stops_after_pit_closure,
)
from f1_rsai.modeling.race_weather_tyre_performance import (
    WeatherTyrePerformanceConfig,
    WeatherTyreSwitchEstimate,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    degradation_fingerprint,
)


@dataclass(frozen=True, slots=True)
class WeatherStrategyCandidate:
    """A physically available replacement and its switching estimate."""

    tyre: StrategyTyreSet
    stop: PlannedPitStop
    estimate: WeatherTyreSwitchEstimate

    def __post_init__(self) -> None:
        if not self.tyre.available:
            raise RaceSimulationError("Weather replacement tyre is unavailable.")

        if self.tyre.set_id != self.stop.tyre_set_id:
            raise RaceSimulationError("Weather replacement identity mismatch.")

        if self.tyre.compound != self.estimate.replacement_compound:
            raise RaceSimulationError("Weather replacement compound mismatch.")

    def payload(self) -> dict[str, object]:
        return {
            "tyre": self.tyre.payload(),
            "stop": self.stop.payload(),
            "estimate": self.estimate.payload(),
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class WeatherResponsiveStrategyAgent:
    """Select weather-compatible tyres without using future events."""

    def __init__(
        self,
        dry_strategy_provider: SimulationStrategyProvider,
        pit_loss: PitLossModel,
        configuration: WeatherTyrePerformanceConfig | None = None,
        *,
        constraints: PitStrategyConstraints | None = None,
    ) -> None:
        if not callable(dry_strategy_provider):
            raise RaceSimulationError("Invalid dry strategy provider.")

        if configuration is not None and not isinstance(
            configuration, WeatherTyrePerformanceConfig
        ):
            raise RaceSimulationError("Invalid weather strategy configuration.")

        if constraints is not None and not isinstance(constraints, PitStrategyConstraints):
            raise RaceSimulationError("Invalid weather strategy constraints.")

        self.dry_strategy_provider = dry_strategy_provider
        self.pit_loss = pit_loss

        self.configuration = configuration or WeatherTyrePerformanceConfig()
        self.constraints = constraints

    def candidates(
        self,
        state: VehicleSimulationState,
        event: SimulationRaceEvent,
        driver_id: str,
    ) -> tuple[WeatherStrategyCandidate, ...]:
        entry = state.entry_for(driver_id)
        driver = state.race.driver_for(driver_id)

        if driver.status != SimulationDriverStatus.RUNNING:
            raise RaceSimulationError("Inactive driver cannot receive weather strategy.")

        if event.race_lap != driver.completed_laps + 1:
            raise RaceSimulationError("Weather strategy event boundary mismatch.")

        scheduled_laps = state.race.configuration.scheduled_laps

        remaining = scheduled_laps - event.race_lap

        if event.pit_lane_closed or remaining <= 0:
            return ()

        # Operational limits apply to weather changes too. Dry compound and
        # minimum stint constraints do not prevent a weather-driven exchange.
        if self.constraints is not None and (
            len(entry.executed_stops) >= self.constraints.maximum_total_stops
            or not self.constraints.pit_lap_permitted(event.race_lap)
        ):
            return ()

        # No condition-specific cost means no supported weather switch.
        if not any(
            profile.condition == event.condition
            for profile in self.pit_loss.circuit_profile.profiles
        ):
            return ()

        current = entry.vehicle.tyre

        available = tuple(
            tyre
            for tyre in entry.inventory.sets
            if (
                tyre.available
                and tyre.set_id != current.set_id
                and (
                    entry.inventory_policy.allow_remounting
                    or all(stop.tyre_set_id != tyre.set_id for stop in entry.executed_stops)
                )
                and self.configuration.penalty_for(
                    tyre.compound,
                    event.weather,
                )
                < self.configuration.penalty_for(
                    current.compound,
                    event.weather,
                )
            )
        )

        if not available:
            return ()

        pit_estimate = self.pit_loss.predict(
            PitLossRequest(
                circuit_id=state.race.configuration.circuit_id,
                race_lap=event.race_lap,
                condition=event.condition,
            )
        )

        candidates = []

        for tyre in available:
            estimate = WeatherTyreSwitchEstimate(
                current_compound=current.compound,
                replacement_compound=tyre.compound,
                weather=event.weather,
                remaining_laps_after_stop=remaining,
                pit_loss_seconds=pit_estimate.loss_seconds,
                configuration=self.configuration,
            )

            if not estimate.switch_recommended:
                continue

            stop = PlannedPitStop(
                pit_lap=event.race_lap,
                tyre_set_id=tyre.set_id,
            )

            PhysicalTyrePlan(
                completed_laps=driver.completed_laps,
                scheduled_laps=scheduled_laps,
                mounted=current,
                inventory=entry.inventory,
                stops=(stop,),
                policy=entry.inventory_policy,
            )

            candidates.append(
                WeatherStrategyCandidate(
                    tyre=tyre,
                    stop=stop,
                    estimate=estimate,
                )
            )

        return tuple(
            sorted(
                candidates,
                key=lambda candidate: (
                    -candidate.estimate.net_improvement_seconds,
                    candidate.tyre.age_laps,
                    candidate.tyre.set_id,
                ),
            )
        )

    def __call__(
        self,
        state: VehicleSimulationState,
        event: SimulationRaceEvent,
        driver_id: str,
    ) -> SimulationStrategyDecision:
        entry = state.entry_for(driver_id)
        driver = state.race.driver_for(driver_id)

        if driver.status != SimulationDriverStatus.RUNNING:
            raise RaceSimulationError("Inactive driver cannot receive weather strategy.")

        if event.race_lap != driver.completed_laps + 1:
            raise RaceSimulationError("Weather strategy event boundary mismatch.")

        def decision(
            stops: tuple[PlannedPitStop, ...] | None,
            reason: str,
            candidates: tuple[WeatherStrategyCandidate, ...] = (),
        ) -> SimulationStrategyDecision:
            return SimulationStrategyDecision(
                driver_id=driver_id,
                state_fingerprint=state.fingerprint(),
                event_fingerprint=event.fingerprint(),
                previous_stops=entry.planned_stops,
                recommended_stops=stops,
                reason=reason,
                forecast_fingerprint=degradation_fingerprint(
                    {
                        "state": state.fingerprint(),
                        "event": event.fingerprint(),
                        "configuration": (self.configuration.fingerprint()),
                        "pit_loss_profile": self.pit_loss.circuit_profile.fingerprint(),
                        "constraints": (
                            None if self.constraints is None else self.constraints.fingerprint()
                        ),
                        "candidates": [candidate.fingerprint() for candidate in candidates],
                        "forecast_assumption": ("persistent_current_weather"),
                        "historically_calibrated": False,
                        "deployment_authorized": False,
                    }
                ),
            )

        if event.pit_lane_closed:
            remaining_stops = stops_after_pit_closure(state, driver_id, event.race_lap)
            return decision(
                remaining_stops,
                "Weather strategy updated for closed pit lane.",
            )

        if any(stop.pit_lap == event.race_lap for stop in entry.planned_stops) and not any(
            profile.condition == event.condition
            for profile in self.pit_loss.circuit_profile.profiles
        ):
            return decision(
                stops_after_pit_closure(state, driver_id, event.race_lap),
                "Scheduled pit stop skipped because condition-specific pit loss is unavailable.",
            )

        current = entry.vehicle.tyre

        dry_history = all(compound in DRY_TYRE_COMPOUNDS for compound in entry.used_compounds)

        if event.weather == SimulationWeather.DRY and current.compound in DRY_TYRE_COMPOUNDS:
            # A wholly dry history can use the original reduced physical
            # projection. After a wet stint, retain historical records and let
            # the fitted adapter project the actual dry Phase 6 snapshot.
            dry_inventory = StrategyTyreInventory(
                sets=tuple(
                    tyre for tyre in entry.inventory.sets if tyre.compound in DRY_TYRE_COMPOUNDS
                )
            )

            dry_ids = {tyre.set_id for tyre in dry_inventory.sets}

            dry_ids.add(current.set_id)

            dry_stops = tuple(stop for stop in entry.planned_stops if stop.tyre_set_id in dry_ids)

            if dry_stops != entry.planned_stops:
                dry_stops = ()

            dry_entry = replace(
                entry,
                inventory=dry_inventory if dry_history else entry.inventory,
                planned_stops=dry_stops,
            )

            dry_state = replace(
                state,
                entries=tuple(
                    dry_entry if item.vehicle.driver_id == driver_id else item
                    for item in state.entries
                ),
            )

            result = self.dry_strategy_provider(
                dry_state,
                event,
                driver_id,
            )

            if result.driver_id != driver_id:
                raise RaceSimulationError("Dry strategy provider returned wrong driver.")

            validate_strategy_decision(dry_state, event, result)

            recommended = result.recommended_stops

            if recommended is not None and any(
                stop.tyre_set_id not in dry_ids for stop in recommended
            ):
                raise RaceSimulationError("Dry strategy provider recommended a wet tyre.")

            if recommended is None and dry_stops != entry.planned_stops:
                # Unavailable fitted strategy must not restore a wet incumbent.
                recommended = dry_stops

            return SimulationStrategyDecision(
                driver_id=driver_id,
                state_fingerprint=state.fingerprint(),
                event_fingerprint=event.fingerprint(),
                previous_stops=entry.planned_stops,
                recommended_stops=recommended,
                reason=result.reason,
                forecast_fingerprint=degradation_fingerprint(
                    {
                        "physical_state": state.fingerprint(),
                        "dry_projection": dry_state.fingerprint(),
                        "dry_decision": result.fingerprint(),
                        "deployment_authorized": False,
                    }
                ),
            )

        candidates = self.candidates(
            state,
            event,
            driver_id,
        )

        if candidates:
            return decision(
                (candidates[0].stop,),
                "Selected weather-compatible tyre replacement.",
                candidates,
            )

        # An unsuitable previously planned stop must not
        # override the current weather decision.
        return decision(
            (),
            "No beneficial weather-compatible tyre switch.",
        )
