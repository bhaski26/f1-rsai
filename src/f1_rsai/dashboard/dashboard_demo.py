"""Generate a small reproducible synthetic race with verified decision history."""

from __future__ import annotations

from dataclasses import replace

from f1_rsai.data.canonical_race import (
    RaceDataQuality,
    RaceIdentity,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.telemetry_contract import (
    TelemetryEnvelope,
    TelemetryPayload,
    TelemetryRaceControl,
    TelemetrySourceMode,
    TelemetrySurface,
    TelemetryTiming,
    TelemetryTrackCondition,
    TelemetryTyreObservation,
    TelemetryWeather,
    telemetry_fingerprint,
)
from f1_rsai.data.telemetry_state_contract import (
    ObservedRaceConfiguration,
)
from f1_rsai.data.telemetry_stream import (
    TelemetryJournal,
    TelemetryView,
)
from f1_rsai.modeling.pit_loss_contract import (
    PitLossCircuitProfile,
    PitLossComponents,
    PitLossConditionProfile,
)
from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.race_event_simulation import (
    EventSimulationEngine,
)
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
)
from f1_rsai.modeling.race_live_features import (
    build_live_features,
)
from f1_rsai.modeling.race_live_strategy import (
    LiveCheckpointContext,
    LiveStrategyPolicy,
    evaluate_live_strategy,
)
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_mid_race_scenarios import (
    MidRaceCheckpoint,
    MidRaceScenarioConfig,
)
from f1_rsai.modeling.race_monte_carlo import MonteCarloConfig
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationConfig,
    RaceSimulationState,
    SimulationDriverState,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventConfig,
    SimulationEventSchedule,
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_simulation_tyre import SimulationTyreSet
from f1_rsai.modeling.race_strategy_explanation import (
    explain_live_strategy,
)
from f1_rsai.modeling.race_strategy_history import (
    StrategyDecisionHistory,
)
from f1_rsai.modeling.race_strategy_reporting import (
    build_strategy_report,
)
from f1_rsai.modeling.race_strategy_sensitivity import (
    RiskPolicyCase,
    ScenarioStressCase,
    evaluate_strategy_sensitivity,
)
from f1_rsai.modeling.race_timed_contract import (
    TimedRaceSchedule,
)
from f1_rsai.modeling.race_timed_simulation import TimedRaceEngine
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationCompoundProfile,
    SimulationVehicleConfig,
    SimulationVehicleState,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    SimulationVehicleEntry,
    VehicleSimulationEngine,
    VehicleSimulationState,
)
from f1_rsai.modeling.race_weather_vehicle_model import (
    WeatherCapableVehicleModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)

DEMO_SESSION = SessionIdentity(
    race=RaceIdentity(
        season=2024,
        round_number=1,
    )
)

DEMO_CIRCUIT = "synthetic_research_circuit"

DEMO_CONFIGURATION = ObservedRaceConfiguration(
    session=DEMO_SESSION,
    scheduled_laps=8,
    driver_ids=(
        "D01",
        "D02",
        "D03",
    ),
)


def _engine() -> tuple[TimedRaceEngine, str]:
    fingerprint = telemetry_fingerprint(
        {
            "model": "synthetic_linear_demo",
            "slope": 0.2,
        }
    )

    inference = HierarchicalRaceInferenceAdapter(
        model_fingerprint=fingerprint,
        predictor=lambda request: (0.2 * (request.tyre_age_laps - request.reference_age_laps)),
    )

    config = SimulationVehicleConfig(
        compound_profiles=(
            SimulationCompoundProfile(
                TyreDegradationCompound.SOFT,
                -0.5,
                0.15,
            ),
            SimulationCompoundProfile(
                TyreDegradationCompound.MEDIUM,
                0.0,
                0.08,
            ),
            SimulationCompoundProfile(
                TyreDegradationCompound.HARD,
                0.5,
                0.04,
            ),
        )
    )

    pit = PitLossModel(
        PitLossCircuitProfile(
            circuit_id=DEMO_CIRCUIT,
            profiles=tuple(
                PitLossConditionProfile(
                    condition,
                    PitLossComponents(
                        30.0,
                        2.5,
                        0.5,
                        12.0,
                    ),
                    1.0,
                )
                for condition in (
                    PitTrackCondition.GREEN,
                    PitTrackCondition.YELLOW,
                    PitTrackCondition.SAFETY_CAR,
                    PitTrackCondition.VIRTUAL_SAFETY_CAR,
                )
            ),
        )
    )

    model = WeatherCapableVehicleModel(
        inference.vehicle_model(
            DEMO_CIRCUIT,
            config,
        )
    )

    return (
        TimedRaceEngine(
            EventSimulationEngine(
                VehicleSimulationEngine(
                    model,
                    pit,
                )
            )
        ),
        fingerprint,
    )


def _initial_state() -> VehicleSimulationState:
    race = RaceSimulationState(
        RaceSimulationConfig(
            DEMO_CIRCUIT,
            8,
            allow_lapped_finishes=True,
        ),
        tuple(
            SimulationDriverState(
                driver_id,
                position,
            )
            for position, driver_id in enumerate(
                DEMO_CONFIGURATION.driver_ids,
                1,
            )
        ),
    )

    return VehicleSimulationState(
        race,
        tuple(
            SimulationVehicleEntry(
                vehicle=SimulationVehicleState(
                    driver.driver_id,
                    StrategyTyreSet(
                        driver.driver_id + "_START",
                        TyreDegradationCompound.MEDIUM,
                        0,
                        False,
                    ),
                    30.0,
                    89.0 + driver.grid_position,
                ),
                inventory=StrategyTyreInventory(
                    (
                        StrategyTyreSet(
                            driver.driver_id + "_HARD",
                            TyreDegradationCompound.HARD,
                            0,
                        ),
                        SimulationTyreSet(
                            driver.driver_id + "_WET",
                            TyreDegradationCompound.WET,
                            0,
                        ),
                    )
                ),
            )
            for driver in race.drivers
        ),
    )


def _records(
    checkpoint: MidRaceCheckpoint,
) -> tuple[TelemetryEnvelope, ...]:
    state = checkpoint.state

    cutoff = round(state.wall_clock_seconds * 1000)

    def envelope(
        identity: str,
        observation: TelemetryPayload,
    ) -> TelemetryEnvelope:
        return TelemetryEnvelope(
            session=DEMO_SESSION,
            source="synthetic_dashboard_demo",
            record_id=f"{cutoff}_{identity}",
            source_mode=TelemetrySourceMode.SYNTHETIC,
            event_time_ms=cutoff,
            available_time_ms=cutoff,
            observation=observation,
            quality_flag=RaceDataQuality.VALID,
        )

    records = [
        envelope(
            "weather",
            TelemetryWeather(
                surface=TelemetrySurface.WET,
                rainfall=True,
            ),
        ),
        envelope(
            "control",
            TelemetryRaceControl(
                condition=TelemetryTrackCondition(state.vehicle.race.track_condition.value),
                pit_lane_closed=False,
            ),
        ),
    ]

    for entry in checkpoint.history.classification:
        tyre = state.vehicle.entry_for(entry.driver_id).vehicle.tyre

        records.extend(
            (
                envelope(
                    entry.driver_id + "_timing",
                    TelemetryTiming(
                        driver_id=entry.driver_id,
                        completed_laps=entry.completed_laps,
                        position=entry.position,
                        laps_down=entry.laps_down,
                        retired=(entry.status == SimulationDriverStatus.RETIRED),
                    ),
                ),
                envelope(
                    entry.driver_id + "_tyre",
                    TelemetryTyreObservation(
                        driver_id=entry.driver_id,
                        compound=TyreCompound(tyre.compound.value),
                        age_laps=tyre.age_laps,
                        tyre_set_id=tyre.set_id,
                    ),
                ),
            )
        )

    return tuple(records)


def build_demo_history() -> tuple[
    TelemetryView,
    tuple[StrategyDecisionHistory, ...],
]:
    """Derive demo observations from a synthetic simulation.

    The demonstration does not use genuine Formula 1 race data.
    """

    engine, fingerprint = _engine()

    initial = _initial_state()

    schedule = TimedRaceSchedule(
        SimulationEventSchedule(
            8,
            tuple(
                SimulationRaceEvent(
                    lap,
                    weather=SimulationWeather.WET,
                )
                for lap in range(1, 9)
            ),
        )
    )

    scenarios = MidRaceScenarioConfig(
        event_configuration=SimulationEventConfig(
            minor_incident_probability=0.0,
            major_incident_probability=0.0,
            mechanical_retirement_probability=0.0,
            safety_car_probability=0.0,
            virtual_safety_car_probability=0.0,
            rain_start_probability=0.0,
            rain_end_probability=0.1,
        ),
        red_flag_probability=0.0,
    )

    runner = MidRaceMonteCarloSimulator(
        engine,
        fingerprint,
        MonteCarloConfig(
            trials=3,
            seed=17,
        ),
        scenarios,
    )

    cases = (
        ScenarioStressCase(
            "drying_track",
            replace(
                scenarios,
                event_configuration=replace(
                    scenarios.event_configuration,
                    rain_end_probability=1.0,
                ),
            ),
        ),
        ScenarioStressCase(
            "future_pit_closure",
            replace(
                scenarios,
                pit_closure_probability=1.0,
            ),
        ),
    )

    policy = LiveStrategyPolicy(lookahead_laps=1)

    policy_cases = (
        RiskPolicyCase(
            "strict_position_gain",
            replace(
                policy,
                minimum_expected_position_gain=1.5,
            ),
        ),
    )

    journal = TelemetryJournal(session=DEMO_SESSION)

    histories = {
        driver_id: StrategyDecisionHistory(
            session=DEMO_SESSION,
            circuit_id=DEMO_CIRCUIT,
            driver_id=driver_id,
        )
        for driver_id in DEMO_CONFIGURATION.driver_ids
    }

    for steps in (7, 10):
        checkpoint = MidRaceCheckpoint.from_history(
            engine.run(
                initial,
                schedule,
                maximum_steps=steps,
            )
        )

        cutoff = round(checkpoint.state.wall_clock_seconds * 1000)

        journal = journal.ingest(_records(checkpoint))

        view = journal.as_of(cutoff)

        features = build_live_features(
            view,
            DEMO_CONFIGURATION,
            DEMO_CIRCUIT,
        )

        context = LiveCheckpointContext(
            DEMO_SESSION,
            checkpoint,
            "synthetic_dashboard_demo",
        )

        for driver_id, history in histories.items():
            decision = evaluate_live_strategy(
                view,
                features,
                context,
                runner,
                driver_id,
                policy=policy,
            )

            explanation = explain_live_strategy(
                view,
                decision,
                runner,
            )

            sensitivity = evaluate_strategy_sensitivity(
                view,
                decision,
                runner,
                scenario_cases=cases,
                policy_cases=policy_cases,
            )

            report = build_strategy_report(
                view,
                decision,
                runner,
                explanation,
                sensitivity=sensitivity,
            )

            histories[driver_id] = history.append_verified(
                view,
                decision,
                runner,
                report,
                sensitivity=sensitivity,
            )

    return (
        journal.as_of(journal.last_available_time_ms or 0),
        tuple(histories.values()),
    )


STUDIO_DEMO_CIRCUIT = "synthetic_studio_circuit"

STUDIO_DEMO_CONFIGURATION = ObservedRaceConfiguration(
    session=DEMO_SESSION,
    scheduled_laps=8,
    driver_ids=(
        "D01",
        "D02",
        "D03",
        "D04",
    ),
)

_STUDIO_START_COMPOUNDS: dict[str, TyreDegradationCompound] = {
    "D01": TyreDegradationCompound.SOFT,
    "D02": TyreDegradationCompound.MEDIUM,
    "D03": TyreDegradationCompound.MEDIUM,
    "D04": TyreDegradationCompound.HARD,
}


def _studio_initial_state() -> VehicleSimulationState:
    race = RaceSimulationState(
        RaceSimulationConfig(
            STUDIO_DEMO_CIRCUIT,
            8,
            allow_lapped_finishes=True,
        ),
        tuple(
            SimulationDriverState(
                driver_id,
                position,
            )
            for position, driver_id in enumerate(
                STUDIO_DEMO_CONFIGURATION.driver_ids,
                1,
            )
        ),
    )

    return VehicleSimulationState(
        race,
        tuple(
            SimulationVehicleEntry(
                vehicle=SimulationVehicleState(
                    driver.driver_id,
                    StrategyTyreSet(
                        driver.driver_id + "_START",
                        _STUDIO_START_COMPOUNDS[driver.driver_id],
                        0,
                        False,
                    ),
                    34.0,
                    88.5 + 0.7 * driver.grid_position,
                ),
                inventory=StrategyTyreInventory(
                    (
                        StrategyTyreSet(
                            driver.driver_id + "_HARD",
                            TyreDegradationCompound.HARD,
                            0,
                        ),
                        SimulationTyreSet(
                            driver.driver_id + "_WET",
                            TyreDegradationCompound.WET,
                            0,
                        ),
                    )
                ),
            )
            for driver in race.drivers
        ),
    )


def _studio_engine() -> tuple[TimedRaceEngine, str]:
    fingerprint = telemetry_fingerprint(
        {
            "model": "synthetic_studio_linear",
            "slope": 0.2,
            "circuit": STUDIO_DEMO_CIRCUIT,
        }
    )

    inference = HierarchicalRaceInferenceAdapter(
        model_fingerprint=fingerprint,
        predictor=lambda request: (0.2 * (request.tyre_age_laps - request.reference_age_laps)),
    )

    config = SimulationVehicleConfig(
        compound_profiles=(
            SimulationCompoundProfile(
                TyreDegradationCompound.SOFT,
                -0.55,
                0.16,
            ),
            SimulationCompoundProfile(
                TyreDegradationCompound.MEDIUM,
                0.0,
                0.08,
            ),
            SimulationCompoundProfile(
                TyreDegradationCompound.HARD,
                0.45,
                0.04,
            ),
        )
    )

    pit = PitLossModel(
        PitLossCircuitProfile(
            circuit_id=STUDIO_DEMO_CIRCUIT,
            profiles=tuple(
                PitLossConditionProfile(
                    condition,
                    PitLossComponents(
                        30.0,
                        2.4,
                        0.5,
                        11.5,
                    ),
                    1.0,
                )
                for condition in (
                    PitTrackCondition.GREEN,
                    PitTrackCondition.YELLOW,
                    PitTrackCondition.SAFETY_CAR,
                    PitTrackCondition.VIRTUAL_SAFETY_CAR,
                )
            ),
        )
    )

    model = WeatherCapableVehicleModel(
        inference.vehicle_model(
            STUDIO_DEMO_CIRCUIT,
            config,
        )
    )

    return (
        TimedRaceEngine(
            EventSimulationEngine(
                VehicleSimulationEngine(
                    model,
                    pit,
                )
            )
        ),
        fingerprint,
    )


def _last_lap_times(checkpoint: MidRaceCheckpoint) -> dict[str, float]:
    times: dict[str, float] = {}
    for transition in checkpoint.history.transitions:
        before_map = {d.driver_id: d for d in transition.before.vehicle.race.drivers}
        for after_drv in transition.after.vehicle.race.drivers:
            before_drv = before_map[after_drv.driver_id]
            if after_drv.completed_laps > before_drv.completed_laps:
                delta = after_drv.elapsed_time_seconds - before_drv.elapsed_time_seconds
                if delta > 0:
                    times[after_drv.driver_id] = round(delta, 3)
    return times


def _studio_records(
    checkpoint: MidRaceCheckpoint,
    *,
    air_temp_c: float,
    track_temp_c: float,
    humidity_pct: float,
    wind_mps: float,
    surface: TelemetrySurface,
    rainfall: bool,
) -> tuple[TelemetryEnvelope, ...]:
    state = checkpoint.state
    cutoff = round(state.wall_clock_seconds * 1000)
    lap_times = _last_lap_times(checkpoint)

    def envelope(
        identity: str,
        observation: TelemetryPayload,
    ) -> TelemetryEnvelope:
        return TelemetryEnvelope(
            session=DEMO_SESSION,
            source="synthetic_studio_demo",
            record_id=f"{cutoff}_{identity}",
            source_mode=TelemetrySourceMode.SYNTHETIC,
            event_time_ms=cutoff,
            available_time_ms=cutoff,
            observation=observation,
            quality_flag=RaceDataQuality.VALID,
        )

    records = [
        envelope(
            "weather",
            TelemetryWeather(
                air_temperature_celsius=air_temp_c,
                track_temperature_celsius=track_temp_c,
                humidity_percent=humidity_pct,
                wind_speed_mps=wind_mps,
                surface=surface,
                rainfall=rainfall,
            ),
        ),
        envelope(
            "control",
            TelemetryRaceControl(
                condition=TelemetryTrackCondition(state.vehicle.race.track_condition.value),
                pit_lane_closed=False,
            ),
        ),
    ]

    for entry in checkpoint.history.classification:
        tyre = state.vehicle.entry_for(entry.driver_id).vehicle.tyre
        last_lap = lap_times.get(entry.driver_id) if entry.completed_laps > 0 else None
        gap = (
            entry.gap_seconds
            if entry.laps_down == 0 and entry.gap_seconds is not None and entry.gap_seconds >= 0
            else None
        )

        records.extend(
            (
                envelope(
                    entry.driver_id + "_timing",
                    TelemetryTiming(
                        driver_id=entry.driver_id,
                        completed_laps=entry.completed_laps,
                        position=entry.position,
                        last_lap_time_seconds=last_lap,
                        gap_to_leader_seconds=gap,
                        laps_down=entry.laps_down,
                        in_pit_lane=False,
                        retired=(entry.status == SimulationDriverStatus.RETIRED),
                    ),
                ),
                envelope(
                    entry.driver_id + "_tyre",
                    TelemetryTyreObservation(
                        driver_id=entry.driver_id,
                        compound=TyreCompound(tyre.compound.value),
                        age_laps=tyre.age_laps,
                        tyre_set_id=tyre.set_id,
                    ),
                ),
            )
        )

    return tuple(records)


def build_studio_demo_history() -> tuple[
    TelemetryView,
    tuple[StrategyDecisionHistory, ...],
]:
    """Generate a richer deterministic synthetic showcase for F1-RSAI Studio.

    Uses 5 drivers, varied compounds, 3 chronological cutoffs, weather
    observations, 3 stress scenarios and 2 policy cases via the real engine.
    Not genuine Formula 1 race telemetry.
    """

    engine, fingerprint = _studio_engine()
    initial = _studio_initial_state()

    schedule = TimedRaceSchedule(
        SimulationEventSchedule(
            8,
            tuple(
                SimulationRaceEvent(
                    lap,
                    condition=(PitTrackCondition.YELLOW if lap == 3 else PitTrackCondition.GREEN),
                    weather=(SimulationWeather.WET if lap <= 6 else SimulationWeather.DRY),
                )
                for lap in range(1, 9)
            ),
        )
    )

    scenarios = MidRaceScenarioConfig(
        event_configuration=SimulationEventConfig(
            minor_incident_probability=0.0,
            major_incident_probability=0.0,
            mechanical_retirement_probability=0.0,
            safety_car_probability=0.0,
            virtual_safety_car_probability=0.0,
            rain_start_probability=0.0,
            rain_end_probability=0.12,
        ),
        red_flag_probability=0.0,
    )

    runner = MidRaceMonteCarloSimulator(
        engine,
        fingerprint,
        MonteCarloConfig(
            trials=2,
            seed=29,
        ),
        scenarios,
    )

    cases = (
        ScenarioStressCase(
            "drying_track",
            replace(
                scenarios,
                event_configuration=replace(
                    scenarios.event_configuration,
                    rain_end_probability=1.0,
                ),
            ),
        ),
        ScenarioStressCase(
            "future_pit_closure",
            replace(
                scenarios,
                pit_closure_probability=1.0,
            ),
        ),
    )

    policy = LiveStrategyPolicy(lookahead_laps=1)

    policy_cases = (
        RiskPolicyCase(
            "strict_position_gain",
            replace(
                policy,
                minimum_expected_position_gain=1.5,
            ),
        ),
        RiskPolicyCase(
            "conservative_deterioration",
            replace(
                policy,
                maximum_deterioration_probability=0.05,
            ),
        ),
    )

    journal = TelemetryJournal(session=DEMO_SESSION)

    histories = {
        driver_id: StrategyDecisionHistory(
            session=DEMO_SESSION,
            circuit_id=STUDIO_DEMO_CIRCUIT,
            driver_id=driver_id,
        )
        for driver_id in STUDIO_DEMO_CONFIGURATION.driver_ids
    }

    step_weather = (
        (8, 19.2, 23.4, 86.0, 4.1, TelemetrySurface.WET, True),
        (12, 19.5, 24.1, 82.0, 3.8, TelemetrySurface.WET, True),
        (16, 20.1, 25.6, 75.0, 3.2, TelemetrySurface.WET, False),
    )

    for steps, air_c, track_c, hum, wind, surface, rain in step_weather:
        checkpoint = MidRaceCheckpoint.from_history(
            engine.run(
                initial,
                schedule,
                maximum_steps=steps,
            )
        )

        cutoff = round(checkpoint.state.wall_clock_seconds * 1000)

        journal = journal.ingest(
            _studio_records(
                checkpoint,
                air_temp_c=air_c,
                track_temp_c=track_c,
                humidity_pct=hum,
                wind_mps=wind,
                surface=surface,
                rainfall=rain,
            )
        )

        view = journal.as_of(cutoff)

        features = build_live_features(
            view,
            STUDIO_DEMO_CONFIGURATION,
            STUDIO_DEMO_CIRCUIT,
        )

        context = LiveCheckpointContext(
            DEMO_SESSION,
            checkpoint,
            "synthetic_studio_demo",
        )

        for driver_id, history in histories.items():
            decision = evaluate_live_strategy(
                view,
                features,
                context,
                runner,
                driver_id,
                policy=policy,
            )

            explanation = explain_live_strategy(
                view,
                decision,
                runner,
            )

            sensitivity = evaluate_strategy_sensitivity(
                view,
                decision,
                runner,
                scenario_cases=cases,
                policy_cases=policy_cases,
            )

            report = build_strategy_report(
                view,
                decision,
                runner,
                explanation,
                sensitivity=sensitivity,
            )

            histories[driver_id] = history.append_verified(
                view,
                decision,
                runner,
                report,
                sensitivity=sensitivity,
            )

    return (
        journal.as_of(journal.last_available_time_ms or 0),
        tuple(histories.values()),
    )
