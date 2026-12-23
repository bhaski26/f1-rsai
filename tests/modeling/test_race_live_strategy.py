"""Causal live feature and telemetry-conditioned strategy integration tests."""

from dataclasses import replace
from unittest import TestCase

from f1_rsai.data.canonical_race import (
    RaceDataQuality,
    RaceIdentity,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.telemetry_contract import (
    TelemetryEnvelope,
    TelemetryRaceControl,
    TelemetrySourceMode,
    TelemetrySurface,
    TelemetryTiming,
    TelemetryTrackCondition,
    TelemetryTyreObservation,
    TelemetryWeather,
)
from f1_rsai.data.telemetry_state_contract import (
    ObservedRaceConfiguration,
    ReconstructionPolicy,
)
from f1_rsai.data.telemetry_stream import TelemetryJournal
from f1_rsai.modeling.pit_loss_contract import (
    PitLossCircuitProfile,
    PitLossComponents,
    PitLossConditionProfile,
)
from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.race_event_simulation import EventSimulationEngine
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
)
from f1_rsai.modeling.race_live_features import (
    LiveFeatureSnapshot,
    build_live_features,
    verify_live_features,
)
from f1_rsai.modeling.race_live_strategy import (
    LiveCheckpointContext,
    LiveStrategyPolicy,
    evaluate_live_strategy,
    generate_live_candidates,
    reconcile_live_checkpoint,
    verify_live_strategy,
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
    RaceSimulationError,
    RaceSimulationState,
    SimulationDriverState,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventConfig,
    SimulationEventSchedule,
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_simulation_tyre import SimulationTyreSet
from f1_rsai.modeling.race_timed_contract import TimedRaceSchedule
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
from f1_rsai.modeling.race_weather_tyre_performance import (
    WeatherTyrePerformanceConfig,
)
from f1_rsai.modeling.race_weather_vehicle_model import (
    WeatherCapableVehicleModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)

SESSION = SessionIdentity(
    race=RaceIdentity(
        season=2024,
        round_number=1,
    )
)

CIRCUIT = "fixture_circuit"

CONFIG = ObservedRaceConfiguration(
    session=SESSION,
    scheduled_laps=8,
    driver_ids=("D00", "D01"),
)


def envelope(
    identity,
    event,
    payload,
    available=None,
    quality=RaceDataQuality.VALID,
):
    return TelemetryEnvelope(
        session=SESSION,
        source="fixture",
        record_id=identity,
        source_mode=TelemetrySourceMode.SYNTHETIC,
        event_time_ms=event,
        available_time_ms=(event if available is None else available),
        observation=payload,
        quality_flag=quality,
    )


def view_for(records, cutoff):
    return TelemetryJournal(session=SESSION).ingest(tuple(records)).as_of(cutoff)


def inference():
    return HierarchicalRaceInferenceAdapter(
        model_fingerprint="a" * 64,
        predictor=lambda request: (0.2 * (request.tyre_age_laps - request.reference_age_laps)),
    )


def feature_fixture():
    return (
        envelope(
            "lap1",
            10,
            TelemetryTiming(
                driver_id="D00",
                completed_laps=1,
                last_lap_time_seconds=90.0,
            ),
        ),
        envelope(
            "lap2",
            20,
            TelemetryTiming(
                driver_id="D00",
                completed_laps=2,
                last_lap_time_seconds=91.0,
            ),
        ),
        envelope(
            "tyre",
            20,
            TelemetryTyreObservation(
                driver_id="D00",
                compound=TyreCompound.MEDIUM,
                age_laps=4,
            ),
        ),
        envelope(
            "weather",
            20,
            TelemetryWeather(surface=TelemetrySurface.DRY),
        ),
        envelope(
            "control",
            20,
            TelemetryRaceControl(condition=TelemetryTrackCondition.GREEN),
        ),
    )


def engine():
    cfg = SimulationVehicleConfig(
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
            circuit_id=CIRCUIT,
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

    return TimedRaceEngine(
        EventSimulationEngine(
            VehicleSimulationEngine(
                WeatherCapableVehicleModel(
                    inference().vehicle_model(
                        CIRCUIT,
                        cfg,
                    ),
                    WeatherTyrePerformanceConfig(),
                ),
                pit,
            )
        )
    )


def checkpoint(
    model,
    weather=SimulationWeather.DRY,
    steps=5,
    with_stop=False,
):
    race = RaceSimulationState(
        RaceSimulationConfig(
            CIRCUIT,
            8,
            allow_lapped_finishes=True,
        ),
        (
            SimulationDriverState("D00", 1),
            SimulationDriverState("D01", 2),
        ),
    )

    entries = tuple(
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
                90.0 + index,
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
            planned_stops=(
                (
                    PlannedPitStop(
                        4,
                        driver.driver_id + "_HARD",
                    ),
                )
                if with_stop and index == 0
                else ()
            ),
        )
        for index, driver in enumerate(race.drivers)
    )

    state = VehicleSimulationState(
        race,
        entries,
    )

    schedule = TimedRaceSchedule(
        SimulationEventSchedule(
            8,
            tuple(
                SimulationRaceEvent(
                    lap,
                    weather=weather,
                )
                for lap in range(1, 9)
            ),
        )
    )

    return MidRaceCheckpoint.from_history(
        model.run(
            state,
            schedule,
            maximum_steps=steps,
        )
    )


def simulator(model):
    return MidRaceMonteCarloSimulator(
        model,
        "b" * 64,
        MonteCarloConfig(
            trials=2,
            seed=17,
        ),
        MidRaceScenarioConfig(
            event_configuration=SimulationEventConfig(
                minor_incident_probability=0.0,
                major_incident_probability=0.0,
                mechanical_retirement_probability=0.0,
                safety_car_probability=0.0,
                virtual_safety_car_probability=0.0,
                rain_start_probability=0.0,
                rain_end_probability=0.0,
            ),
            red_flag_probability=0.0,
        ),
    )


def live_inputs(
    model,
    *,
    weather=SimulationWeather.DRY,
    **changes,
):
    observed = checkpoint(
        model,
        weather=weather,
        **changes,
    )

    state = observed.state

    cutoff = round(state.wall_clock_seconds * 1000)

    records = [
        envelope(
            "control",
            cutoff,
            TelemetryRaceControl(
                condition=TelemetryTrackCondition(state.vehicle.race.track_condition.value),
                pit_lane_closed=False,
            ),
        ),
        envelope(
            "weather",
            cutoff,
            TelemetryWeather(surface=TelemetrySurface(weather.value)),
        ),
    ]

    for driver in state.vehicle.race.drivers:
        identity = driver.driver_id

        tyre = state.vehicle.entry_for(identity).vehicle.tyre

        records.extend(
            (
                envelope(
                    identity + "_timing",
                    cutoff,
                    TelemetryTiming(
                        driver_id=identity,
                        completed_laps=driver.completed_laps,
                        retired=False,
                    ),
                ),
                envelope(
                    identity + "_tyre",
                    cutoff,
                    TelemetryTyreObservation(
                        driver_id=identity,
                        compound=TyreCompound(tyre.compound.value),
                        age_laps=tyre.age_laps,
                        tyre_set_id=tyre.set_id,
                    ),
                ),
            )
        )

    view = view_for(
        records,
        cutoff,
    )

    features = build_live_features(
        view,
        CONFIG,
        CIRCUIT,
    )

    context = LiveCheckpointContext(
        SESSION,
        observed,
        "synthetic_fixture",
    )

    return view, features, context


class LiveFeatureTests(TestCase):
    def test_reported_pace_and_dry_inference(self):
        view = view_for(
            feature_fixture(),
            20,
        )

        adapter = inference()

        features = build_live_features(
            view,
            CONFIG,
            CIRCUIT,
            inference=adapter,
        )

        driver = features.driver_for("D00")

        self.assertEqual(
            driver.mean_reported_lap_time_seconds,
            90.5,
        )

        self.assertEqual(
            driver.latest_reported_pace_change_seconds,
            1.0,
        )

        self.assertEqual(
            driver.next_lap_degradation_change_seconds,
            0.2,
        )

        self.assertEqual(
            driver.inference_status,
            "predicted",
        )

        verify_live_features(
            view,
            features,
            adapter,
        )

    def test_future_receipt_does_not_change_snapshot(self):
        items = feature_fixture()

        delayed = envelope(
            "late",
            19,
            TelemetryTiming(
                driver_id="D00",
                completed_laps=2,
                last_lap_time_seconds=100.0,
            ),
            available=30,
        )

        first = build_live_features(
            view_for(items, 20),
            CONFIG,
            CIRCUIT,
        )

        second = build_live_features(
            view_for(
                (*items, delayed),
                20,
            ),
            CONFIG,
            CIRCUIT,
        )

        self.assertEqual(
            first,
            second,
        )

    def test_quality_conflict_and_window(self):
        items = feature_fixture()

        bad = envelope(
            "suspect",
            21,
            TelemetryTiming(
                driver_id="D00",
                completed_laps=2,
                last_lap_time_seconds=80.0,
            ),
            quality=RaceDataQuality.SUSPECT,
        )

        missing = build_live_features(
            view_for((*items, bad), 21),
            CONFIG,
            CIRCUIT,
        )

        self.assertEqual(
            missing.driver_for("D00").reported_laps,
            (),
        )

        bounded = build_live_features(
            view_for(items, 20),
            CONFIG,
            CIRCUIT,
            pace_window_laps=1,
        )

        self.assertEqual(
            len(bounded.driver_for("D00").reported_laps),
            1,
        )

        self.assertIsNone(bounded.driver_for("D00").latest_reported_pace_change_seconds)

    def test_wet_green_and_stale_gate(self):
        items = feature_fixture()

        wet = envelope(
            "wet",
            21,
            TelemetryWeather(surface=TelemetrySurface.WET),
        )

        features = build_live_features(
            view_for((*items, wet), 21),
            CONFIG,
            CIRCUIT,
            inference=inference(),
        )

        self.assertEqual(
            features.driver_for("D00").inference_status,
            "dry_green_not_established",
        )

        stale = build_live_features(
            view_for(items, 22),
            CONFIG,
            CIRCUIT,
            policy=ReconstructionPolicy(tyre_max_age_ms=1),
            inference=inference(),
        )

        self.assertEqual(
            stale.driver_for("D00").inference_status,
            "tyre_unavailable",
        )

    def test_inference_and_snapshot_integrity(self):
        view = view_for(
            feature_fixture(),
            20,
        )

        adapter = inference()

        features = build_live_features(
            view,
            CONFIG,
            CIRCUIT,
            inference=adapter,
        )

        restored = LiveFeatureSnapshot.model_validate_json(features.model_dump_json())

        self.assertEqual(
            restored.fingerprint(),
            features.fingerprint(),
        )

        with self.assertRaises(RaceSimulationError):
            verify_live_features(
                view,
                features,
            )

        with self.assertRaises(RaceSimulationError):
            verify_live_features(
                view,
                features.model_copy(update={"circuit_id": "other"}),
                adapter,
                expected_fingerprint=features.fingerprint(),
            )


class LiveStrategyTests(TestCase):
    def test_deterministic_paired_evaluation_and_verification(self):
        model = engine()

        view, features, context = live_inputs(model)

        runner = simulator(model)

        policy = LiveStrategyPolicy(
            lookahead_laps=2,
            maximum_alternatives=4,
        )

        result = evaluate_live_strategy(
            view,
            features,
            context,
            runner,
            "D00",
            policy=policy,
        )

        self.assertGreater(
            len(result.candidates.alternatives),
            1,
        )

        self.assertEqual(
            result.monte_carlo.trial_count,
            2,
        )

        self.assertFalse(result.deployment_authorized)

        self.assertEqual(
            result.fingerprint(),
            evaluate_live_strategy(
                view,
                features,
                context,
                runner,
                "D00",
                policy=policy,
            ).fingerprint(),
        )

        for trial in result.monte_carlo.trials:
            self.assertTrue(all(branch.schedule == trial.schedule for branch in trial.branches))

        verify_live_strategy(
            view,
            result,
            runner,
            expected_fingerprint=result.fingerprint(),
        )

    def test_mismatched_lap_tyre_condition_and_surface_rejected(self):
        model = engine()

        view, _, context = live_inputs(model)

        cutoff = view.cutoff_ms + 1

        cases = (
            TelemetryTiming(
                driver_id="D00",
                completed_laps=7,
            ),
            TelemetryTyreObservation(
                driver_id="D00",
                compound=TyreCompound.HARD,
                age_laps=99,
            ),
            TelemetryRaceControl(condition=TelemetryTrackCondition.SAFETY_CAR),
            TelemetryWeather(surface=TelemetrySurface.WET),
        )

        for payload in cases:
            with self.subTest(payload=payload):
                changed = view_for(
                    (
                        *view.records,
                        envelope(
                            "changed",
                            cutoff,
                            payload,
                        ),
                    ),
                    cutoff,
                )

                features = build_live_features(
                    changed,
                    CONFIG,
                    CIRCUIT,
                )

                with self.assertRaises(RaceSimulationError):
                    reconcile_live_checkpoint(
                        features.observed,
                        CIRCUIT,
                        context,
                        LiveStrategyPolicy(),
                    )

    def test_clock_and_identity_guards(self):
        _, features, context = live_inputs(engine())

        policy = LiveStrategyPolicy()

        with self.assertRaises(RaceSimulationError):
            reconcile_live_checkpoint(
                features.observed.model_copy(
                    update={"cutoff_ms": (features.observed.cutoff_ms + 2001)}
                ),
                CIRCUIT,
                context,
                policy,
            )

        with self.assertRaises(RaceSimulationError):
            reconcile_live_checkpoint(
                features.observed,
                "wrong",
                context,
                policy,
            )

        with self.assertRaises(RaceSimulationError):
            reconcile_live_checkpoint(
                features.observed,
                CIRCUIT,
                replace(
                    context,
                    session=SessionIdentity(
                        race=RaceIdentity(
                            season=2024,
                            round_number=2,
                        )
                    ),
                ),
                policy,
            )

    def test_pending_laps_and_candidate_budget(self):
        _, _, context = live_inputs(
            engine(),
            with_stop=True,
        )

        policy = LiveStrategyPolicy(maximum_alternatives=2)

        candidates = generate_live_candidates(
            context,
            "D00",
            policy,
        )

        self.assertLessEqual(
            len(candidates.alternatives),
            2,
        )

        self.assertTrue(candidates.truncated)

        self.assertIsNone(candidates.alternatives[0].strategy)

        for alternative in candidates.alternatives:
            branch = alternative.apply(context.checkpoint.state)

            self.assertEqual(
                branch.pending,
                context.checkpoint.state.pending,
            )

    def test_in_pit_lane_withholds_new_candidates(self):
        model = engine()

        view, _, context = live_inputs(model)

        cutoff = view.cutoff_ms + 1

        driver = context.checkpoint.state.vehicle.race.driver_for("D00")

        changed = view_for(
            (
                *view.records,
                envelope(
                    "pit",
                    cutoff,
                    TelemetryTiming(
                        driver_id="D00",
                        completed_laps=driver.completed_laps,
                        in_pit_lane=True,
                    ),
                ),
            ),
            cutoff,
        )

        features = build_live_features(
            changed,
            CONFIG,
            CIRCUIT,
        )

        result = evaluate_live_strategy(
            changed,
            features,
            context,
            simulator(model),
            "D00",
        )

        self.assertEqual(
            len(result.candidates.alternatives),
            1,
        )

        self.assertEqual(
            result.recommended_alternative_id,
            "baseline",
        )

    def test_unknown_set_identity_is_explicit_assumption(self):
        model = engine()

        view, _, context = live_inputs(model)

        cutoff = view.cutoff_ms + 1

        tyre = context.checkpoint.state.vehicle.entry_for("D00").vehicle.tyre

        changed = view_for(
            (
                *view.records,
                envelope(
                    "unknown_set",
                    cutoff,
                    TelemetryTyreObservation(
                        driver_id="D00",
                        compound=TyreCompound(tyre.compound.value),
                        age_laps=tyre.age_laps,
                    ),
                ),
            ),
            cutoff,
        )

        features = build_live_features(
            changed,
            CONFIG,
            CIRCUIT,
        )

        assumptions = reconcile_live_checkpoint(
            features.observed,
            CIRCUIT,
            context,
            LiveStrategyPolicy(),
        )

        self.assertIn(
            "supplied_mounted_set_identity:D00",
            assumptions,
        )

    def test_risk_policy_and_tamper_detection(self):
        model = engine()

        view, features, context = live_inputs(model)

        runner = simulator(model)

        result = evaluate_live_strategy(
            view,
            features,
            context,
            runner,
            "D00",
            policy=LiveStrategyPolicy(minimum_expected_position_gain=100.0),
        )

        self.assertEqual(
            result.recommended_alternative_id,
            "baseline",
        )

        with self.assertRaises(RaceSimulationError):
            verify_live_strategy(
                view,
                replace(
                    result,
                    assumptions=(),
                ),
                runner,
            )

        with self.assertRaises(RaceSimulationError):
            verify_live_strategy(
                view,
                result,
                runner,
                expected_fingerprint="f" * 64,
            )

    def test_wet_strategy_uses_conditioned_scenarios(self):
        model = engine()

        view, features, context = live_inputs(
            model,
            weather=SimulationWeather.WET,
        )

        result = evaluate_live_strategy(
            view,
            features,
            context,
            simulator(model),
            "D01",
            policy=LiveStrategyPolicy(lookahead_laps=1),
        )

        self.assertTrue(
            any(
                alternative.strategy is not None
                and any(stop.tyre_set_id.endswith("_WET") for stop in alternative.strategy.stops)
                for alternative in result.candidates.alternatives
            )
        )

        self.assertTrue(result.recommended_alternative_id.endswith("_WET"))

        self.assertGreater(
            result.ranking[0].expected_position_gain,
            0.0,
        )

        for trial in result.monte_carlo.trials:
            self.assertTrue(
                all(
                    event.weather == SimulationWeather.WET for event in trial.schedule.events.events
                )
            )
