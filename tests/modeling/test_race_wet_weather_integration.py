"""End-to-end wet-weather vehicle, event and fitted strategy regressions."""

from dataclasses import replace
from unittest import TestCase

import test_race_fitted_engine_factory as fitted_fixtures
import test_race_vehicle_simulation as vehicle_fixtures

from f1_rsai.modeling.pit_optimization_contract import PitOptimizationConfig
from f1_rsai.modeling.pit_strategy_constraints import PitStrategyConstraints
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    PlannedPitStop,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_tyre_inventory import PitInventoryPolicy
from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyConfig,
    SimulationStrategyStatus,
    retain_strategy,
)
from f1_rsai.modeling.race_fitted_strategy_factory import FittedRaceStrategyFactory
from f1_rsai.modeling.race_fitted_vehicle_dynamics import FittedSimulationVehicleLap
from f1_rsai.modeling.race_simulation_conditions import (
    SimulationConditionAdjustment,
    SimulationConditionConfig,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventSchedule,
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_simulation_tyre import SimulationTyreSet
from f1_rsai.modeling.race_strategy_optimizer_adapter import simulated_race_snapshot
from f1_rsai.modeling.race_weather_strategy import WeatherResponsiveStrategyAgent
from f1_rsai.modeling.race_weather_tyre_performance import WeatherTyrePerformanceConfig
from f1_rsai.modeling.race_weather_vehicle_model import AssumedWetVehicleLap
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
)

MEDIUM = TyreDegradationCompound.MEDIUM
HARD = TyreDegradationCompound.HARD
INTERMEDIATE = TyreDegradationCompound.INTERMEDIATE
WET = TyreDegradationCompound.WET


def weather_factory(**changes):
    return replace(
        fitted_fixtures.make_factory(),
        weather_configuration=WeatherTyrePerformanceConfig(forecast_horizon_laps=4),
        **changes,
    )


def adaptive_factory(**changes):
    return FittedRaceStrategyFactory(
        race_factory=weather_factory(**changes),
        constraints=PitStrategyConstraints(
            minimum_distinct_compounds=2,
            maximum_total_stops=5,
        ),
        optimization_configuration=PitOptimizationConfig(
            minimum_stops=0,
            maximum_stops=1,
            maximum_candidates=1000,
            top_k=5,
        ),
    )


def mixed_state(*, stops=(), remount=False, wet_start=False):
    state = vehicle_fixtures.make_state(with_stop=False)
    entry = state.entry_for("D00")
    identity = entry.vehicle.driver_id
    mounted = entry.vehicle.tyre

    if wet_start:
        mounted = SimulationTyreSet(mounted.set_id, WET, mounted.age_laps, False)

    entry = replace(
        entry,
        vehicle=replace(entry.vehicle, tyre=mounted),
        inventory=StrategyTyreInventory(
            (
                *entry.inventory.sets,
                SimulationTyreSet(f"{identity}_INTER", INTERMEDIATE, 0),
                SimulationTyreSet(f"{identity}_WET", WET, 0),
            )
        ),
        used_compounds=(mounted.compound,),
        planned_stops=stops,
        inventory_policy=PitInventoryPolicy(allow_remounting=remount),
    )

    return replace(
        state,
        entries=tuple(
            entry if item.vehicle.driver_id == identity else item for item in state.entries
        ),
    )


def changing_weather():
    return SimulationEventSchedule(
        10,
        (
            SimulationRaceEvent(2, weather=SimulationWeather.DAMP),
            SimulationRaceEvent(3, weather=SimulationWeather.DAMP),
            SimulationRaceEvent(4, weather=SimulationWeather.WET),
            SimulationRaceEvent(5, weather=SimulationWeather.WET),
        ),
    )


def adjustment_for(transition, identity="D00"):
    return next(item for item in transition.adjustments if item.driver_id == identity)


def lap_for(transition, identity="D00"):
    assert transition.base_transition is not None
    return next(lap for lap in transition.base_transition.laps if lap.driver_id == identity)


class WetWeatherIntegrationTests(TestCase):
    def test_factory_activates_hybrid_strategy(self):
        factory = adaptive_factory()
        agent = factory.strategy_agent()
        self.assertIsInstance(agent, WeatherResponsiveStrategyAgent)
        self.assertEqual(agent.configuration, factory.race_factory.weather_configuration)
        self.assertEqual(factory.payload()["strategy_model"], "hybrid_fitted_dry_assumed_weather")
        self.assertFalse(factory.deployment_authorized)

    def test_complete_dry_damp_wet_dry_race(self):
        factory = adaptive_factory()
        original = mixed_state()
        initial_digest = original.fingerprint()
        result = factory.adaptive_engine().run(original, changing_weather())

        self.assertTrue(result.race_finished)
        self.assertEqual(len(result.transitions), 10)

        entry = result.final_state.entry_for("D00")

        self.assertEqual(
            entry.executed_stops,
            (
                PlannedPitStop(2, "D00_INTER"),
                PlannedPitStop(4, "D00_WET"),
                PlannedPitStop(6, "D00_HARD"),
            ),
        )

        self.assertEqual(entry.used_compounds, (MEDIUM, INTERMEDIATE, WET, HARD))
        self.assertEqual(entry.vehicle.tyre.age_laps, 4)
        self.assertEqual(entry.inventory.set_for("D00_START").age_laps, 2)
        self.assertEqual(entry.inventory.set_for("D00_INTER").age_laps, 2)
        self.assertEqual(entry.inventory.set_for("D00_WET").age_laps, 2)
        self.assertAlmostEqual(entry.vehicle.fuel_kg, 0.0)
        self.assertEqual(original.fingerprint(), initial_digest)
        self.assertFalse(result.deployment_authorized)

    def test_weather_change_triggers_out_of_interval_reviews(self):
        factory = adaptive_factory(
            strategy_configuration=SimulationStrategyConfig(review_interval_laps=10)
        )

        result = factory.adaptive_engine().run(mixed_state(), changing_weather())

        for index in (1, 3, 5):
            self.assertTrue(result.transitions[index].decisions)

        self.assertEqual(result.final_state.entry_for("D00").executed_stops[-1].pit_lap, 6)

    def test_pre_stop_compound_controls_current_lap_penalty(self):
        result = adaptive_factory().adaptive_engine().run(mixed_state(), changing_weather())

        for index, compound, penalty in (
            (1, MEDIUM, 8.0),
            (2, INTERMEDIATE, 0.0),
            (3, INTERMEDIATE, 8.0),
            (4, WET, 0.0),
            (5, WET, 12.0),
            (6, HARD, 0.0),
        ):
            transition = result.transitions[index].event_transition
            lap = lap_for(transition)

            self.assertEqual(lap.dynamics.before.tyre.compound, compound)
            self.assertAlmostEqual(adjustment_for(transition).tyre_weather_penalty_seconds, penalty)

        self.assertIsInstance(
            lap_for(result.transitions[2].event_transition).dynamics, AssumedWetVehicleLap
        )

        self.assertIsInstance(
            lap_for(result.transitions[6].event_transition).dynamics, FittedSimulationVehicleLap
        )

    def test_elapsed_time_accounting_with_weather_and_pit_loss(self):
        result = adaptive_factory().adaptive_engine().run(mixed_state(), changing_weather())

        for transition in result.transitions:
            event_transition = transition.event_transition

            for adjustment in event_transition.adjustments:
                identity = adjustment.driver_id
                lap = lap_for(event_transition, identity)

                delta = (
                    transition.after.race.driver_for(identity).elapsed_time_seconds
                    - transition.before.race.driver_for(identity).elapsed_time_seconds
                )

                self.assertAlmostEqual(delta, lap.total_time_seconds + adjustment.total_seconds)

    def test_fitted_dry_strategy_resumes_after_wet_stints(self):
        factory = adaptive_factory()

        result = factory.adaptive_engine().run(mixed_state(), changing_weather(), maximum_steps=6)

        state = result.final_state

        self.assertEqual(state.entry_for("D00").used_compounds, (MEDIUM, INTERMEDIATE, WET, HARD))

        snapshot = simulated_race_snapshot(state, "D00")

        self.assertEqual(snapshot.race_state.completed_pit_stops, 3)
        self.assertEqual(set(snapshot.race_state.used_compounds), {MEDIUM, HARD})

        self.assertTrue(
            all(tyre.compound in DRY_TYRE_COMPOUNDS for tyre in snapshot.inventory.sets)
        )

        decision = factory.strategy_agent()(state, SimulationRaceEvent(7), "D00")

        self.assertIn(
            decision.status,
            {SimulationStrategyStatus.RETAINED, SimulationStrategyStatus.REVISED},
        )

        self.assertIsNotNone(decision.forecast_fingerprint)
        self.assertEqual(decision.state_fingerprint, state.fingerprint())

    def test_wet_use_waives_distinct_dry_compound_requirement(self):
        factory = adaptive_factory()

        state = mixed_state(wet_start=True, stops=(PlannedPitStop(2, "D00_HARD"),))

        result = factory.race_factory.event_engine().run(
            state,
            SimulationEventSchedule(
                10,
                (SimulationRaceEvent(1, weather=SimulationWeather.WET),),
            ),
            maximum_steps=2,
        )

        state = result.final_state
        snapshot = simulated_race_snapshot(state, "D00")

        self.assertEqual(snapshot.race_state.used_compounds, (HARD,))
        self.assertEqual(snapshot.race_state.completed_pit_stops, 1)
        self.assertFalse(snapshot.inventory.available_sets)

        decision = factory.strategy_agent()(state, SimulationRaceEvent(3), "D00")

        self.assertEqual(decision.status, SimulationStrategyStatus.RETAINED)
        self.assertEqual(decision.recommended_stops, ())
        self.assertIsNotNone(decision.forecast_fingerprint)

    def test_wet_start_progresses_with_assumed_model(self):
        transition = (
            weather_factory()
            .event_engine()
            .step(mixed_state(wet_start=True), SimulationRaceEvent(1))
        )

        self.assertIsInstance(lap_for(transition).dynamics, AssumedWetVehicleLap)
        self.assertEqual(adjustment_for(transition).tyre_weather_penalty_seconds, 12.0)
        self.assertEqual(transition.after.entry_for("D00").vehicle.tyre.age_laps, 1)

        with self.assertRaises(RaceSimulationError):
            simulated_race_snapshot(transition.after, "D00")

    def test_weather_disabled_preserves_legacy_event_timing(self):
        state = vehicle_fixtures.make_state(with_stop=False)
        event = SimulationRaceEvent(1, weather=SimulationWeather.WET)

        legacy = fitted_fixtures.make_factory().event_engine().step(state, event)
        hybrid = weather_factory().event_engine().step(state, event)

        self.assertIsNone(legacy.weather_configuration)
        self.assertEqual(adjustment_for(legacy).tyre_weather_penalty_seconds, 0.0)
        self.assertEqual(adjustment_for(hybrid).tyre_weather_penalty_seconds, 25.0)

        self.assertEqual(
            adjustment_for(legacy).weather_delay_seconds,
            adjustment_for(hybrid).weather_delay_seconds,
        )

        dry_event = SimulationRaceEvent(1)

        plain_dry = fitted_fixtures.make_factory().event_engine().step(state, dry_event)
        hybrid_dry = weather_factory().event_engine().step(state, dry_event)

        self.assertEqual(plain_dry.after, hybrid_dry.after)

    def test_pit_lane_closure_cancels_dependent_remount(self):
        state = mixed_state(
            remount=True,
            stops=(PlannedPitStop(1, "D00_WET"), PlannedPitStop(3, "D00_START")),
        )
        event = SimulationRaceEvent(
            1,
            weather=SimulationWeather.WET,
            pit_lane_closed=True,
        )

        transition = weather_factory().event_engine().step(state, event)

        self.assertEqual(transition.cancelled_stop_count, 1)
        self.assertEqual(transition.after.entry_for("D00").planned_stops, ())
        self.assertEqual(transition.after.entry_for("D00").executed_stops, ())
        self.assertEqual(retain_strategy(state, event, "D00").recommended_stops, ())
        self.assertTrue(transition.after.entry_for("D00").inventory.set_for("D00_WET").available)

    def test_closure_preserves_independent_later_stop(self):
        state = mixed_state(stops=(PlannedPitStop(1, "D00_WET"), PlannedPitStop(3, "D00_HARD")))

        event = SimulationRaceEvent(1, pit_lane_closed=True)

        transition = weather_factory().event_engine().step(state, event)

        self.assertEqual(
            transition.after.entry_for("D00").planned_stops,
            (PlannedPitStop(3, "D00_HARD"),),
        )

    def test_wet_remount_uses_accumulated_physical_age(self):
        state = mixed_state(
            remount=True,
            stops=(
                PlannedPitStop(2, "D00_INTER"),
                PlannedPitStop(4, "D00_WET"),
                PlannedPitStop(6, "D00_INTER"),
                PlannedPitStop(8, "D00_HARD"),
            ),
        )

        result = weather_factory().event_engine().run(state, changing_weather())

        entry = result.final_state.entry_for("D00")

        self.assertTrue(result.race_finished)
        self.assertEqual(entry.inventory.set_for("D00_INTER").age_laps, 4)
        self.assertEqual(entry.inventory.set_for("D00_WET").age_laps, 2)
        self.assertEqual(entry.vehicle.tyre.age_laps, 2)
        self.assertEqual(len(entry.inventory.sets), 4)

    def test_weather_switch_respects_operational_constraints(self):
        factory = weather_factory()

        agent = WeatherResponsiveStrategyAgent(
            retain_strategy,
            factory.pit_loss,
            factory.weather_configuration,
            constraints=PitStrategyConstraints(prohibited_pit_laps=(1,)),
        )

        self.assertEqual(
            agent.candidates(
                mixed_state(),
                SimulationRaceEvent(1, weather=SimulationWeather.WET),
                "D00",
            ),
            (),
        )

    def test_unsupported_neutralized_pit_cost_does_not_force_switch(self):
        agent = adaptive_factory().strategy_agent()

        event = SimulationRaceEvent(
            1,
            condition=PitTrackCondition.SAFETY_CAR,
            weather=SimulationWeather.WET,
        )

        decision = agent(mixed_state(), event, "D00")

        self.assertEqual(decision.recommended_stops, ())

        transition = weather_factory().event_engine().step(mixed_state(), event)

        self.assertEqual(adjustment_for(transition).tyre_weather_penalty_seconds, 25.0)
        self.assertGreaterEqual(adjustment_for(transition).neutralization_delay_seconds, 0.0)

    def test_unsupported_condition_cost_cancels_due_dry_stop(self):
        state = mixed_state(stops=(PlannedPitStop(1, "D00_HARD"),))

        event = SimulationRaceEvent(1, condition=PitTrackCondition.SAFETY_CAR)

        transition = adaptive_factory().adaptive_engine().step(state, event)

        self.assertEqual(transition.after.entry_for("D00").planned_stops, ())
        self.assertEqual(transition.after.entry_for("D00").executed_stops, ())

    def test_condition_accounting_keeps_surface_and_tyre_delays_separate(self):
        adjustment = SimulationConditionAdjustment(
            driving_time_seconds=100.0,
            condition=PitTrackCondition.VIRTUAL_SAFETY_CAR,
            weather=SimulationWeather.WET,
            previous_condition=PitTrackCondition.GREEN,
            configuration=SimulationConditionConfig(),
            tyre_weather_penalty_seconds=25.0,
        )

        self.assertAlmostEqual(adjustment.weather_delay_seconds, 20.0)
        self.assertAlmostEqual(adjustment.weather_adjusted_seconds, 145.0)
        self.assertAlmostEqual(adjustment.neutralization_delay_seconds, 43.5)
        self.assertAlmostEqual(adjustment.adjusted_driving_time_seconds, 188.5)

    def test_tampered_weather_penalty_rejected_by_replay(self):
        transition = (
            weather_factory()
            .event_engine()
            .step(mixed_state(), SimulationRaceEvent(1, weather=SimulationWeather.WET))
        )

        altered = tuple(
            (
                replace(adjustment, tyre_weather_penalty_seconds=0.0)
                if adjustment.driver_id == "D00"
                else adjustment
            )
            for adjustment in transition.adjustments
        )

        with self.assertRaises(RaceSimulationError):
            replace(transition, adjustments=altered)

    def test_mixed_weather_run_reproducible(self):
        factory = adaptive_factory()
        state = mixed_state()
        schedule = changing_weather()

        first = factory.adaptive_engine().run(state, schedule)
        second = factory.adaptive_engine().run(state, schedule)

        self.assertEqual(first, second)
        self.assertEqual(first.fingerprint(), second.fingerprint())
