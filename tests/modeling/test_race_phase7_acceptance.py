"""Phase 7 acceptance across fitted dynamics, race control and conditional trials."""

from dataclasses import replace
from unittest import TestCase

import test_race_mid_race_monte_carlo as monte_carlo_fixtures
import test_race_timed_simulation as timed_fixtures
import test_race_wet_weather_integration as weather_fixtures

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_counterfactual import CounterfactualStrategy
from f1_rsai.modeling.race_fitted_vehicle_dynamics import FittedSimulationVehicleLap
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceAlternative,
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_mid_race_scenarios import (
    MidRaceCheckpoint,
    verify_timed_history,
)
from f1_rsai.modeling.race_monte_carlo import MonteCarloConfig
from f1_rsai.modeling.race_simulation_contract import SimulationDriverStatus
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventSchedule,
    SimulationIncident,
    SimulationIncidentKind,
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_timed_contract import (
    RedFlagDirective,
    RestartMode,
    TimedRaceSchedule,
    TimedTransitionKind,
    next_crossing,
)
from f1_rsai.modeling.race_weather_vehicle_model import AssumedWetVehicleLap


def acceptance_schedule():
    return TimedRaceSchedule(
        SimulationEventSchedule(
            10,
            (
                SimulationRaceEvent(
                    2,
                    weather=SimulationWeather.DAMP,
                ),
                SimulationRaceEvent(
                    3,
                    weather=SimulationWeather.DAMP,
                ),
                SimulationRaceEvent(
                    4,
                    weather=SimulationWeather.WET,
                ),
                SimulationRaceEvent(
                    5,
                    weather=SimulationWeather.WET,
                ),
                SimulationRaceEvent(
                    6,
                    condition=PitTrackCondition.VIRTUAL_SAFETY_CAR,
                    weather=SimulationWeather.WET,
                    pit_lane_closed=True,
                ),
                SimulationRaceEvent(
                    8,
                    incidents=(
                        SimulationIncident(
                            "D01",
                            SimulationIncidentKind.MECHANICAL,
                            retirement=True,
                        ),
                    ),
                ),
            ),
        ),
        (
            RedFlagDirective(
                5,
                300.0,
                RestartMode.ROLLING,
            ),
        ),
    )


class Phase7AcceptanceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.factory = weather_fixtures.adaptive_factory()

        cls.model = cls.factory.timed_engine()

        cls.initial = timed_fixtures.timed_state(
            weather_fixtures.mixed_state(),
            slow=True,
        )

        cls.schedule = acceptance_schedule()

        cls.result = cls.model.run(
            cls.initial,
            cls.schedule,
        )

        stopping_index = next(
            index
            for index, transition in enumerate(cls.result.transitions)
            if transition.kind == TimedTransitionKind.RED_FLAG
        )

        cls.prefix = replace(
            cls.result,
            transitions=cls.result.transitions[: stopping_index + 1],
        )

        cls.checkpoint = MidRaceCheckpoint.from_history(cls.prefix)

        cls.monte_carlo = MidRaceMonteCarloSimulator.from_factory(
            cls.factory,
            MonteCarloConfig(
                trials=2,
                seed=2027,
            ),
            monte_carlo_fixtures.quiet_scenarios(),
        )

        cls.alternatives = (
            MidRaceAlternative("baseline"),
            MidRaceAlternative(
                "clear_plan",
                CounterfactualStrategy(
                    "clear_plan",
                    "D00",
                    (),
                ),
            ),
        )

        cls.trials = cls.monte_carlo.run(
            cls.checkpoint,
            cls.alternatives,
        )

    def test_complete_mixed_condition_race(self):
        self.assertTrue(self.result.race_finished)

        winner = self.result.final_state.winner_id

        self.assertIsNotNone(winner)

        classification = self.result.classification

        self.assertEqual(
            classification[0].driver_id,
            winner,
        )

        self.assertEqual(
            classification[0].completed_laps,
            10,
        )

        slow = next(item for item in classification if item.driver_id == "D02")

        retired = next(item for item in classification if item.driver_id == "D01")

        self.assertEqual(
            slow.status,
            SimulationDriverStatus.FINISHED,
        )

        self.assertGreater(
            slow.laps_down,
            0,
        )

        self.assertEqual(
            retired.status,
            SimulationDriverStatus.RETIRED,
        )

    def test_committed_dynamics_provenance(self):
        dynamics = []

        for transition in self.result.transitions:
            if transition.kind == TimedTransitionKind.CROSSING:
                self.assertIsNotNone(transition.prepared)

                proposal = next_crossing(transition.prepared)

                dynamics.append(proposal.lap.dynamics)

        dry = [
            lap
            for lap in dynamics
            if isinstance(
                lap,
                FittedSimulationVehicleLap,
            )
        ]

        wet = [
            lap
            for lap in dynamics
            if isinstance(
                lap,
                AssumedWetVehicleLap,
            )
        ]

        self.assertTrue(dry)

        self.assertTrue(wet)

        self.assertEqual(
            len(dry) + len(wet),
            len(dynamics),
        )

        self.assertTrue(all(len(lap.fitted_estimate.source_fingerprint) == 64 for lap in dry))

        self.assertTrue(all(lap.payload()["historically_calibrated"] is False for lap in wet))

    def test_fuel_and_completed_lap_conservation(self):
        final = self.result.final_state.vehicle

        burn = self.factory.race_factory.vehicle_configuration.fuel_burn_kg_per_lap

        for driver in final.race.drivers:
            initial = self.initial.entry_for(driver.driver_id)

            entry = final.entry_for(driver.driver_id)

            self.assertAlmostEqual(
                entry.vehicle.fuel_kg,
                initial.vehicle.fuel_kg - burn * driver.completed_laps,
            )

            self.assertTrue(
                all(stop.pit_lap <= driver.completed_laps for stop in entry.executed_stops)
            )

            self.assertFalse(entry.planned_stops)

            initial_tyres = {
                tyre.set_id: tyre
                for tyre in (
                    *initial.inventory.sets,
                    initial.vehicle.tyre,
                )
            }

            final_tyres = {
                tyre.set_id: tyre
                for tyre in (
                    *entry.inventory.sets,
                    entry.vehicle.tyre,
                )
            }

            self.assertEqual(
                set(initial_tyres),
                set(final_tyres),
            )

            self.assertEqual(
                sum(tyre.age_laps for tyre in final_tyres.values())
                - sum(tyre.age_laps for tyre in initial_tyres.values()),
                driver.completed_laps,
            )

            self.assertFalse(entry.vehicle.tyre.available)

    def test_crossing_and_wall_clock_conservation(self):
        for transition in self.result.transitions:
            before = transition.before

            after = transition.after

            if transition.kind == TimedTransitionKind.CROSSING:
                proposal = next_crossing(transition.prepared)

                self.assertAlmostEqual(
                    after.clock_seconds,
                    proposal.finish_seconds,
                )

                old_laps = sum(driver.completed_laps for driver in before.vehicle.race.drivers)

                new_laps = sum(driver.completed_laps for driver in after.vehicle.race.drivers)

                self.assertEqual(
                    new_laps - old_laps,
                    1,
                )

            else:
                self.assertEqual(
                    before.clock_seconds,
                    after.clock_seconds,
                )

        final = self.result.final_state

        self.assertAlmostEqual(
            final.wall_clock_seconds - final.clock_seconds,
            300.0,
        )

    def test_red_flag_preserves_physical_state(self):
        red = self.prefix.transitions[-1]

        self.assertEqual(
            red.kind,
            TimedTransitionKind.RED_FLAG,
        )

        self.assertEqual(
            red.before.vehicle.entries,
            red.after.vehicle.entries,
        )

        self.assertEqual(
            red.before.vehicle.race.drivers,
            red.after.vehicle.race.drivers,
        )

        self.assertFalse(red.after.pending)

        self.assertEqual(
            red.after.vehicle.race.track_condition,
            PitTrackCondition.RED,
        )

    def test_full_race_resume_and_replay(self):
        resumed = self.model.run(
            self.checkpoint.state,
            self.schedule,
        )

        self.assertEqual(
            self.prefix.transitions + resumed.transitions,
            self.result.transitions,
        )

        self.assertEqual(
            resumed.final_state,
            self.result.final_state,
        )

        verify_timed_history(
            self.model,
            self.result,
        )

    def test_pit_closure_and_neutralization(self):
        saw_closed_lap = False

        for transition in self.result.transitions:
            if transition.kind == TimedTransitionKind.CROSSING:
                proposal = next_crossing(transition.prepared)

                if proposal.event.pit_lane_closed:
                    saw_closed_lap = True

                    self.assertIsNone(proposal.lap.executed_stop)

                    self.assertGreater(
                        proposal.adjustment.neutralization_delay_seconds,
                        0.0,
                    )

        self.assertTrue(saw_closed_lap)

    def test_monte_carlo_preserves_observed_prefix(self):
        self.assertEqual(
            self.checkpoint.state,
            self.prefix.final_state,
        )

        self.assertFalse(
            any(
                event.race_lap >= self.checkpoint.first_future_lap
                for event in self.checkpoint.schedule.events.events
            )
        )

        for trial in self.trials.trials:
            for alternative, branch in zip(
                self.alternatives,
                trial.branches,
                strict=True,
            ):
                self.assertEqual(
                    branch.initial_state,
                    alternative.apply(self.checkpoint.state),
                )

                self.assertEqual(
                    branch.schedule,
                    trial.schedule,
                )

                self.assertTrue(branch.race_finished)

                self.assertEqual(
                    branch.transitions[0].kind,
                    TimedTransitionKind.RESTART,
                )

                self.assertEqual(
                    branch.final_state.served_red_flags,
                    (5,),
                )

    def test_outcome_probability_conservation(self):
        for alternative in self.alternatives:
            distributions = [
                self.trials.distribution_for(
                    alternative.alternative_id,
                    driver.driver_id,
                )
                for driver in self.initial.race.drivers
            ]

            self.assertAlmostEqual(
                sum(item.win_probability for item in distributions),
                1.0,
            )

            for distribution in distributions:
                self.assertAlmostEqual(
                    distribution.finish_probability + distribution.retirement_probability,
                    1.0,
                )

                self.assertEqual(
                    distribution.trial_count,
                    2,
                )

                self.assertGreaterEqual(
                    distribution.classification_probability,
                    0.0,
                )

                self.assertLessEqual(
                    distribution.classification_probability,
                    1.0,
                )

    def test_end_to_end_integrity_and_reproducibility(self):
        original = self.initial.fingerprint()

        digest = self.trials.fingerprint()

        self.monte_carlo.verify(
            self.trials,
            expected_fingerprint=digest,
        )

        repeated = self.monte_carlo.run(
            self.checkpoint,
            self.alternatives,
        )

        self.assertEqual(
            repeated.fingerprint(),
            digest,
        )

        self.assertEqual(
            self.initial.fingerprint(),
            original,
        )

        self.assertFalse(self.result.deployment_authorized)

        self.assertFalse(self.trials.deployment_authorized)

        self.assertFalse(self.factory.deployment_authorized)
