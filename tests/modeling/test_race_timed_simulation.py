"""Regression tests for chronological race progression."""

from dataclasses import replace
from unittest import TestCase

import test_race_vehicle_simulation as vehicle_fixtures
import test_race_wet_weather_integration as weather_fixtures

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_event_simulation import EventSimulationEngine
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventSchedule,
    SimulationIncident,
    SimulationIncidentKind,
    SimulationRaceEvent,
)
from f1_rsai.modeling.race_simulation_traffic import SimulationTrafficConfig
from f1_rsai.modeling.race_timed_contract import (
    RedFlagDirective,
    RestartMode,
    TimedRaceSchedule,
    TimedTransitionKind,
)
from f1_rsai.modeling.race_timed_simulation import TimedRaceEngine
from f1_rsai.modeling.race_timed_traffic import (
    TimedTrackSample,
    timed_traffic_exposure,
)


def timed_state(state=None, slow=False):
    if state is None:
        state = vehicle_fixtures.make_state(with_stop=False)

    return replace(
        state,
        race=replace(
            state.race,
            configuration=replace(
                state.race.configuration,
                allow_lapped_finishes=True,
            ),
        ),
        entries=tuple(
            (
                replace(
                    entry,
                    vehicle=replace(
                        entry.vehicle,
                        reference_lap_time_seconds=175.0,
                    ),
                )
                if slow and entry.vehicle.driver_id == "D02"
                else entry
            )
            for entry in state.entries
        ),
    )


def engine():
    return TimedRaceEngine(EventSimulationEngine(vehicle_fixtures.make_engine()))


def schedule(*flags, events=()):
    return TimedRaceSchedule(
        SimulationEventSchedule(
            10,
            events,
        ),
        flags,
    )


class TimedSimulationTests(TestCase):
    def test_opt_in(self):
        with self.assertRaises(RaceSimulationError):
            engine().initial_state(vehicle_fixtures.make_state())

    def test_lapped_finish(self):
        result = engine().run(
            timed_state(slow=True),
            schedule(),
        )

        self.assertTrue(result.race_finished)

        winner, _, slow = result.classification

        self.assertEqual(
            winner.completed_laps,
            10,
        )

        self.assertLess(
            slow.completed_laps,
            9,
        )

        self.assertEqual(
            slow.status,
            SimulationDriverStatus.FINISHED,
        )

        self.assertGreaterEqual(
            slow.elapsed_time_seconds,
            winner.elapsed_time_seconds,
        )

        self.assertEqual(
            slow.laps_down,
            10 - slow.completed_laps,
        )

        self.assertIsNone(slow.gap_seconds)

        self.assertFalse(slow.classified)

        vehicle = result.final_state.vehicle.entry_for("D02").vehicle

        self.assertEqual(
            vehicle.tyre.age_laps,
            slow.completed_laps,
        )

        self.assertAlmostEqual(
            vehicle.fuel_kg,
            18.0 - 1.8 * slow.completed_laps,
        )

    def test_crossing_chronology(self):
        result = engine().run(
            timed_state(slow=True),
            schedule(),
        )

        clocks = [transition.after.clock_seconds for transition in result.transitions]

        self.assertEqual(
            clocks,
            sorted(clocks),
        )

        for transition in result.transitions:
            if transition.kind == TimedTransitionKind.CROSSING:
                self.assertEqual(
                    sum(driver.completed_laps for driver in transition.after.vehicle.race.drivers),
                    1
                    + sum(
                        driver.completed_laps for driver in transition.before.vehicle.race.drivers
                    ),
                )

        self.assertEqual(
            result.fingerprint(),
            engine()
            .run(
                timed_state(slow=True),
                schedule(),
            )
            .fingerprint(),
        )

    def test_lapped_traffic(self):
        exposure = timed_traffic_exposure(
            "D00",
            3,
            1.0,
            100.0,
            (
                TimedTrackSample(
                    "D02",
                    2,
                    0.0,
                    100.0,
                ),
            ),
            SimulationTrafficConfig(),
        )

        self.assertTrue(exposure.lapped_encounter)

        self.assertEqual(
            exposure.lap_difference,
            -1,
        )

        self.assertAlmostEqual(
            exposure.gap_seconds,
            1.0,
        )

        self.assertAlmostEqual(
            exposure.loss_seconds,
            0.4,
        )

    def test_red_flag_preserves_completed_distance(self):
        result = engine().run(
            timed_state(slow=True),
            schedule(
                RedFlagDirective(
                    3,
                    600.0,
                )
            ),
        )

        self.assertTrue(result.race_finished)

        stop = next(
            item for item in result.transitions if item.kind == TimedTransitionKind.RED_FLAG
        )

        self.assertTrue(stop.before.pending)
        self.assertFalse(stop.after.pending)

        self.assertEqual(
            stop.before.vehicle.entries,
            stop.after.vehicle.entries,
        )

        self.assertEqual(
            stop.before.vehicle.race.drivers,
            stop.after.vehicle.race.drivers,
        )

        self.assertEqual(
            stop.before.clock_seconds,
            stop.after.clock_seconds,
        )

        self.assertEqual(
            stop.after.vehicle.race.track_condition,
            PitTrackCondition.RED,
        )

        self.assertAlmostEqual(
            stop.after.wall_clock_seconds - stop.before.wall_clock_seconds,
            600.0,
        )

        self.assertEqual(
            result.final_state.served_red_flags,
            (3,),
        )

    def test_restart_release_order(self):
        for mode in RestartMode:
            flag = RedFlagDirective(
                3,
                100.0,
                mode,
            )

            result = engine().run(
                timed_state(),
                schedule(flag),
            )

            restart = next(
                item for item in result.transitions if item.kind == TimedTransitionKind.RESTART
            )

            releases = restart.after.release_times

            self.assertEqual(
                tuple(identity for identity, _ in releases),
                tuple(driver.driver_id for driver in restart.before.vehicle.race.classification),
            )

            self.assertAlmostEqual(
                releases[1][1] - releases[0][1],
                flag.release_interval,
            )

            self.assertEqual(
                restart.before.vehicle.entries,
                restart.after.vehicle.entries,
            )

            self.assertTrue(result.race_finished)

    def test_incident_retirement(self):
        event = SimulationRaceEvent(
            3,
            incidents=(
                SimulationIncident(
                    "D01",
                    SimulationIncidentKind.MECHANICAL,
                    retirement=True,
                ),
            ),
        )

        result = engine().run(
            timed_state(),
            schedule(events=(event,)),
        )

        retired = result.final_state.vehicle.race.driver_for("D01")

        self.assertEqual(
            retired.status,
            SimulationDriverStatus.RETIRED,
        )

        self.assertLess(
            retired.completed_laps,
            10,
        )

        self.assertTrue(result.race_finished)

    def test_all_retired(self):
        event = SimulationRaceEvent(
            1,
            incidents=tuple(
                SimulationIncident(
                    identity,
                    SimulationIncidentKind.MECHANICAL,
                    retirement=True,
                )
                for identity in (
                    "D00",
                    "D01",
                    "D02",
                )
            ),
        )

        result = engine().run(
            timed_state(),
            schedule(events=(event,)),
        )

        self.assertTrue(result.race_finished)

        self.assertTrue(all(not entry.classified for entry in result.classification))

    def test_resume_retains_inflight_laps(self):
        model = engine()

        initial = timed_state(slow=True)

        events = schedule(
            RedFlagDirective(
                4,
                200.0,
            )
        )

        whole = model.run(
            initial,
            events,
        )

        partial = model.run(
            initial,
            events,
            maximum_steps=8,
        )

        self.assertFalse(partial.race_finished)

        self.assertTrue(partial.final_state.pending)

        resumed = model.run(
            partial.final_state,
            events,
        )

        self.assertEqual(
            resumed.final_state,
            whole.final_state,
        )

        self.assertEqual(
            partial.transitions + resumed.transitions,
            whole.transitions,
        )

    def test_fitted_adaptive_wet_integration(self):
        model = weather_fixtures.adaptive_factory().timed_engine()

        initial = timed_state(weather_fixtures.mixed_state(wet_start=True))

        result = model.run(
            initial,
            TimedRaceSchedule(
                weather_fixtures.changing_weather(),
                (
                    RedFlagDirective(
                        4,
                        120.0,
                    ),
                ),
            ),
        )

        self.assertTrue(result.race_finished)

        self.assertGreater(
            result.final_state.review_count,
            0,
        )

        self.assertFalse(result.deployment_authorized)
