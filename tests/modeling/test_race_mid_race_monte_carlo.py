"""Mid-race scenario, common-random-number and replay regression tests."""

from dataclasses import replace
from unittest import TestCase

import test_race_timed_simulation as timed_fixtures
import test_race_wet_weather_integration as weather_fixtures

from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    PlannedPitStop,
)
from f1_rsai.modeling.race_counterfactual import CounterfactualStrategy
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceAlternative,
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_mid_race_scenarios import (
    MidRaceCheckpoint,
    MidRaceScenarioConfig,
    conditional_schedule,
    verify_timed_history,
)
from f1_rsai.modeling.race_monte_carlo import (
    MonteCarloBudgetError,
    MonteCarloConfig,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventConfig,
    SimulationIncident,
    SimulationIncidentKind,
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_timed_contract import (
    RedFlagDirective,
    TimedRaceResult,
    TimedRaceSchedule,
    TimedTransitionKind,
)
from f1_rsai.modeling.tyre_degradation_contract import degradation_fingerprint


def quiet_scenarios(**changes):
    return replace(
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
        **changes,
    )


def simulator(
    model=None,
    scenarios=None,
    config=None,
):
    return MidRaceMonteCarloSimulator(
        model or timed_fixtures.engine(),
        degradation_fingerprint(
            {
                "fixture": "assumed_vehicle_retain_strategy",
            }
        ),
        config
        or MonteCarloConfig(
            trials=2,
            seed=19,
        ),
        scenarios or quiet_scenarios(),
    )


def checkpoint(
    model=None,
    events=None,
    steps=8,
):
    history = (model or timed_fixtures.engine()).run(
        timed_fixtures.timed_state(
            slow=True,
        ),
        events or timed_fixtures.schedule(),
        maximum_steps=steps,
    )

    return MidRaceCheckpoint.from_history(history)


class MidRaceMonteCarloTests(TestCase):
    def test_observed_prefix_excludes_unobserved_future(self):
        first = checkpoint()

        second = checkpoint(
            events=timed_fixtures.schedule(
                RedFlagDirective(
                    9,
                    100.0,
                ),
                events=(
                    SimulationRaceEvent(
                        9,
                        weather=SimulationWeather.WET,
                    ),
                ),
            )
        )

        self.assertEqual(
            first.fingerprint(),
            second.fingerprint(),
        )

        self.assertEqual(
            conditional_schedule(
                first,
                quiet_scenarios(),
                7,
            ),
            conditional_schedule(
                second,
                quiet_scenarios(),
                7,
            ),
        )

        self.assertTrue(first.state.pending)

    def test_weather_conditioned_on_observed_state(self):
        observed = checkpoint(
            events=timed_fixtures.schedule(
                events=(
                    SimulationRaceEvent(
                        1,
                        weather=SimulationWeather.WET,
                    ),
                    SimulationRaceEvent(
                        2,
                        weather=SimulationWeather.WET,
                    ),
                )
            ),
            steps=5,
        )

        scenario = conditional_schedule(
            observed,
            quiet_scenarios(),
            12,
        )

        self.assertTrue(
            all(event.weather == SimulationWeather.WET for event in scenario.events.events)
        )

    def test_safety_car_continuation(self):
        observed = checkpoint(
            events=timed_fixtures.schedule(
                events=(
                    SimulationRaceEvent(
                        1,
                        condition=PitTrackCondition.SAFETY_CAR,
                    ),
                )
            ),
            steps=1,
        )

        scenario = conditional_schedule(
            observed,
            quiet_scenarios(),
            8,
        )

        self.assertEqual(
            scenario.events.event_for(2).condition,
            PitTrackCondition.SAFETY_CAR,
        )

        self.assertEqual(
            scenario.events.event_for(3).condition,
            PitTrackCondition.SAFETY_CAR,
        )

        self.assertEqual(
            scenario.events.event_for(4).condition,
            PitTrackCondition.GREEN,
        )

    def test_suspended_checkpoint_does_not_repeat_flag(self):
        model = timed_fixtures.engine()

        original = timed_fixtures.schedule(
            RedFlagDirective(
                2,
                125.0,
            )
        )

        full = model.run(
            timed_fixtures.timed_state(),
            original,
        )

        index = next(
            index
            for index, transition in enumerate(full.transitions)
            if transition.kind == TimedTransitionKind.RED_FLAG
        )

        observed = MidRaceCheckpoint.from_history(
            TimedRaceResult(
                full.initial_state,
                original,
                full.transitions[: index + 1],
            )
        )

        self.assertIsNotNone(observed.state.suspended_flag)

        result = simulator(model=model).run(observed)

        for trial in result.trials:
            branch = trial.branches[0]

            self.assertEqual(
                branch.transitions[0].kind,
                TimedTransitionKind.RESTART,
            )

            self.assertEqual(
                branch.final_state.suspension_seconds,
                125.0,
            )

            self.assertEqual(
                branch.final_state.served_red_flags,
                (2,),
            )

    def test_retired_driver_not_sampled_again(self):
        observed = checkpoint(
            events=timed_fixtures.schedule(
                events=(
                    SimulationRaceEvent(
                        1,
                        incidents=(
                            SimulationIncident(
                                "D01",
                                SimulationIncidentKind.MECHANICAL,
                                retirement=True,
                            ),
                        ),
                    ),
                )
            ),
            steps=1,
        )

        config = quiet_scenarios()

        config = replace(
            config,
            event_configuration=replace(
                config.event_configuration,
                mechanical_retirement_probability=1.0,
            ),
        )

        future = conditional_schedule(
            observed,
            config,
            3,
        )

        self.assertFalse(
            any(
                incident.driver_id == "D01"
                for event in future.events.events
                if event.race_lap >= observed.first_future_lap
                for incident in event.incidents
            )
        )

    def test_paired_strategy_and_determinism(self):
        observed = checkpoint()

        alternatives = (
            MidRaceAlternative("baseline"),
            MidRaceAlternative(
                "stop",
                CounterfactualStrategy(
                    "stop",
                    "D00",
                    (
                        PlannedPitStop(
                            6,
                            "D00_HARD",
                        ),
                    ),
                ),
            ),
        )

        model = simulator()

        result = model.run(
            observed,
            alternatives,
        )

        self.assertEqual(
            result.fingerprint(),
            model.run(
                observed,
                alternatives,
            ).fingerprint(),
        )

        for trial in result.trials:
            self.assertEqual(
                trial.branches[0].schedule,
                trial.branches[1].schedule,
            )

            self.assertEqual(
                trial.branches[0].initial_state,
                observed.state,
            )

        self.assertEqual(
            result.distribution_for(
                "baseline",
                "D02",
            ).trial_count,
            2,
        )

        self.assertGreater(
            result.distribution_for(
                "baseline",
                "D02",
            ).laps_down_statistics.mean,
            0,
        )

        self.assertEqual(
            len(
                result.compare(
                    "baseline",
                    "stop",
                    "D00",
                ).position_gains
            ),
            2,
        )

        self.assertFalse(result.deployment_authorized)

        model.verify(
            result,
            expected_fingerprint=result.fingerprint(),
        )

    def test_pending_lap_stop_cannot_be_changed(self):
        observed = checkpoint()

        proposal = observed.state.pending[0]

        identity = proposal.driver_id

        alternative = MidRaceAlternative(
            "invalid",
            CounterfactualStrategy(
                "invalid",
                identity,
                (
                    PlannedPitStop(
                        proposal.lap.race_lap,
                        f"{identity}_HARD",
                    ),
                ),
            ),
        )

        with self.assertRaises(RaceSimulationError):
            alternative.apply(observed.state)

    def test_trial_seed_tamper(self):
        model = simulator()

        result = model.run(checkpoint())

        trial = replace(
            result.trials[0],
            seed=result.trials[0].seed + 1,
        )

        with self.assertRaises(RaceSimulationError):
            replace(
                result,
                trials=(
                    trial,
                    *result.trials[1:],
                ),
            )

    def test_fingerprint_and_model_tamper(self):
        model = simulator()

        result = model.run(checkpoint())

        with self.assertRaises(RaceSimulationError):
            model.verify(
                result,
                expected_fingerprint="0" * 64,
            )

        altered = replace(
            result,
            model_fingerprint="1" * 64,
        )

        with self.assertRaises(RaceSimulationError):
            model.verify(altered)

    def test_replay_detects_event_state_tamper(self):
        model = timed_fixtures.engine()

        original = model.run(
            timed_fixtures.timed_state(),
            timed_fixtures.schedule(),
            maximum_steps=1,
        )

        transition = original.transitions[0]

        modified = replace(
            transition,
            after=replace(
                transition.after,
                review_count=1,
            ),
        )

        history = replace(
            original,
            transitions=(modified,),
        )

        with self.assertRaises(RaceSimulationError):
            verify_timed_history(
                model,
                history,
            )

        with self.assertRaises(RaceSimulationError):
            simulator(model=model).run(MidRaceCheckpoint.from_history(history))

    def test_remaining_workload_budget(self):
        model = simulator(
            config=MonteCarloConfig(
                trials=2,
                maximum_driver_laps=1,
            )
        )

        with self.assertRaises(MonteCarloBudgetError):
            model.run(checkpoint())

    def test_future_red_flags_and_pit_closures(self):
        observed = checkpoint()

        scenarios = quiet_scenarios(
            red_flag_probability=1.0,
            pit_closure_probability=1.0,
        )

        generated = conditional_schedule(
            observed,
            scenarios,
            3,
        )

        future = tuple(
            event
            for event in generated.events.events
            if event.race_lap >= observed.first_future_lap
        )

        self.assertTrue(future)

        self.assertTrue(all(event.pit_lane_closed for event in future))

        self.assertEqual(
            tuple(flag.race_lap for flag in generated.red_flags),
            tuple(event.race_lap for event in future),
        )

        result = simulator(scenarios=scenarios).run(observed)

        self.assertTrue(all(trial.branches[0].race_finished for trial in result.trials))

    def test_no_sampling_after_winner(self):
        model = timed_fixtures.engine()

        full = model.run(
            timed_fixtures.timed_state(slow=True),
            timed_fixtures.schedule(),
        )

        index = next(
            index
            for index, transition in enumerate(full.transitions)
            if transition.after.winner_id is not None and not transition.after.race_finished
        )

        observed = MidRaceCheckpoint.from_history(
            replace(
                full,
                transitions=full.transitions[: index + 1],
            )
        )

        config = quiet_scenarios(
            red_flag_probability=1.0,
            pit_closure_probability=1.0,
        )

        self.assertEqual(
            conditional_schedule(
                observed,
                config,
                6,
            ),
            observed.schedule,
        )

        result = simulator(
            model=model,
            scenarios=config,
        ).run(observed)

        self.assertEqual(
            result.trials[0].branches[0].final_state,
            full.final_state,
        )

    def test_scenario_provenance_tamper(self):
        result = simulator().run(checkpoint())

        with self.assertRaises(RaceSimulationError):
            replace(
                result,
                scenario_configuration=quiet_scenarios(red_flag_probability=1.0),
            )

    def test_fitted_adaptive_factory_integration(self):
        factory = weather_fixtures.adaptive_factory()

        model = MidRaceMonteCarloSimulator.from_factory(
            factory,
            MonteCarloConfig(trials=1),
            quiet_scenarios(),
        )

        history = model.engine.run(
            timed_fixtures.timed_state(weather_fixtures.mixed_state(wet_start=True)),
            TimedRaceSchedule(weather_fixtures.changing_weather()),
            maximum_steps=5,
        )

        result = model.run(MidRaceCheckpoint.from_history(history))

        self.assertEqual(
            result.model_fingerprint,
            factory.fingerprint(),
        )

        model.verify(result)

        self.assertTrue(result.trials[0].branches[0].race_finished)
