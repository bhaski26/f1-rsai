"""Phase 9.1/9.2 explanation integrity and paired clock accounting tests."""

from dataclasses import replace
from math import fsum
from unittest import TestCase

import test_race_live_strategy as live
from pydantic import ValidationError

from f1_rsai.modeling.race_live_strategy import (
    BASELINE_ID,
    LiveStrategyPolicy,
    LiveStrategyScore,
    evaluate_live_strategy,
)
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_outcome_distribution import (
    SimulationSampleStatistics,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_simulation_events import SimulationWeather
from f1_rsai.modeling.race_strategy_attribution import (
    RaceTimeFactor,
    account_completed_crossings,
    attribute_paired_time,
)
from f1_rsai.modeling.race_strategy_explanation import (
    EmpiricalSummary,
    PolicyGateEvidence,
    StrategyExplanation,
    explain_live_strategy,
    policy_gate_evidence,
    verify_strategy_explanation,
)


def setup_decision(
    *,
    weather=SimulationWeather.WET,
    policy=None,
    runner_changes=None,
):
    model = live.engine()

    view, features, context = live.live_inputs(
        model,
        weather=weather,
    )

    runner = live.simulator(model)

    if runner_changes is not None:
        runner = runner_changes(runner)

    decision = evaluate_live_strategy(
        view,
        features,
        context,
        runner,
        "D01",
        policy=(policy or LiveStrategyPolicy(lookahead_laps=1)),
    )

    return view, decision, runner


class StrategyExplanationTests(TestCase):
    def test_wet_recommendation_has_exact_plan_and_outcome_evidence(self):
        view, decision, runner = setup_decision()

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
        )

        self.assertEqual(
            explanation.recommended_alternative_id,
            decision.recommended_alternative_id,
        )

        self.assertEqual(
            explanation.selection_reason,
            "highest_eligible_risk_adjusted_gain",
        )

        selected = explanation.alternatives[0]

        self.assertTrue(selected.eligible)

        self.assertTrue(all(gate.passed for gate in selected.policy_gates))

        self.assertTrue(selected.initial_remaining_plan[0].tyre_set_id.endswith("_WET"))

        self.assertEqual(
            selected.outcomes.position.mean,
            decision.ranking[0].expected_position,
        )

        self.assertEqual(
            selected.paired_positions.improvement_probability,
            1.0,
        )

        self.assertEqual(
            selected.outcomes.win_probability,
            1.0,
        )

        self.assertEqual(
            selected.outcomes.podium_probability,
            1.0,
        )

        self.assertEqual(
            selected.outcomes.first_future_stop_lap.sample_count,
            2,
        )

        self.assertFalse(explanation.historically_calibrated)

        self.assertFalse(explanation.deployment_authorized)

    def test_baseline_only_and_search_truncation(self):
        view, decision, runner = setup_decision(policy=LiveStrategyPolicy(maximum_alternatives=1))

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
        )

        self.assertEqual(
            explanation.selection_reason,
            "baseline_only",
        )

        self.assertTrue(explanation.candidate_search_truncated)

        self.assertEqual(
            explanation.recommended_alternative_id,
            BASELINE_ID,
        )

        self.assertIsNone(explanation.alternatives[0].paired_positions)

        self.assertIsNone(explanation.alternatives[0].time_attribution)

    def test_policy_rejection_has_explicit_failed_gate(self):
        view, decision, runner = setup_decision(
            policy=LiveStrategyPolicy(
                minimum_expected_position_gain=100.0,
                lookahead_laps=1,
            )
        )

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
        )

        self.assertEqual(
            explanation.selection_reason,
            "no_eligible_alternative",
        )

        self.assertEqual(
            explanation.recommended_alternative_id,
            BASELINE_ID,
        )

        for item in explanation.alternatives[1:]:
            self.assertFalse(item.eligible)

            self.assertFalse(item.policy_gates[0].passed)

    def test_exact_gate_boundaries(self):
        baseline = LiveStrategyScore(
            BASELINE_ID,
            4.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            True,
        )

        candidate = LiveStrategyScore(
            "candidate",
            3.5,
            0.5,
            0.5,
            0.25,
            0.875,
            0.0,
            0.25,
            True,
        )

        policy = LiveStrategyPolicy(
            minimum_expected_position_gain=0.5,
            maximum_deterioration_probability=0.25,
            maximum_finish_probability_loss=0.125,
        )

        checks = policy_gate_evidence(
            candidate,
            baseline,
            policy,
        )

        self.assertTrue(all(gate.passed for gate in checks))

        zero = policy_gate_evidence(
            replace(
                candidate,
                risk_adjusted_gain=0.0,
            ),
            baseline,
            policy,
        )

        self.assertFalse(zero[-1].passed)

        with self.assertRaises(ValidationError):
            PolicyGateEvidence(
                code="bad",
                actual=0.0,
                operator="gt",
                threshold=0.0,
                passed=True,
            )

    def test_roundtrip_verification_and_tampering(self):
        view, decision, runner = setup_decision()

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
        )

        restored = StrategyExplanation.model_validate_json(explanation.model_dump_json())

        self.assertEqual(
            restored,
            explanation,
        )

        self.assertEqual(
            restored.fingerprint(),
            explanation.fingerprint(),
        )

        verify_strategy_explanation(
            view,
            decision,
            runner,
            restored,
            expected_fingerprint=explanation.fingerprint(),
        )

        with self.assertRaises(RaceSimulationError):
            verify_strategy_explanation(
                view,
                decision,
                runner,
                explanation.model_copy(update={"assumption_source": "forged"}),
            )

        with self.assertRaises(RaceSimulationError):
            verify_strategy_explanation(
                view,
                decision,
                runner,
                explanation,
                expected_fingerprint="f" * 64,
            )

    def test_unverified_upstream_ranking_is_rejected(self):
        view, decision, runner = setup_decision()

        score = replace(
            decision.ranking[0],
            expected_position=99.0,
        )

        altered = replace(
            decision,
            ranking=(
                score,
                *decision.ranking[1:],
            ),
        )

        with self.assertRaises(RaceSimulationError):
            explain_live_strategy(
                view,
                altered,
                runner,
            )

    def test_single_trial_uncertainty_is_not_invented(self):
        summary = EmpiricalSummary.from_statistics(SimulationSampleStatistics((3.0,)))

        self.assertEqual(
            summary.p05,
            3.0,
        )

        self.assertEqual(
            summary.p95,
            3.0,
        )

        self.assertIsNone(summary.standard_error)


class StrategyAttributionTests(TestCase):
    def test_wet_component_gains_balance(self):
        view, decision, runner = setup_decision()

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
        )

        attribution = explanation.alternatives[0].time_attribution

        self.assertEqual(
            attribution.comparable_trial_count,
            2,
        )

        self.assertFalse(attribution.causal_attribution)

        means = {item.factor: item.seconds for item in attribution.mean_factor_gains}

        self.assertGreater(
            means[RaceTimeFactor.TYRE_WEATHER],
            0.0,
        )

        self.assertLess(
            means[RaceTimeFactor.PIT_LOSS],
            0.0,
        )

        self.assertAlmostEqual(
            fsum(means.values()),
            attribution.mean_time_gain_seconds,
        )

        comparison = decision.monte_carlo.compare(
            BASELINE_ID,
            decision.recommended_alternative_id,
            decision.driver_id,
        )

        self.assertAlmostEqual(
            attribution.mean_time_gain_seconds,
            comparison.time_gain_statistics.mean,
        )

    def test_each_branch_crossing_clock_balances(self):
        _, decision, _ = setup_decision()

        for trial in decision.monte_carlo.trials:
            for branch in trial.branches:
                for driver_id in ("D00", "D01"):
                    accounting = account_completed_crossings(
                        branch,
                        driver_id,
                    )

                    initial = branch.initial_state.vehicle.race.driver_for(driver_id)

                    final = branch.final_state.vehicle.race.driver_for(driver_id)

                    self.assertEqual(
                        accounting.completed_laps,
                        (final.completed_laps - initial.completed_laps),
                    )

                    self.assertAlmostEqual(
                        accounting.elapsed_change_seconds,
                        (final.elapsed_time_seconds - initial.elapsed_time_seconds),
                    )

                    self.assertAlmostEqual(
                        fsum(item.seconds for item in accounting.factors),
                        accounting.elapsed_change_seconds,
                    )

    def test_retired_pairs_have_no_fabricated_time_gain(self):
        def retire(runner):
            scenarios = replace(
                runner.scenario_configuration,
                event_configuration=replace(
                    runner.scenario_configuration.event_configuration,
                    mechanical_retirement_probability=1.0,
                ),
            )

            return MidRaceMonteCarloSimulator(
                runner.engine,
                runner.model_fingerprint,
                runner.configuration,
                scenarios,
            )

        view, decision, runner = setup_decision(runner_changes=retire)

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
        )

        for item in explanation.alternatives[1:]:
            paired = item.time_attribution

            self.assertEqual(
                paired.excluded_nonfinish_count,
                2,
            )

            self.assertEqual(
                paired.comparable_trial_count,
                0,
            )

            self.assertIsNone(paired.mean_time_gain_seconds)

            self.assertEqual(
                paired.mean_factor_gains,
                (),
            )

    def test_different_finished_distances_are_excluded(self):
        model = live.engine()

        vehicle_model = model.event_engine.vehicle_engine.vehicle_model

        config = replace(
            model.event_engine.weather_configuration,
            slick_wet_penalty_seconds=90.0,
        )

        vehicle_model.weather_configuration = config

        model.event_engine.weather_configuration = config

        view, features, context = live.live_inputs(
            model,
            weather=SimulationWeather.WET,
        )

        runner = live.simulator(model)

        decision = evaluate_live_strategy(
            view,
            features,
            context,
            runner,
            "D01",
            policy=LiveStrategyPolicy(lookahead_laps=1),
        )

        alternative = next(
            item.alternative_id
            for item in decision.monte_carlo.alternatives
            if item.alternative_id.endswith("_WET")
        )

        result = attribute_paired_time(
            decision.monte_carlo,
            BASELINE_ID,
            alternative,
            "D00",
        )

        self.assertEqual(
            result.excluded_distance_count,
            2,
        )

        self.assertEqual(
            result.comparable_trial_count,
            0,
        )

        self.assertIsNone(result.mean_time_gain_seconds)

    def test_red_flag_clock_waits_and_suspension_scope(self):
        def flags(runner):
            scenarios = replace(
                runner.scenario_configuration,
                red_flag_probability=1.0,
                red_flag_suspension_seconds=60.0,
                rolling_restart_probability=0.0,
            )

            return MidRaceMonteCarloSimulator(
                runner.engine,
                runner.model_fingerprint,
                runner.configuration,
                scenarios,
            )

        _, decision, _ = setup_decision(runner_changes=flags)

        branch = decision.monte_carlo.trials[0].branches[0]

        self.assertGreater(
            branch.final_state.suspension_seconds,
            0.0,
        )

        accounting = account_completed_crossings(
            branch,
            "D01",
        )

        factors = {item.factor: item.seconds for item in accounting.factors}

        self.assertGreater(
            factors[RaceTimeFactor.BETWEEN_CROSSINGS],
            0.0,
        )

        final = branch.final_state.vehicle.race.driver_for("D01")

        initial = branch.initial_state.vehicle.race.driver_for("D01")

        self.assertAlmostEqual(
            accounting.elapsed_change_seconds,
            (final.elapsed_time_seconds - initial.elapsed_time_seconds),
        )

        self.assertAlmostEqual(
            fsum(factors.values()),
            accounting.elapsed_change_seconds,
        )
