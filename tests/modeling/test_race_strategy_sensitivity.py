"""Phase 9.3 future-scenario sensitivity, policy what-if and robustness tests."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from test_race_strategy_explanation import setup_decision

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_live_strategy import BASELINE_ID
from f1_rsai.modeling.race_monte_carlo import MonteCarloBudgetError
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_strategy_sensitivity import (
    REFERENCE_SCENARIO_ID,
    RiskPolicyCase,
    ScenarioStressCase,
    SensitivityBudget,
    evaluate_strategy_sensitivity,
    verify_strategy_sensitivity,
)


def stress_cases(runner):
    base = runner.scenario_configuration

    return (
        ScenarioStressCase(
            "drying_track",
            replace(
                base,
                event_configuration=replace(
                    base.event_configuration,
                    rain_end_probability=1.0,
                ),
            ),
        ),
        ScenarioStressCase(
            "future_pit_closure",
            replace(
                base,
                pit_closure_probability=1.0,
            ),
        ),
    )


def strict_policy(decision):
    return RiskPolicyCase(
        "strict_position_gain",
        replace(
            decision.policy,
            minimum_expected_position_gain=100.0,
        ),
    )


class StrategySensitivityTests(TestCase):
    def test_drying_and_pit_closure_change_recommendation(self):
        view, decision, runner = setup_decision()

        cases = stress_cases(runner)

        report = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=cases,
        )

        self.assertTrue(report.reference_recommendation_id.endswith("_WET"))

        self.assertEqual(
            report.scenario_for("drying_track").recommended_alternative_id,
            BASELINE_ID,
        )

        self.assertEqual(
            report.scenario_for("future_pit_closure").recommended_alternative_id,
            BASELINE_ID,
        )

        self.assertEqual(
            report.robust_recommendation_id,
            BASELINE_ID,
        )

        self.assertFalse(report.reference_recommendation_robust)

        self.assertFalse(report.deployment_authorized)

        wet = next(
            score for score in report.robust_ranking if score.alternative_id.endswith("_WET")
        )

        self.assertEqual(
            wet.eligible_scenario_count,
            1,
        )

        self.assertEqual(
            wet.winning_scenario_count,
            1,
        )

        self.assertEqual(
            wet.scenario_count,
            3,
        )

        self.assertEqual(
            wet.minimum_expected_position_gain,
            0.0,
        )

        self.assertGreater(
            wet.maximum_expected_position_gain,
            0.0,
        )

        self.assertEqual(
            wet.unweighted_winner_fraction,
            1 / 3,
        )

        self.assertIsNone(wet.maximum_eligible_regret)

        baseline = report.robust_ranking[0]

        self.assertTrue(baseline.eligible_in_all_scenarios)

        self.assertEqual(
            baseline.maximum_eligible_regret,
            1.0,
        )

    def test_stress_preserves_checkpoint_prefix_candidates_and_seeds(self):
        view, decision, runner = setup_decision()

        report = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=stress_cases(runner),
        )

        reference = report.scenario_for(REFERENCE_SCENARIO_ID)

        self.assertIs(
            reference.monte_carlo,
            decision.monte_carlo,
        )

        checkpoint = decision.context.checkpoint

        for assessment in report.scenario_assessments:
            result = assessment.monte_carlo

            self.assertEqual(
                result.checkpoint,
                checkpoint,
            )

            self.assertEqual(
                result.alternatives,
                decision.candidates.alternatives,
            )

            self.assertEqual(
                result.configuration,
                decision.monte_carlo.configuration,
            )

            self.assertEqual(
                result.engine_fingerprint,
                reference.monte_carlo.engine_fingerprint,
            )

            self.assertEqual(
                tuple(trial.seed for trial in result.trials),
                tuple(trial.seed for trial in reference.monte_carlo.trials),
            )

            for trial in result.trials:
                self.assertTrue(all(branch.schedule == trial.schedule for branch in trial.branches))

                for event in checkpoint.schedule.events.events:
                    self.assertEqual(
                        trial.schedule.events.event_for(event.race_lap),
                        event,
                    )

    def test_policy_only_rescores_without_new_trials(self):
        view, decision, runner = setup_decision()

        with patch.object(
            runner,
            "run",
            side_effect=AssertionError("Unexpected trial generation"),
        ):
            report = evaluate_strategy_sensitivity(
                view,
                decision,
                runner,
                policy_cases=(strict_policy(decision),),
            )

        self.assertEqual(
            len(report.scenario_assessments),
            1,
        )

        self.assertEqual(
            report.robust_recommendation_id,
            decision.recommended_alternative_id,
        )

        scenario = report.policy_assessments[0]

        self.assertEqual(
            scenario.recommended_alternative_id,
            BASELINE_ID,
        )

        self.assertEqual(
            scenario.monte_carlo_fingerprint,
            decision.monte_carlo.fingerprint(),
        )

        verify_strategy_sensitivity(
            view,
            decision,
            runner,
            report,
        )

    def test_policy_what_if_cannot_change_search_or_reconciliation(self):
        view, decision, runner = setup_decision()

        cases = (
            replace(
                decision.policy,
                lookahead_laps=2,
            ),
            replace(
                decision.policy,
                maximum_alternatives=1,
            ),
            replace(
                decision.policy,
                maximum_checkpoint_lag_ms=0,
            ),
        )

        for policy in cases:
            with (
                self.subTest(policy=policy),
                self.assertRaises(RaceSimulationError),
            ):
                evaluate_strategy_sensitivity(
                    view,
                    decision,
                    runner,
                    policy_cases=(
                        RiskPolicyCase(
                            "invalid",
                            policy,
                        ),
                    ),
                )

    def test_duplicate_and_reserved_cases_rejected(self):
        view, decision, runner = setup_decision()

        first, second = stress_cases(runner)

        with self.assertRaises(RaceSimulationError):
            ScenarioStressCase(
                REFERENCE_SCENARIO_ID,
                runner.scenario_configuration,
            )

        with self.assertRaises(RaceSimulationError):
            RiskPolicyCase(
                REFERENCE_SCENARIO_ID,
                decision.policy,
            )

        cases = (
            (
                first,
                replace(
                    second,
                    scenario_id=first.scenario_id,
                ),
            ),
            (
                first,
                replace(
                    first,
                    scenario_id="duplicate",
                ),
            ),
            (
                ScenarioStressCase(
                    "same",
                    runner.scenario_configuration,
                ),
            ),
        )

        for items in cases:
            with (
                self.subTest(items=items),
                self.assertRaises(RaceSimulationError),
            ):
                evaluate_strategy_sensitivity(
                    view,
                    decision,
                    runner,
                    scenario_cases=items,
                )

        with self.assertRaises(RaceSimulationError):
            evaluate_strategy_sensitivity(
                view,
                decision,
                runner,
            )

        with self.assertRaises(RaceSimulationError):
            evaluate_strategy_sensitivity(
                view,
                decision,
                runner,
                policy_cases=(
                    RiskPolicyCase(
                        "same",
                        decision.policy,
                    ),
                ),
            )

    def test_combined_workload_and_case_budget(self):
        view, decision, runner = setup_decision()

        cases = stress_cases(runner)

        with patch.object(
            runner,
            "verify",
            side_effect=AssertionError("Unexpected replay"),
        ):
            for budget in (
                SensitivityBudget(maximum_stress_cases=1),
                SensitivityBudget(maximum_total_driver_laps=1),
            ):
                with (
                    self.subTest(budget=budget),
                    self.assertRaises(MonteCarloBudgetError),
                ):
                    evaluate_strategy_sensitivity(
                        view,
                        decision,
                        runner,
                        scenario_cases=cases,
                        budget=budget,
                    )

    def test_stable_case_preserves_reference_recommendation(self):
        view, decision, runner = setup_decision()

        stress = ScenarioStressCase(
            "standing_if_red",
            replace(
                runner.scenario_configuration,
                rolling_restart_probability=0.0,
            ),
        )

        report = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=(stress,),
        )

        self.assertTrue(report.reference_recommendation_robust)

        self.assertEqual(
            report.robust_ranking[0].unweighted_winner_fraction,
            1.0,
        )

        self.assertTrue(report.robust_ranking[0].eligible_in_all_scenarios)

        self.assertEqual(
            report.robust_ranking[0].maximum_eligible_regret,
            0.0,
        )

    def test_deterministic_report_and_original_decision_immutability(self):
        view, decision, runner = setup_decision()

        original = decision.fingerprint()

        cases = stress_cases(runner)

        policies = (strict_policy(decision),)

        report = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=cases,
            policy_cases=policies,
            expected_decision_fingerprint=original,
        )

        repeat = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=cases,
            policy_cases=policies,
        )

        self.assertEqual(
            repeat.fingerprint(),
            report.fingerprint(),
        )

        self.assertEqual(
            decision.fingerprint(),
            original,
        )

        verify_strategy_sensitivity(
            view,
            decision,
            runner,
            report,
            expected_fingerprint=report.fingerprint(),
        )

    def test_reconstructed_rankings_and_case_provenance_reject_tampering(self):
        view, decision, runner = setup_decision()

        report = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=stress_cases(runner),
            policy_cases=(strict_policy(decision),),
        )

        altered_score = replace(
            report.robust_ranking[0],
            minimum_risk_adjusted_gain=999.0,
        )

        forged_summary = replace(
            report,
            robust_ranking=(
                altered_score,
                *report.robust_ranking[1:],
            ),
        )

        forged_case = replace(
            report.scenario_assessments[1],
            monte_carlo=(report.scenario_assessments[2].monte_carlo),
        )

        forged_assessment = replace(
            report,
            scenario_assessments=(
                report.scenario_assessments[0],
                forged_case,
                report.scenario_assessments[2],
            ),
        )

        forged_policy = replace(
            report,
            policy_assessments=(),
        )

        for forged in (
            forged_summary,
            forged_assessment,
            forged_policy,
        ):
            with self.assertRaises(RaceSimulationError):
                verify_strategy_sensitivity(
                    view,
                    decision,
                    runner,
                    forged,
                )

        with self.assertRaises(RaceSimulationError):
            verify_strategy_sensitivity(
                view,
                decision,
                runner,
                report,
                expected_fingerprint="f" * 64,
            )

    def test_retirement_stress_retains_outcome_risk(self):
        view, decision, runner = setup_decision()

        base = runner.scenario_configuration

        case = ScenarioStressCase(
            "mechanical_retirement",
            replace(
                base,
                event_configuration=replace(
                    base.event_configuration,
                    mechanical_retirement_probability=1.0,
                ),
            ),
        )

        report = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=(case,),
        )

        assessment = report.scenario_for("mechanical_retirement")

        self.assertTrue(all(score.finish_probability == 0.0 for score in assessment.ranking))

        self.assertTrue(
            all(score.minimum_finish_probability == 0.0 for score in report.robust_ranking)
        )

        self.assertEqual(
            report.robust_recommendation_id,
            BASELINE_ID,
        )

    def test_future_safety_car_stress_has_real_neutralized_events(self):
        view, decision, runner = setup_decision()

        base = runner.scenario_configuration

        case = ScenarioStressCase(
            "future_safety_car",
            replace(
                base,
                event_configuration=replace(
                    base.event_configuration,
                    safety_car_probability=1.0,
                ),
            ),
        )

        report = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=(case,),
        )

        assessment = report.scenario_for("future_safety_car")

        first_future_lap = decision.context.checkpoint.first_future_lap

        for trial in assessment.monte_carlo.trials:
            self.assertEqual(
                trial.schedule.events.event_for(first_future_lap).condition,
                PitTrackCondition.SAFETY_CAR,
            )

        verify_strategy_sensitivity(
            view,
            decision,
            runner,
            report,
        )
