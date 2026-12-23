"""Cross-layer acceptance tests for Phase 9 explainable race strategy."""

from dataclasses import replace
from math import fsum
from tempfile import TemporaryDirectory
from unittest import TestCase

import test_race_live_strategy as live
from test_race_strategy_explanation import setup_decision
from test_race_strategy_sensitivity import (
    stress_cases,
    strict_policy,
)

from f1_rsai.data.telemetry_contract import (
    TelemetrySurface,
    TelemetryWeather,
)
from f1_rsai.data.telemetry_state_reconstruction import (
    TelemetryRaceStateTracker,
)
from f1_rsai.data.telemetry_store import (
    TelemetryArchive,
    TelemetryArchiveStore,
)
from f1_rsai.modeling.race_live_features import (
    build_live_features,
)
from f1_rsai.modeling.race_live_strategy import (
    BASELINE_ID,
    LiveStrategyPolicy,
    evaluate_live_strategy,
)
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_simulation_events import SimulationWeather
from f1_rsai.modeling.race_strategy_explanation import (
    explain_live_strategy,
)
from f1_rsai.modeling.race_strategy_history import (
    StrategyDecisionHistory,
    StrategyHistoryRecord,
    decode_strategy_history,
    encode_strategy_history,
)
from f1_rsai.modeling.race_strategy_reporting import (
    build_strategy_report,
    verify_strategy_report,
)
from f1_rsai.modeling.race_strategy_sensitivity import (
    evaluate_strategy_sensitivity,
)


class Phase9AcceptanceTests(TestCase):
    def test_durable_telemetry_to_verified_decision_history(self):
        model = live.engine()

        original_view, _, context = live.live_inputs(
            model,
            weather=SimulationWeather.WET,
        )

        runner = live.simulator(model)

        tracker = TelemetryRaceStateTracker.start(live.CONFIG).advance(
            original_view.records,
            original_view.cutoff_ms,
        )

        policy = LiveStrategyPolicy(lookahead_laps=1)

        inference = live.inference()

        with TemporaryDirectory() as directory:
            store = TelemetryArchiveStore(directory)

            first_digest = store.publish(
                TelemetryArchive(journal=tracker.journal),
                expected_head=None,
            )

            view = store.load(first_digest).journal.as_of(original_view.cutoff_ms)

            self.assertEqual(
                view,
                original_view,
            )

            features = build_live_features(
                view,
                live.CONFIG,
                live.CIRCUIT,
                inference=inference,
            )

            decision = evaluate_live_strategy(
                view,
                features,
                context,
                runner,
                "D01",
                policy=policy,
                inference=inference,
            )

            decision_digest = decision.fingerprint()
            checkpoint_digest = context.checkpoint.fingerprint()

            explanation = explain_live_strategy(
                view,
                decision,
                runner,
                inference=inference,
            )

            sensitivity = evaluate_strategy_sensitivity(
                view,
                decision,
                runner,
                scenario_cases=stress_cases(runner),
                policy_cases=(strict_policy(decision),),
                inference=inference,
            )

            report = build_strategy_report(
                view,
                decision,
                runner,
                explanation,
                sensitivity=sensitivity,
                inference=inference,
            )

            self.assertTrue(explanation.recommended_alternative_id.endswith("_WET"))

            self.assertEqual(
                report.sensitivity.robust_recommendation_id,
                BASELINE_ID,
            )

            self.assertEqual(
                decision.fingerprint(),
                decision_digest,
            )

            self.assertEqual(
                context.checkpoint.fingerprint(),
                checkpoint_digest,
            )

            initial = StrategyDecisionHistory(
                session=view.session,
                circuit_id=live.CIRCUIT,
                driver_id="D01",
            )

            first = initial.append_verified(
                view,
                decision,
                runner,
                report,
                sensitivity=sensitivity,
                inference=inference,
            )

            self.assertEqual(
                initial.records,
                (),
            )

            saved = encode_strategy_history(first)

            later_cutoff = view.cutoff_ms + 500

            late = live.envelope(
                "late_rainfall",
                view.cutoff_ms - 1,
                TelemetryWeather(
                    surface=TelemetrySurface.WET,
                    rainfall=True,
                ),
                available=later_cutoff,
            )

            advanced = tracker.advance(
                (late,),
                later_cutoff,
            )

            next_digest = store.publish(
                TelemetryArchive(journal=advanced.journal),
                expected_head=first_digest,
            )

            restored = store.load(next_digest)

            old_view = restored.journal.as_of(view.cutoff_ms)

            next_view = restored.journal.as_of(later_cutoff)

            self.assertEqual(
                old_view,
                view,
            )

            restored_history = decode_strategy_history(
                saved,
                expected_fingerprint=first.fingerprint(),
            )

            restored_history.verify_against_view(next_view)

            verify_strategy_report(
                old_view,
                decision,
                runner,
                restored_history.records[0].report,
                sensitivity=sensitivity,
                inference=inference,
                expected_fingerprint=report.fingerprint(),
            )

            next_features = build_live_features(
                next_view,
                live.CONFIG,
                live.CIRCUIT,
                inference=inference,
            )

            self.assertIsNone(features.observed.weather.rainfall.current_value)

            self.assertIs(
                next_features.observed.weather.rainfall.current_value,
                True,
            )

            next_decision = evaluate_live_strategy(
                next_view,
                next_features,
                context,
                runner,
                "D01",
                policy=policy,
                inference=inference,
            )

            next_explanation = explain_live_strategy(
                next_view,
                next_decision,
                runner,
                inference=inference,
            )

            next_report = build_strategy_report(
                next_view,
                next_decision,
                runner,
                next_explanation,
                inference=inference,
            )

            second = restored_history.append_verified(
                next_view,
                next_decision,
                runner,
                next_report,
                inference=inference,
            )

            self.assertEqual(
                len(second.records),
                2,
            )

            self.assertEqual(
                second.records[0],
                first.records[0],
            )

            self.assertEqual(
                second.records[1].previous_record_fingerprint,
                first.head_fingerprint,
            )

            self.assertNotEqual(
                first.fingerprint(),
                second.fingerprint(),
            )

            self.assertEqual(
                decode_strategy_history(
                    encode_strategy_history(second),
                    expected_fingerprint=second.fingerprint(),
                ),
                second,
            )

            second.verify_against_view(
                next_view,
                expected_fingerprint=second.fingerprint(),
            )

    def test_dry_inference_and_report_are_reproducible(self):
        model = live.engine()

        view, _, context = live.live_inputs(model)

        runner = live.simulator(model)
        inference = live.inference()

        features = build_live_features(
            view,
            live.CONFIG,
            live.CIRCUIT,
            inference=inference,
        )

        decision = evaluate_live_strategy(
            view,
            features,
            context,
            runner,
            "D00",
            policy=LiveStrategyPolicy(lookahead_laps=1),
            inference=inference,
        )

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
            inference=inference,
        )

        first = build_strategy_report(
            view,
            decision,
            runner,
            explanation,
            inference=inference,
        )

        repeated = build_strategy_report(
            view,
            decision,
            runner,
            explain_live_strategy(
                view,
                decision,
                runner,
                inference=inference,
            ),
            inference=inference,
        )

        self.assertEqual(
            first,
            repeated,
        )

        self.assertEqual(
            first.markdown(),
            repeated.markdown(),
        )

        self.assertEqual(
            first.fingerprint(),
            repeated.fingerprint(),
        )

        self.assertIsNotNone(features.inference_fingerprint)

        with self.assertRaises(RaceSimulationError):
            verify_strategy_report(
                view,
                decision,
                runner,
                first,
            )

        verify_strategy_report(
            view,
            decision,
            runner,
            first,
            inference=inference,
            expected_fingerprint=first.fingerprint(),
        )

    def test_rehashed_forgery_requires_trusted_digest_or_reproduction(self):
        view, decision, runner = setup_decision()

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
        )

        sensitivity = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=stress_cases(runner),
        )

        report = build_strategy_report(
            view,
            decision,
            runner,
            explanation,
            sensitivity=sensitivity,
        )

        history = StrategyDecisionHistory(
            session=view.session,
            circuit_id=live.CIRCUIT,
            driver_id=decision.driver_id,
        ).append_verified(
            view,
            decision,
            runner,
            report,
            sensitivity=sensitivity,
        )

        summary = report.sensitivity

        self.assertIsNotNone(summary)

        changed = summary.scenarios[0].model_copy(
            update={
                "reference_position_gain": 999.0,
            }
        )

        forged_summary = summary.model_copy(
            update={
                "scenarios": (
                    changed,
                    *summary.scenarios[1:],
                )
            }
        )

        forged_report = report.model_copy(
            update={
                "sensitivity": forged_summary,
            }
        )

        record = StrategyHistoryRecord(
            sequence=1,
            previous_record_fingerprint=None,
            report=forged_report,
            report_fingerprint=forged_report.fingerprint(),
            markdown_sha256=forged_report.markdown_fingerprint(),
        )

        forged = StrategyDecisionHistory(
            session=view.session,
            circuit_id=live.CIRCUIT,
            driver_id=decision.driver_id,
            records=(record,),
        )

        payload = encode_strategy_history(forged)

        self.assertNotEqual(
            forged.fingerprint(),
            history.fingerprint(),
        )

        with self.assertRaises(RaceSimulationError):
            decode_strategy_history(
                payload,
                expected_fingerprint=history.fingerprint(),
            )

        with self.assertRaises(RaceSimulationError):
            verify_strategy_report(
                view,
                decision,
                runner,
                forged_report,
                sensitivity=sensitivity,
            )

        # An unanchored hash chain is not an authentication mechanism.
        decoded = decode_strategy_history(payload)

        decoded.verify_against_view(view)

        self.assertEqual(
            decoded,
            forged,
        )

    def test_risk_rejection_and_clock_accounting_preserve_evidence(self):
        policy = LiveStrategyPolicy(
            lookahead_laps=1,
            minimum_expected_position_gain=100.0,
        )

        view, decision, runner = setup_decision(policy=policy)

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
        )

        report = build_strategy_report(
            view,
            decision,
            runner,
            explanation,
        )

        self.assertEqual(
            explanation.recommended_alternative_id,
            BASELINE_ID,
        )

        self.assertEqual(
            explanation.selection_reason,
            "no_eligible_alternative",
        )

        wet = next(
            item for item in explanation.alternatives if item.alternative_id.endswith("_WET")
        )

        self.assertFalse(wet.eligible)

        gate = next(
            item for item in wet.policy_gates if item.code == "minimum_expected_position_gain"
        )

        self.assertFalse(gate.passed)

        self.assertEqual(
            gate.threshold,
            100.0,
        )

        self.assertLess(
            gate.actual,
            gate.threshold,
        )

        attribution = wet.time_attribution

        self.assertIsNotNone(attribution)

        self.assertGreater(
            attribution.comparable_trial_count,
            0,
        )

        self.assertAlmostEqual(
            fsum(item.seconds for item in attribution.mean_factor_gains),
            attribution.mean_time_gain_seconds,
            places=6,
        )

        self.assertFalse(attribution.causal_attribution)

        self.assertFalse(report.deployment_authorized)

        self.assertIn(
            "100.0 - FAIL",
            report.markdown(),
        )

        self.assertIn(
            "not proof of causation",
            report.markdown(),
        )

    def test_single_trial_report_does_not_invent_sampling_precision(self):
        def one_trial(runner):
            return MidRaceMonteCarloSimulator(
                runner.engine,
                runner.model_fingerprint,
                replace(
                    runner.configuration,
                    trials=1,
                ),
                runner.scenario_configuration,
            )

        view, decision, runner = setup_decision(runner_changes=one_trial)

        explanation = explain_live_strategy(
            view,
            decision,
            runner,
        )

        report = build_strategy_report(
            view,
            decision,
            runner,
            explanation,
        )

        self.assertEqual(
            explanation.trial_count,
            1,
        )

        for item in explanation.alternatives:
            self.assertIsNone(item.outcomes.position.standard_error)

        self.assertIn(
            "Position mean standard error: unavailable",
            report.markdown(),
        )

        self.assertFalse(explanation.historically_calibrated)

        self.assertFalse(report.deployment_authorized)
