"""Phase 9.4 report fidelity and immutable decision history."""

from hashlib import sha256
from unittest import TestCase

import test_race_live_strategy as live
from pydantic import ValidationError
from test_race_strategy_explanation import setup_decision
from test_race_strategy_sensitivity import (
    stress_cases,
    strict_policy,
)

from f1_rsai.data.telemetry_contract import (
    TelemetrySurface,
    TelemetryWeather,
)
from f1_rsai.modeling.race_live_features import build_live_features
from f1_rsai.modeling.race_live_strategy import (
    BASELINE_ID,
    evaluate_live_strategy,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_strategy_explanation import explain_live_strategy
from f1_rsai.modeling.race_strategy_history import (
    StrategyDecisionHistory,
    StrategyHistoryRecord,
    decode_strategy_history,
    encode_strategy_history,
)
from f1_rsai.modeling.race_strategy_reporting import (
    StrategyReport,
    _safe,
    build_strategy_report,
    verify_strategy_report,
)
from f1_rsai.modeling.race_strategy_sensitivity import (
    evaluate_strategy_sensitivity,
)


class StrategyReportingTests(TestCase):
    def setUp(self):
        (
            self.view,
            self.decision,
            self.runner,
        ) = setup_decision()

        self.explanation = explain_live_strategy(
            self.view,
            self.decision,
            self.runner,
        )

        self.report = build_strategy_report(
            self.view,
            self.decision,
            self.runner,
            self.explanation,
        )

    def sensitivity(self):
        return evaluate_strategy_sensitivity(
            self.view,
            self.decision,
            self.runner,
            scenario_cases=stress_cases(self.runner),
            policy_cases=(strict_policy(self.decision),),
        )

    def history(self, **changes):
        return StrategyDecisionHistory(
            session=self.view.session,
            circuit_id=live.CIRCUIT,
            driver_id="D01",
            **changes,
        )

    def append(self, history):
        return history.append_verified(
            self.view,
            self.decision,
            self.runner,
            self.report,
        )

    def later_decision(self, *, backdated=False):
        cutoff = self.view.cutoff_ms + 500

        receipt = live.envelope(
            "new_weather",
            (self.view.cutoff_ms if backdated else cutoff),
            TelemetryWeather(surface=TelemetrySurface.WET),
        )

        view = live.view_for(
            (
                *self.view.records,
                receipt,
            ),
            cutoff,
        )

        features = build_live_features(
            view,
            live.CONFIG,
            live.CIRCUIT,
        )

        decision = evaluate_live_strategy(
            view,
            features,
            self.decision.context,
            self.runner,
            self.decision.driver_id,
            policy=self.decision.policy,
        )

        explanation = explain_live_strategy(
            view,
            decision,
            self.runner,
        )

        report = build_strategy_report(
            view,
            decision,
            self.runner,
            explanation,
        )

        return view, decision, report

    def test_report_roundtrip_and_rendering(self):
        markdown = self.report.markdown()

        self.assertIn(
            "Availability cutoff:",
            markdown,
        )

        self.assertIn(
            "Initial plan: pit lap 3",
            markdown,
        )

        self.assertIn(
            "Observed position: unavailable",
            markdown,
        )

        self.assertIn(
            "mean clock gain",
            markdown.lower(),
        )

        self.assertIn(
            "No sensitivity assessment supplied.",
            markdown,
        )

        self.assertIn(
            "Production deployment authorization: false",
            markdown,
        )

        self.assertIn(
            self.explanation.decision_fingerprint,
            markdown,
        )

        self.assertEqual(
            self.report.markdown_fingerprint(),
            sha256(markdown.encode()).hexdigest(),
        )

        restored = StrategyReport.model_validate_json(self.report.model_dump_json())

        self.assertEqual(
            restored,
            self.report,
        )

        self.assertEqual(
            restored.markdown(),
            markdown,
        )

        verify_strategy_report(
            self.view,
            self.decision,
            self.runner,
            restored,
            expected_fingerprint=self.report.fingerprint(),
        )

    def test_sensitivity_is_distinct_from_original_recommendation(self):
        sensitivity = self.sensitivity()

        report = build_strategy_report(
            self.view,
            self.decision,
            self.runner,
            self.explanation,
            sensitivity=sensitivity,
        )

        summary = report.sensitivity

        self.assertIsNotNone(summary)

        self.assertEqual(
            summary.robust_recommendation_id,
            BASELINE_ID,
        )

        self.assertNotEqual(
            summary.reference_recommendation_id,
            summary.robust_recommendation_id,
        )

        self.assertEqual(
            summary.sensitivity_fingerprint,
            sensitivity.fingerprint(),
        )

        self.assertEqual(
            summary.scenarios[1].changes[0].parameter,
            "event_configuration.rain_end_probability",
        )

        self.assertEqual(
            summary.scenarios[1].changes[0].case,
            1.0,
        )

        self.assertEqual(
            summary.policies[0].changes[0].case,
            100.0,
        )

        self.assertIn(
            "Robust choice: **baseline**",
            report.markdown(),
        )

        self.assertIn(
            "not forecast probabilities",
            report.markdown(),
        )

        verify_strategy_report(
            self.view,
            self.decision,
            self.runner,
            report,
            sensitivity=sensitivity,
        )

        with self.assertRaises(RaceSimulationError):
            verify_strategy_report(
                self.view,
                self.decision,
                self.runner,
                report,
            )

    def test_tampered_explanation_and_expected_digest_rejected(self):
        forged = self.explanation.model_copy(
            update={
                "assumption_source": "forged",
            }
        )

        with self.assertRaises(RaceSimulationError):
            build_strategy_report(
                self.view,
                self.decision,
                self.runner,
                forged,
            )

        with self.assertRaises(RaceSimulationError):
            verify_strategy_report(
                self.view,
                self.decision,
                self.runner,
                self.report,
                expected_fingerprint="0" * 64,
            )

    def test_markdown_escapes_untrusted_text(self):
        result = _safe("<script>\n# Heading | [link]")

        self.assertIn(
            "&lt;script&gt;",
            result,
        )

        self.assertNotIn(
            "\n",
            result,
        )

        self.assertIn(
            chr(92) + "#",
            result,
        )

        self.assertIn(
            chr(92) + "|",
            result,
        )

        self.assertIn(
            chr(92) + "[",
            result,
        )

    def test_history_append_idempotence_and_immutability(self):
        original = self.history()
        first = self.append(original)

        self.assertEqual(
            original.records,
            (),
        )

        self.assertEqual(
            len(first.records),
            1,
        )

        self.assertIsNone(first.records[0].previous_record_fingerprint)

        self.assertIs(
            self.append(first),
            first,
        )

        view, decision, report = self.later_decision()

        second = first.append_verified(
            view,
            decision,
            self.runner,
            report,
        )

        self.assertEqual(
            len(first.records),
            1,
        )

        self.assertEqual(
            second.records[1].sequence,
            2,
        )

        self.assertEqual(
            second.records[1].previous_record_fingerprint,
            first.head_fingerprint,
        )

        second.verify_against_view(
            view,
            expected_fingerprint=second.fingerprint(),
        )

        with self.assertRaises(RaceSimulationError):
            second.verify_against_view(self.view)

    def test_rewritten_prefix_is_rejected(self):
        first = self.append(self.history())

        view, decision, report = self.later_decision(backdated=True)

        with self.assertRaisesRegex(
            RaceSimulationError,
            "prefix changed",
        ):
            first.append_verified(
                view,
                decision,
                self.runner,
                report,
            )

    def test_conflicting_same_cutoff_is_rejected(self):
        first = self.append(self.history())

        sensitivity = self.sensitivity()

        report = build_strategy_report(
            self.view,
            self.decision,
            self.runner,
            self.explanation,
            sensitivity=sensitivity,
        )

        with self.assertRaisesRegex(
            RaceSimulationError,
            "Conflicting decision",
        ):
            first.append_verified(
                self.view,
                self.decision,
                self.runner,
                report,
                sensitivity=sensitivity,
            )

    def test_history_encoding_and_integrity(self):
        first = self.append(self.history())

        encoded = encode_strategy_history(first)

        self.assertEqual(
            sha256(encoded).hexdigest(),
            first.fingerprint(),
        )

        self.assertEqual(
            decode_strategy_history(
                encoded,
                expected_fingerprint=first.fingerprint(),
            ),
            first,
        )

        with self.assertRaises(RaceSimulationError):
            decode_strategy_history(
                encoded,
                expected_fingerprint="0" * 64,
            )

        with self.assertRaises(RaceSimulationError):
            decode_strategy_history(encoded + b" ")

        with self.assertRaises(RaceSimulationError):
            decode_strategy_history(b'{"records":[],"records":[]}')

        with self.assertRaises(ValidationError):
            StrategyHistoryRecord.model_validate(
                first.records[0].model_copy(
                    update={
                        "markdown_sha256": "0" * 64,
                    }
                )
            )

        with self.assertRaises(ValidationError):
            StrategyDecisionHistory.model_validate(
                first.model_copy(
                    update={
                        "records": (
                            first.records[0],
                            first.records[0],
                        ),
                    }
                )
            )

    def test_history_record_budget(self):
        first = self.append(self.history(maximum_records=1))

        view, decision, report = self.later_decision()

        with self.assertRaises(ValidationError):
            first.append_verified(
                view,
                decision,
                self.runner,
                report,
            )

    def test_history_scope_mismatch(self):
        history = StrategyDecisionHistory(
            session=self.view.session,
            circuit_id=live.CIRCUIT,
            driver_id="D00",
        )

        with self.assertRaisesRegex(
            RaceSimulationError,
            "scope mismatch",
        ):
            self.append(history)
