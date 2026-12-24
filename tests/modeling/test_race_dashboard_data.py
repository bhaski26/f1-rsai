"""Phase 10.1/10.2 anchored dashboard data and causal frame selection."""

from hashlib import sha256
from unittest import TestCase

import test_race_live_strategy as live
from pydantic import ValidationError
from test_race_strategy_explanation import setup_decision
from test_race_strategy_sensitivity import stress_cases

from f1_rsai.dashboard.dashboard_contract import (
    DashboardError,
    DashboardFrame,
    project_observations,
)
from f1_rsai.dashboard.dashboard_data import (
    build_dashboard_catalog,
    build_dashboard_dataset,
    build_dashboard_frame,
    encode_dashboard_payload,
    verify_dashboard_dataset,
    verify_dashboard_frame,
)
from f1_rsai.data.telemetry_contract import (
    TelemetrySourceMode,
    TelemetrySurface,
    TelemetryWeather,
)
from f1_rsai.data.telemetry_state_contract import (
    ObservationStatus,
    ReconstructionPolicy,
)
from f1_rsai.modeling.race_live_features import (
    build_live_features,
)
from f1_rsai.modeling.race_live_strategy import (
    BASELINE_ID,
    evaluate_live_strategy,
)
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
    evaluate_strategy_sensitivity,
)


class DashboardDataTests(TestCase):
    def setUp(self):
        (
            self.view,
            self.decision,
            self.runner,
        ) = setup_decision()

        explanation = explain_live_strategy(
            self.view,
            self.decision,
            self.runner,
        )

        self.sensitivity = evaluate_strategy_sensitivity(
            self.view,
            self.decision,
            self.runner,
            scenario_cases=stress_cases(self.runner),
        )

        self.report = build_strategy_report(
            self.view,
            self.decision,
            self.runner,
            explanation,
            sensitivity=self.sensitivity,
        )

        self.history = StrategyDecisionHistory(
            session=self.view.session,
            circuit_id=live.CIRCUIT,
            driver_id="D01",
        ).append_verified(
            self.view,
            self.decision,
            self.runner,
            self.report,
            sensitivity=self.sensitivity,
        )

        self.anchors = {
            "D01": self.history.fingerprint(),
        }

        self.dataset = build_dashboard_dataset(
            self.view,
            (self.history,),
            expected_history_fingerprints=self.anchors,
        )

    def test_catalog_and_frame_preserve_observation_and_simulation_boundaries(self):
        catalog = build_dashboard_catalog(self.dataset)

        frame = build_dashboard_frame(
            self.dataset,
            "D01",
        )

        self.assertEqual(
            catalog.drivers[0].driver_id,
            "D01",
        )

        self.assertEqual(
            catalog.drivers[0].decisions[0].cutoff_ms,
            self.view.cutoff_ms,
        )

        self.assertEqual(
            frame.record.report,
            self.report,
        )

        self.assertEqual(
            frame.observations.cutoff_ms,
            frame.decision_cutoff_ms,
        )

        self.assertEqual(
            frame.observations.conditions.surface,
            TelemetrySurface.WET,
        )

        self.assertIsNone(frame.observations.conditions.rainfall)

        self.assertEqual(
            frame.observations.evidence_source_modes,
            (TelemetrySourceMode.SYNTHETIC,),
        )

        self.assertIsNone(frame.observations.drivers[1].position)

        self.assertGreater(
            frame.record.report.explanation.alternatives[0].outcomes.win_probability,
            0,
        )

        self.assertEqual(
            frame.record.report.sensitivity.robust_recommendation_id,
            BASELINE_ID,
        )

        self.assertNotEqual(
            frame.record.report.explanation.recommended_alternative_id,
            BASELINE_ID,
        )

        self.assertFalse(frame.deployment_authorized)

        verify_dashboard_dataset(
            self.view,
            self.dataset,
            expected_history_fingerprints=self.anchors,
            expected_fingerprint=self.dataset.fingerprint(),
        )

        verify_dashboard_frame(
            self.dataset,
            frame,
        )

    def test_canonical_json_and_projection_validation(self):
        catalog = build_dashboard_catalog(self.dataset)

        frame = build_dashboard_frame(
            self.dataset,
            "D01",
        )

        for payload in (
            catalog,
            frame,
        ):
            encoded = encode_dashboard_payload(payload)

            self.assertEqual(
                sha256(encoded).hexdigest(),
                payload.fingerprint(),
            )

            self.assertEqual(
                encoded,
                encode_dashboard_payload(payload),
            )

        restored = DashboardFrame.model_validate_json(encode_dashboard_payload(frame))

        self.assertEqual(
            restored,
            frame,
        )

        forged = frame.model_copy(
            update={
                "decision_age_ms": frame.decision_age_ms + 1,
            }
        )

        with self.assertRaises(ValidationError):
            DashboardFrame.model_validate(forged)

        changed_row = frame.observations.drivers[1].model_copy(
            update={
                "position": 1,
            }
        )

        changed = frame.observations.model_copy(
            update={
                "drivers": (
                    frame.observations.drivers[0],
                    changed_row,
                )
            }
        )

        forged = frame.model_copy(
            update={
                "observations": changed,
            }
        )

        with self.assertRaises(DashboardError):
            verify_dashboard_frame(
                self.dataset,
                forged,
            )

    def test_missing_or_wrong_anchors_are_rejected(self):
        for anchors in (
            {},
            {
                "D01": "0" * 64,
            },
            {
                "D00": self.history.fingerprint(),
            },
        ):
            with (
                self.subTest(anchors=anchors),
                self.assertRaises(DashboardError),
            ):
                build_dashboard_dataset(
                    self.view,
                    (self.history,),
                    expected_history_fingerprints=anchors,
                )

        with self.assertRaises(DashboardError):
            build_dashboard_dataset(
                self.view,
                (
                    self.history,
                    self.history,
                ),
                expected_history_fingerprints=self.anchors,
            )

        with self.assertRaises(DashboardError):
            build_dashboard_dataset(
                self.view,
                (self.history,),
                expected_history_fingerprints=self.anchors,
                expected_view_fingerprint="0" * 64,
            )

    def test_cutoff_validation_and_no_future_decision(self):
        for cutoff in (
            -1,
            self.view.cutoff_ms - 1,
            self.view.cutoff_ms + 1,
            True,
            1.5,
        ):
            with (
                self.subTest(cutoff=cutoff),
                self.assertRaises(DashboardError),
            ):
                build_dashboard_frame(
                    self.dataset,
                    "D01",
                    cutoff_ms=cutoff,
                )

        with self.assertRaises(DashboardError):
            build_dashboard_frame(
                self.dataset,
                "unknown",
            )

    def test_late_receipts_do_not_change_earlier_dashboard_frames(self):
        later_cutoff = self.view.cutoff_ms + 500

        late = live.envelope(
            "dashboard_late_rainfall",
            self.view.cutoff_ms - 1,
            TelemetryWeather(
                surface=TelemetrySurface.WET,
                rainfall=True,
            ),
            available=later_cutoff,
        )

        view = live.view_for(
            (
                *self.view.records,
                late,
            ),
            later_cutoff,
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
            "D01",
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

        history = self.history.append_verified(
            view,
            decision,
            self.runner,
            report,
        )

        dataset = build_dashboard_dataset(
            view,
            (history,),
            expected_history_fingerprints={
                "D01": history.fingerprint(),
            },
        )

        earlier = build_dashboard_frame(
            dataset,
            "D01",
            cutoff_ms=self.view.cutoff_ms,
        )

        between = build_dashboard_frame(
            dataset,
            "D01",
            cutoff_ms=later_cutoff - 1,
        )

        newer = build_dashboard_frame(
            dataset,
            "D01",
        )

        self.assertEqual(
            earlier.record.report,
            self.report,
        )

        self.assertEqual(
            between.record,
            earlier.record,
        )

        self.assertEqual(
            between.decision_age_ms,
            499,
        )

        self.assertIsNone(between.observations.conditions.rainfall)

        self.assertIs(
            newer.observations.conditions.rainfall,
            True,
        )

        self.assertEqual(
            newer.record.sequence,
            2,
        )

        self.assertEqual(
            newer.decision_age_ms,
            0,
        )

        self.assertIsNone(newer.record.report.sensitivity)

        self.assertEqual(
            len(build_dashboard_catalog(dataset).drivers[0].decisions),
            2,
        )

    def test_stale_observations_are_not_promoted_to_current_values(self):
        cutoff = self.view.cutoff_ms + 1

        view = live.view_for(
            self.view.records,
            cutoff,
        )

        features = build_live_features(
            view,
            live.CONFIG,
            live.CIRCUIT,
            policy=ReconstructionPolicy(
                timing_max_age_ms=0,
                tyre_max_age_ms=0,
                weather_max_age_ms=0,
                control_max_age_ms=0,
            ),
        )

        observed = project_observations(features.observed)

        self.assertEqual(
            observed.drivers[1].timing_status,
            ObservationStatus.STALE,
        )

        self.assertEqual(
            observed.drivers[1].tyre_status,
            ObservationStatus.STALE,
        )

        self.assertIsNone(observed.drivers[1].completed_laps)

        self.assertIsNone(observed.drivers[1].compound)

        self.assertIsNone(observed.conditions.surface)

    def test_multiple_driver_histories_have_deterministic_order(self):
        decision = evaluate_live_strategy(
            self.view,
            self.decision.features,
            self.decision.context,
            self.runner,
            "D00",
            policy=self.decision.policy,
        )

        explanation = explain_live_strategy(
            self.view,
            decision,
            self.runner,
        )

        report = build_strategy_report(
            self.view,
            decision,
            self.runner,
            explanation,
        )

        other = StrategyDecisionHistory(
            session=self.view.session,
            circuit_id=live.CIRCUIT,
            driver_id="D00",
        ).append_verified(
            self.view,
            decision,
            self.runner,
            report,
        )

        anchors = {
            **self.anchors,
            "D00": other.fingerprint(),
        }

        first = build_dashboard_dataset(
            self.view,
            (
                self.history,
                other,
            ),
            expected_history_fingerprints=anchors,
        )

        second = build_dashboard_dataset(
            self.view,
            (
                other,
                self.history,
            ),
            expected_history_fingerprints=anchors,
        )

        self.assertEqual(
            first.fingerprint(),
            second.fingerprint(),
        )

        self.assertEqual(
            tuple(item.driver_id for item in build_dashboard_catalog(first).drivers),
            (
                "D00",
                "D01",
            ),
        )

        self.assertEqual(
            build_dashboard_frame(first, "D00").record.report,
            report,
        )

    def test_later_dataset_rejects_rewritten_historical_prefix(self):
        added = live.envelope(
            "dashboard_backdated_rainfall",
            self.view.cutoff_ms,
            TelemetryWeather(
                surface=TelemetrySurface.WET,
                rainfall=True,
            ),
        )

        view = live.view_for(
            (
                *self.view.records,
                added,
            ),
            self.view.cutoff_ms + 1,
        )

        with self.assertRaises(DashboardError):
            build_dashboard_dataset(
                view,
                (self.history,),
                expected_history_fingerprints=self.anchors,
            )
