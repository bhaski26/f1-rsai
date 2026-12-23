"""Phase 8 cross-layer acceptance: replay, durability, causality and strategy."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import test_race_live_strategy as live

from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalRaceLap,
    CanonicalRaceResult,
    CanonicalSessionMetadata,
    RaceSourceProvenance,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import CanonicalRaceDataset
from f1_rsai.data.telemetry_contract import (
    TelemetrySourceMode,
    TelemetrySurface,
    TelemetryWeather,
)
from f1_rsai.data.telemetry_replay import (
    HistoricalReplayPolicy,
    HistoricalTelemetryReplay,
    build_canonical_replay,
    verify_canonical_replay,
)
from f1_rsai.data.telemetry_state_contract import ObservationStatus
from f1_rsai.data.telemetry_state_reconstruction import (
    TelemetryRaceStateTracker,
    configuration_from_canonical,
    verify_observed_state,
)
from f1_rsai.data.telemetry_store import (
    TelemetryArchive,
    TelemetryArchiveStore,
    TelemetryHeadConflict,
)
from f1_rsai.modeling.race_live_features import (
    build_live_features,
    verify_live_features,
)
from f1_rsai.modeling.race_live_strategy import (
    LiveStrategyPolicy,
    evaluate_live_strategy,
    verify_live_strategy,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_simulation_events import SimulationWeather


def canonical_dataset():
    def provenance(identity):
        return RaceSourceProvenance(
            source="phase8_acceptance",
            source_record_id=identity,
            retrieved_at=datetime(
                2024,
                3,
                3,
                tzinfo=UTC,
            ),
        )

    return CanonicalRaceDataset(
        metadata=CanonicalSessionMetadata(
            session=live.SESSION,
            provenance=provenance("metadata"),
            event_name="Acceptance fixture",
            session_name="Race",
            circuit_id=live.CIRCUIT,
            scheduled_laps=8,
        ),
        drivers=(
            CanonicalDriverEntry(
                session=live.SESSION,
                provenance=provenance("driver"),
                driver_id="D00",
                driver_number=1,
            ),
        ),
        laps=tuple(
            CanonicalRaceLap(
                session=live.SESSION,
                provenance=provenance(f"lap{lap}"),
                driver_id="D00",
                lap_number=lap,
                lap_end_seconds=90.0 * lap,
                lap_time_seconds=90.0,
                compound=TyreCompound.MEDIUM,
                tyre_age_laps=lap,
            )
            for lap in (1, 2)
        ),
        results=(
            CanonicalRaceResult(
                session=live.SESSION,
                provenance=provenance("result"),
                driver_id="D00",
                completed_laps=8,
                finishing_position=1,
                status="Finished",
            ),
        ),
    )


class Phase8HistoricalAcceptanceTests(TestCase):
    def test_durable_replay_prevents_final_result_leakage(self):
        dataset = canonical_dataset()

        configuration = configuration_from_canonical(dataset)

        policy = HistoricalReplayPolicy(
            lap_delay_ms=1000,
            tyre_delay_ms=2000,
            weather_delay_ms=500,
            control_delay_ms=250,
        )

        replay = build_canonical_replay(
            dataset,
            policy,
        )

        without_results = build_canonical_replay(
            dataset.model_copy(update={"results": ()}),
            policy,
        )

        self.assertEqual(
            replay.journal,
            without_results.journal,
        )

        self.assertNotEqual(
            replay.metadata.dataset_fingerprint,
            without_results.metadata.dataset_fingerprint,
        )

        with TemporaryDirectory() as directory:
            store = TelemetryArchiveStore(Path(directory))

            digest = store.publish(
                TelemetryArchive.from_replay(replay),
                expected_head=None,
            )

            restored = TelemetryArchiveStore(directory).load(digest)

            self.assertEqual(
                restored.fingerprint(),
                digest,
            )

            self.assertIsNotNone(restored.replay_metadata)

            verify_canonical_replay(
                dataset,
                HistoricalTelemetryReplay(
                    journal=restored.journal,
                    metadata=restored.replay_metadata,
                ),
            )

        journal = restored.journal

        before = build_live_features(
            journal.as_of(90_999),
            configuration,
            live.CIRCUIT,
        )

        first = build_live_features(
            journal.as_of(91_000),
            configuration,
            live.CIRCUIT,
        )

        later = build_live_features(
            journal.as_of(92_000),
            configuration,
            live.CIRCUIT,
            inference=live.inference(),
        )

        self.assertIsNone(before.observed.observed_leader_completed_laps)

        self.assertEqual(
            first.observed.observed_leader_completed_laps,
            1,
        )

        self.assertEqual(
            first.observed.drivers[0].tyre.status,
            ObservationStatus.MISSING,
        )

        self.assertEqual(
            later.observed.drivers[0].tyre.current_value.age_laps,
            1,
        )

        self.assertIsNone(later.observed.drivers[0].retirement.current_value)

        self.assertEqual(
            later.drivers[0].inference_status,
            "dry_green_not_established",
        )

        self.assertTrue(
            all(
                record.source_mode == TelemetrySourceMode.HISTORICAL_REPLAY
                for record in journal.records
            )
        )

        self.assertFalse(restored.replay_metadata.historical_availability_measured)

    def test_historical_incremental_and_batch_features_agree(self):
        dataset = canonical_dataset()

        config = configuration_from_canonical(dataset)

        replay = build_canonical_replay(
            dataset,
            HistoricalReplayPolicy(
                lap_delay_ms=1000,
                tyre_delay_ms=2000,
                weather_delay_ms=500,
                control_delay_ms=250,
            ),
        )

        tracker = TelemetryRaceStateTracker.start(config)

        cutoffs = sorted({record.available_time_ms for record in replay.journal.records})

        for cutoff in cutoffs:
            batch = tuple(
                record for record in replay.journal.records if record.available_time_ms == cutoff
            )

            tracker = tracker.advance(
                batch,
                cutoff,
            )

            view = replay.journal.as_of(cutoff)

            verify_observed_state(
                view,
                tracker.state,
            )

            snapshot = build_live_features(
                view,
                config,
                live.CIRCUIT,
            )

            self.assertEqual(
                snapshot.observed,
                tracker.state,
            )

            verify_live_features(
                view,
                snapshot,
            )


class Phase8StrategyAcceptanceTests(TestCase):
    def test_persisted_wet_decision_survives_new_receipts(self):
        model = live.engine()

        view, _, context = live.live_inputs(
            model,
            weather=SimulationWeather.WET,
        )

        runner = live.simulator(model)

        tracker = TelemetryRaceStateTracker.start(live.CONFIG).advance(
            view.records,
            view.cutoff_ms,
        )

        policy = LiveStrategyPolicy(lookahead_laps=1)

        with TemporaryDirectory() as directory:
            store = TelemetryArchiveStore(directory)

            digest = store.publish(
                TelemetryArchive(journal=tracker.journal),
                expected_head=None,
            )

            original = store.load(digest)

            restored = TelemetryRaceStateTracker.resume(
                original.journal,
                live.CONFIG,
                view.cutoff_ms,
            )

            self.assertEqual(
                restored,
                tracker,
            )

            original_view = original.journal.as_of(view.cutoff_ms)

            features = build_live_features(
                original_view,
                live.CONFIG,
                live.CIRCUIT,
                inference=live.inference(),
            )

            decision = evaluate_live_strategy(
                original_view,
                features,
                context,
                runner,
                "D01",
                policy=policy,
                inference=live.inference(),
            )

            self.assertTrue(decision.recommended_alternative_id.endswith("_WET"))

            self.assertGreater(
                decision.ranking[0].expected_position_gain,
                0.0,
            )

            self.assertFalse(decision.deployment_authorized)

            later_cutoff = view.cutoff_ms + 500

            new_record = live.envelope(
                "late_surface",
                later_cutoff,
                TelemetryWeather(surface=TelemetrySurface.DRY),
            )

            advanced = restored.advance(
                (new_record,),
                later_cutoff,
            )

            next_archive = TelemetryArchive(journal=advanced.journal)

            next_digest = store.publish(
                next_archive,
                expected_head=digest,
            )

            self.assertNotEqual(
                digest,
                next_digest,
            )

            self.assertEqual(
                store.head(live.SESSION),
                next_archive,
            )

            self.assertEqual(
                store.load(digest),
                original,
            )

            with self.assertRaises(TelemetryHeadConflict):
                store.publish(
                    original,
                    expected_head=digest,
                )

            old_cutoff_view = store.load(next_digest).journal.as_of(view.cutoff_ms)

            self.assertEqual(
                original_view,
                old_cutoff_view,
            )

            verify_live_strategy(
                old_cutoff_view,
                decision,
                runner,
                inference=live.inference(),
                expected_fingerprint=decision.fingerprint(),
            )

            repeated = evaluate_live_strategy(
                old_cutoff_view,
                features,
                context,
                runner,
                "D01",
                policy=policy,
                inference=live.inference(),
            )

            self.assertEqual(
                repeated.fingerprint(),
                decision.fingerprint(),
            )

            new_view = advanced.journal.as_of(later_cutoff)

            new_features = build_live_features(
                new_view,
                live.CONFIG,
                live.CIRCUIT,
                inference=live.inference(),
            )

            self.assertEqual(
                new_features.observed.weather.surface.current_value,
                TelemetrySurface.DRY,
            )

            with self.assertRaises(RaceSimulationError):
                evaluate_live_strategy(
                    new_view,
                    new_features,
                    context,
                    runner,
                    "D01",
                    policy=policy,
                    inference=live.inference(),
                )

    def test_supplied_checkpoint_and_ranking_provenance_bound(self):
        model = live.engine()

        view, features, context = live.live_inputs(model)

        runner = live.simulator(model)

        policy = LiveStrategyPolicy(lookahead_laps=1)

        decision = evaluate_live_strategy(
            view,
            features,
            context,
            runner,
            "D00",
            policy=policy,
        )

        original = decision.fingerprint()

        changed = replace(
            decision,
            context=replace(
                context,
                assumption_source="different_source",
            ),
        )

        self.assertNotEqual(
            changed.fingerprint(),
            original,
        )

        with self.assertRaises(RaceSimulationError):
            verify_live_strategy(
                view,
                changed,
                runner,
                expected_fingerprint=original,
            )

        changed_score = replace(
            decision.ranking[0],
            expected_position=(decision.ranking[0].expected_position + 1.0),
        )

        forged = replace(
            decision,
            ranking=(
                changed_score,
                *decision.ranking[1:],
            ),
        )

        with self.assertRaises(RaceSimulationError):
            verify_live_strategy(
                view,
                forged,
                runner,
            )

    def test_repeated_decision_does_not_mutate_physical_state(self):
        model = live.engine()

        view, features, context = live.live_inputs(
            model,
            with_stop=True,
        )

        runner = live.simulator(model)

        before = context.checkpoint.fingerprint()

        policy = LiveStrategyPolicy(
            lookahead_laps=2,
            maximum_alternatives=4,
        )

        decision = evaluate_live_strategy(
            view,
            features,
            context,
            runner,
            "D00",
            policy=policy,
        )

        self.assertEqual(
            context.checkpoint.fingerprint(),
            before,
        )

        for alternative in decision.candidates.alternatives:
            initial = alternative.apply(context.checkpoint.state)

            self.assertEqual(
                initial.pending,
                context.checkpoint.state.pending,
            )

            for entry in initial.vehicle.entries:
                original = context.checkpoint.state.vehicle.entry_for(entry.vehicle.driver_id)

                self.assertEqual(
                    entry.vehicle,
                    original.vehicle,
                )

                self.assertEqual(
                    entry.inventory,
                    original.inventory,
                )

                self.assertEqual(
                    entry.executed_stops,
                    original.executed_stops,
                )

        verify_live_strategy(
            view,
            decision,
            runner,
        )
