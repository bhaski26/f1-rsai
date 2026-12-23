"""Canonical historical replay and durable telemetry archive regressions."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from pydantic import ValidationError

from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalRaceControlEvent,
    CanonicalRaceLap,
    CanonicalRaceResult,
    CanonicalSessionMetadata,
    CanonicalWeatherObservation,
    RaceControlCategory,
    RaceIdentity,
    RaceSourceProvenance,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import CanonicalRaceDataset
from f1_rsai.data.telemetry_contract import (
    TelemetryRaceControl,
    TelemetrySourceMode,
    TelemetryTiming,
    TelemetryTrackCondition,
    TelemetryTyreObservation,
    TelemetryWeather,
)
from f1_rsai.data.telemetry_replay import (
    HistoricalReplayPolicy,
    HistoricalTelemetryReplay,
    TelemetryReplayError,
    build_canonical_replay,
    verify_canonical_replay,
)
from f1_rsai.data.telemetry_store import (
    TelemetryArchive,
    TelemetryArchiveNotFound,
    TelemetryArchiveStore,
    TelemetryHeadConflict,
    TelemetryStoreError,
    decode_archive,
    encode_archive,
)
from f1_rsai.data.telemetry_stream import TelemetryJournal

ORIGIN = datetime(
    2024,
    3,
    2,
    15,
    tzinfo=UTC,
)


def dataset():
    session = SessionIdentity(
        race=RaceIdentity(
            season=2024,
            round_number=1,
        )
    )

    def provenance(record_id):
        return RaceSourceProvenance(
            source="fixture",
            source_record_id=record_id,
            retrieved_at=ORIGIN + timedelta(days=1),
            provider_version="fixture-1",
            snapshot_manifest_sha256="a" * 64,
        )

    def control(record_id, **fields):
        return CanonicalRaceControlEvent(
            session=session,
            provenance=provenance(record_id),
            event_id=record_id,
            category=RaceControlCategory.FLAG,
            message="Flag observation",
            **fields,
        )

    return CanonicalRaceDataset(
        metadata=CanonicalSessionMetadata(
            session=session,
            provenance=provenance("metadata"),
            event_name="Replay fixture",
            session_name="Race",
            scheduled_at=ORIGIN - timedelta(minutes=10),
        ),
        drivers=(
            CanonicalDriverEntry(
                session=session,
                provenance=provenance("driver"),
                driver_id="D00",
                driver_number=1,
            ),
        ),
        laps=(
            CanonicalRaceLap(
                session=session,
                provenance=provenance("lap1"),
                driver_id="D00",
                lap_number=1,
                lap_end_seconds=90.0001,
                lap_time_seconds=90.0,
                compound=TyreCompound.MEDIUM,
                tyre_age_laps=1,
                position=1,
            ),
            CanonicalRaceLap(
                session=session,
                provenance=provenance("lap2"),
                driver_id="D00",
                lap_number=2,
                lap_end_seconds=180.0,
                compound=TyreCompound.HARD,
                tyre_age_laps=1,
            ),
            CanonicalRaceLap(
                session=session,
                provenance=provenance("lap3"),
                driver_id="D00",
                lap_number=3,
                lap_time_seconds=90.0,
            ),
        ),
        weather=(
            CanonicalWeatherObservation(
                session=session,
                provenance=provenance("weather"),
                observation_seconds=30.0,
                rainfall=True,
                humidity_percent=50.0,
            ),
            CanonicalWeatherObservation(
                session=session,
                provenance=provenance("empty_weather"),
                observation_seconds=31.0,
                wind_direction_degrees=90.0,
            ),
        ),
        race_control_events=(
            control(
                "green",
                event_seconds=10.0,
                scope="Track",
                flag="GREEN",
            ),
            control(
                "sector",
                event_at=ORIGIN + timedelta(seconds=20),
                scope="Sector",
                sector=2,
                flag="YELLOW",
            ),
            control(
                "unknown_scope",
                event_seconds=40.0,
                flag="RED",
            ),
            control(
                "driver",
                event_seconds=50.0,
                scope="Driver",
                driver_number=1,
            ),
            control(
                "conflict",
                event_seconds=60.0,
                event_at=ORIGIN + timedelta(seconds=65),
                scope="Track",
                flag="RED",
            ),
        ),
        results=(
            CanonicalRaceResult(
                session=session,
                provenance=provenance("result"),
                driver_id="D00",
                finishing_position=1,
                completed_laps=2,
                status="Finished",
            ),
        ),
    )


def policy(**changes):
    return HistoricalReplayPolicy(
        lap_delay_ms=1000,
        tyre_delay_ms=2000,
        weather_delay_ms=500,
        control_delay_ms=250,
        **changes,
    )


def replay():
    return build_canonical_replay(
        dataset(),
        policy(session_origin_utc=ORIGIN),
    )


class CanonicalReplayTests(TestCase):
    def test_explicit_availability_and_rounding(self):
        result = replay()

        journal = result.journal

        self.assertIsNone(journal.as_of(91000).latest(("timing", "D00")))

        timing = journal.as_of(91001).latest(("timing", "D00"))

        self.assertEqual(
            timing.event_time_ms,
            90001,
        )

        self.assertIsInstance(
            timing.observation,
            TelemetryTiming,
        )

        self.assertEqual(
            timing.observation.completed_laps,
            1,
        )

        self.assertIsNone(journal.as_of(92000).latest(("tyre", "D00")))

        tyre = journal.as_of(92001).latest(("tyre", "D00"))

        self.assertIsInstance(
            tyre.observation,
            TelemetryTyreObservation,
        )

        self.assertIsNone(tyre.observation.tyre_set_id)

        self.assertIsNone(timing.observation.retired)

    def test_weather_does_not_infer_surface(self):
        result = replay()

        self.assertIsNone(result.journal.as_of(30499).latest(("weather", "session")))

        record = result.journal.as_of(30500).latest(("weather", "session"))

        self.assertIsInstance(
            record.observation,
            TelemetryWeather,
        )

        self.assertTrue(record.observation.rainfall)

        self.assertIsNone(record.observation.surface)

    def test_explicit_absolute_clock_and_control_scope(self):
        result = replay()

        view = result.journal.as_of(20250)

        green = view.latest(("race_control", "session"))

        yellow = view.latest(("race_control", "sector:2"))

        self.assertIsInstance(
            green.observation,
            TelemetryRaceControl,
        )

        self.assertEqual(
            green.observation.condition,
            TelemetryTrackCondition.GREEN,
        )

        self.assertEqual(
            yellow.event_time_ms,
            20000,
        )

        self.assertEqual(
            yellow.observation.condition,
            TelemetryTrackCondition.YELLOW,
        )

        self.assertIsNone(green.observation.pit_lane_closed)

    def test_omissions_and_no_future_results(self):
        result = replay()

        reasons = {item.reason for item in result.metadata.omissions}

        self.assertEqual(
            reasons,
            {
                "missing_lap_end",
                "no_supported_measurements",
                "unresolved_control_scope",
                "conflicting_control_clocks",
            },
        )

        self.assertFalse(any("result" in record.record_id for record in result.journal.records))

        self.assertFalse(result.metadata.historical_availability_measured)

    def test_missing_clock_origin_never_uses_scheduled_start(self):
        result = build_canonical_replay(
            dataset(),
            policy(),
        )

        self.assertIn(
            "missing_control_clock_origin",
            {item.reason for item in result.metadata.omissions},
        )

        self.assertIsNone(result.journal.as_of(100000).latest(("race_control", "sector:2")))

        # Relative event time remains usable independently
        # of a missing UTC origin.

        self.assertIsNotNone(result.journal.as_of(10250).latest(("race_control", "session")))

    def test_provenance_and_deterministic_verification(self):
        first = replay()

        second = replay()

        self.assertEqual(
            first.fingerprint(),
            second.fingerprint(),
        )

        self.assertTrue(
            all(
                record.source_mode == TelemetrySourceMode.HISTORICAL_REPLAY
                for record in first.journal.records
            )
        )

        self.assertTrue(
            all(record.source_artifact_sha256 == "a" * 64 for record in first.journal.records)
        )

        verify_canonical_replay(
            dataset(),
            first,
        )

        altered = dataset().model_copy(update={"results": ()})

        with self.assertRaises(TelemetryReplayError):
            verify_canonical_replay(
                altered,
                first,
            )

    def test_policy_mismatch_and_budget(self):
        result = replay()

        altered = result.metadata.model_copy(
            update={"policy": policy().model_copy(update={"lap_delay_ms": 0})}
        )

        with self.assertRaises(ValidationError):
            HistoricalTelemetryReplay(
                journal=result.journal,
                metadata=altered,
            )

        with self.assertRaises(TelemetryReplayError):
            build_canonical_replay(
                dataset(),
                policy(),
                maximum_records=1,
            )

    def test_policy_requires_explicit_delays_and_aware_clock(self):
        with self.assertRaises(ValidationError):
            HistoricalReplayPolicy()

        with self.assertRaises(ValidationError):
            policy(session_origin_utc=ORIGIN.replace(tzinfo=None))


class TelemetryArchiveTests(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()

        self.addCleanup(self.directory.cleanup)

        self.store = TelemetryArchiveStore(self.directory.name)

        self.replay = replay()

        self.archive = TelemetryArchive.from_replay(self.replay)

        self.session = self.archive.journal.session

    def test_archive_roundtrip_and_reopen(self):
        digest = self.store.save(self.archive)

        self.assertEqual(
            digest,
            self.archive.fingerprint(),
        )

        self.assertEqual(
            self.store.save(self.archive),
            digest,
        )

        reopened = TelemetryArchiveStore(self.directory.name)

        self.assertEqual(
            reopened.load(digest),
            self.archive,
        )

        self.assertIsNone(reopened.head(self.session))

        self.assertEqual(
            decode_archive(encode_archive(self.archive)),
            self.archive,
        )

    def test_publish_and_reopen_head(self):
        digest = self.store.publish(
            self.archive,
            expected_head=None,
        )

        reopened = TelemetryArchiveStore(self.directory.name)

        self.assertEqual(
            reopened.head(self.session),
            self.archive,
        )

        self.assertEqual(
            reopened.load(digest),
            self.archive,
        )

    def test_compare_and_swap_append_and_prior_snapshot(self):
        empty = TelemetryArchive(journal=TelemetryJournal(session=self.session))

        old = self.store.publish(
            empty,
            expected_head=None,
        )

        new = self.store.publish(
            self.archive,
            expected_head=old,
        )

        self.assertNotEqual(old, new)

        self.assertEqual(
            self.store.load(old),
            empty,
        )

        self.assertEqual(
            self.store.head(self.session),
            self.archive,
        )

        with self.assertRaises(TelemetryHeadConflict):
            self.store.publish(
                self.archive,
                expected_head=old,
            )

        with self.assertRaises(TelemetryHeadConflict):
            self.store.publish(
                empty,
                expected_head=new,
            )

        self.assertEqual(
            self.store.head(self.session),
            self.archive,
        )

    def test_competing_writers_only_one_advances_head(self):
        empty = TelemetryArchive(journal=TelemetryJournal(session=self.session))

        parent = self.store.publish(
            empty,
            expected_head=None,
        )

        records = self.archive.journal.records

        candidates = tuple(
            TelemetryArchive(
                journal=TelemetryJournal(
                    session=self.session,
                    records=records[:size],
                )
            )
            for size in (1, 2)
        )

        def publish(candidate):
            try:
                return self.store.publish(
                    candidate,
                    expected_head=parent,
                )

            except TelemetryHeadConflict:
                return None

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = tuple(
                executor.map(
                    publish,
                    candidates,
                )
            )

        accepted = tuple(value for value in results if value is not None)

        self.assertEqual(
            len(accepted),
            1,
        )

        self.assertEqual(
            self.store.head(self.session).fingerprint(),
            accepted[0],
        )

        self.assertEqual(
            self.store.load(parent),
            empty,
        )

    def test_failed_head_write_rolls_back_archive_insert(self):
        with (
            closing(sqlite3.connect(self.store.path)) as connection,
            connection,
        ):
            connection.execute(
                "CREATE TRIGGER reject_head BEFORE INSERT ON heads "
                "BEGIN SELECT RAISE(ABORT, 'injected failure'); END"
            )

        with self.assertRaises(TelemetryStoreError):
            self.store.publish(
                self.archive,
                expected_head=None,
            )

        with self.assertRaises(TelemetryArchiveNotFound):
            self.store.load(self.archive.fingerprint())

        self.assertIsNone(self.store.head(self.session))

    def test_history_rewrite_and_provenance_rewrite_rejected(self):
        digest = self.store.publish(
            self.archive,
            expected_head=None,
        )

        records = self.archive.journal.records

        altered = records[0].model_copy(update={"record_id": "changed"})

        journal = TelemetryJournal(
            session=self.session,
            records=(
                altered,
                *records[1:],
            ),
        )

        with self.assertRaises(TelemetryHeadConflict):
            self.store.publish(
                TelemetryArchive(journal=journal),
                expected_head=digest,
            )

        with self.assertRaises(TelemetryHeadConflict):
            self.store.publish(
                TelemetryArchive(journal=self.archive.journal),
                expected_head=digest,
            )

        self.assertEqual(
            self.store.head(self.session),
            self.archive,
        )

    def test_tampered_archive_never_overwritten(self):
        digest = self.store.publish(
            self.archive,
            expected_head=None,
        )

        with (
            closing(sqlite3.connect(self.store.path)) as connection,
            connection,
        ):
            connection.execute(
                "UPDATE archives SET payload = ? " "WHERE fingerprint = ?",
                (
                    b"{}",
                    digest,
                ),
            )

        with self.assertRaises(TelemetryStoreError):
            self.store.load(digest)

        with self.assertRaises(TelemetryStoreError):
            self.store.save(self.archive)

        with self.assertRaises(TelemetryStoreError):
            self.store.head(self.session)

    def test_missing_and_invalid_fingerprints(self):
        with self.assertRaises(TelemetryArchiveNotFound):
            self.store.load("a" * 64)

        with self.assertRaises(TelemetryStoreError):
            self.store.load("../outside")

        with self.assertRaises(TelemetryStoreError):
            self.store.publish(
                self.archive,
                expected_head="bad",
            )

    def test_strict_archive_codec(self):
        encoded = encode_archive(self.archive)

        duplicate = encoded.replace(
            b'"schema_version":1',
            b'"schema_version":1,"schema_version":1',
        )

        self.assertNotEqual(
            encoded,
            duplicate,
        )

        for payload in (
            encoded + b" ",
            duplicate,
            b"{}",
            b"",
        ):
            with (
                self.subTest(payload=payload[:80]),
                self.assertRaises(TelemetryStoreError),
            ):
                decode_archive(payload)

    def test_cross_session_head_mismatch(self):
        digest = self.store.publish(
            self.archive,
            expected_head=None,
        )

        other = SessionIdentity(
            race=RaceIdentity(
                season=2024,
                round_number=2,
            )
        )

        with (
            closing(sqlite3.connect(self.store.path)) as connection,
            connection,
        ):
            connection.execute(
                "INSERT INTO heads(session_key, fingerprint) " "VALUES (?, ?)",
                (
                    other.session_key,
                    digest,
                ),
            )

        with self.assertRaises(TelemetryStoreError):
            self.store.head(other)

    def test_unrelated_database_rejected_without_replacement(self):
        unrelated = Path(self.directory.name) / "unrelated"

        unrelated.mkdir()

        path = unrelated / "telemetry.sqlite3"

        with (
            closing(sqlite3.connect(path)) as connection,
            connection,
        ):
            connection.execute("CREATE TABLE unrelated_data (value TEXT)")

            connection.execute("INSERT INTO unrelated_data VALUES ('preserve')")

        with self.assertRaises(TelemetryStoreError):
            TelemetryArchiveStore(unrelated)

        with (
            closing(sqlite3.connect(path)) as connection,
            connection,
        ):
            self.assertEqual(
                connection.execute("SELECT value FROM unrelated_data").fetchone(),
                ("preserve",),
            )
