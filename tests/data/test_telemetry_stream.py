"""Phase 8.1 telemetry contract, chronology and replay verification."""

from unittest import TestCase

from pydantic import ValidationError

from f1_rsai.data.canonical_race import (
    RaceDataQuality,
    RaceIdentity,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.telemetry_contract import (
    TelemetryCarSample,
    TelemetryControlScope,
    TelemetryEnvelope,
    TelemetryRaceControl,
    TelemetrySourceMode,
    TelemetryTiming,
    TelemetryTrackCondition,
    TelemetryTyreObservation,
    TelemetryWeather,
)
from f1_rsai.data.telemetry_stream import (
    TelemetryJournal,
    TelemetryStreamError,
    TelemetryView,
    encode_telemetry_lines,
    replay_telemetry_lines,
)


def session(round_number=1):
    return SessionIdentity(
        race=RaceIdentity(
            season=2024,
            round_number=round_number,
        )
    )


def observation(
    record_id="a",
    event_time=100,
    available_time=150,
    *,
    payload=None,
    source="fixture",
    sequence=None,
    race_session=None,
    quality=RaceDataQuality.VALID,
):
    return TelemetryEnvelope(
        session=race_session or session(),
        source=source,
        record_id=record_id,
        source_sequence=sequence,
        source_mode=TelemetrySourceMode.SYNTHETIC,
        event_time_ms=event_time,
        available_time_ms=available_time,
        observation=payload
        or TelemetryCarSample(
            driver_id="D00",
            speed_kph=250.0,
        ),
        quality_flag=quality,
    )


class TelemetryContractTests(TestCase):
    def test_payload_types_and_stream_keys(self):
        cases = (
            (
                TelemetryTiming(
                    driver_id="D00",
                    completed_laps=1,
                ),
                ("timing", "D00"),
            ),
            (
                TelemetryCarSample(
                    driver_id="D01",
                    brake=False,
                ),
                ("car", "D01"),
            ),
            (
                TelemetryTyreObservation(driver_id="D00"),
                ("tyre", "D00"),
            ),
            (
                TelemetryWeather(rainfall=False),
                ("weather", "session"),
            ),
            (
                TelemetryRaceControl(condition=TelemetryTrackCondition.GREEN),
                ("race_control", "session"),
            ),
            (
                TelemetryRaceControl(
                    scope=TelemetryControlScope.SECTOR,
                    sector=2,
                    message="Yellow",
                ),
                ("race_control", "sector:2"),
            ),
            (
                TelemetryRaceControl(
                    scope=TelemetryControlScope.DRIVER,
                    driver_id="D00",
                    message="Note",
                ),
                ("race_control", "driver:D00"),
            ),
        )

        for payload, key in cases:
            with self.subTest(key=key):
                record = observation(payload=payload)

                self.assertEqual(
                    record.stream_key,
                    key,
                )

                self.assertEqual(
                    TelemetryEnvelope.model_validate_json(record.model_dump_json()),
                    record,
                )

    def test_availability_before_event_rejected(self):
        with self.assertRaises(ValidationError):
            observation(
                event_time=100,
                available_time=99,
            )

    def test_strict_numeric_validation(self):
        for value in (
            True,
            "100",
            -1,
            float("nan"),
            float("inf"),
        ):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                TelemetryCarSample(
                    driver_id="D00",
                    speed_kph=value,
                )

        with self.assertRaises(ValidationError):
            TelemetryCarSample(
                driver_id="D00",
                throttle_percent=101.0,
            )

        with self.assertRaises(ValidationError):
            TelemetryCarSample(
                driver_id="D00",
                brake=1,
            )

        with self.assertRaises(ValidationError):
            observation(event_time=True)

    def test_empty_measurements_rejected(self):
        with self.assertRaises(ValidationError):
            TelemetryCarSample(driver_id="D00")

        with self.assertRaises(ValidationError):
            TelemetryWeather()

    def test_unknown_tyre_and_rainfall_preserved(self):
        tyre = TelemetryTyreObservation(driver_id="D00")

        weather = TelemetryWeather(rainfall=True)

        self.assertEqual(
            tyre.compound,
            TyreCompound.UNKNOWN,
        )

        self.assertIsNone(tyre.age_laps)

        self.assertIsNone(tyre.tyre_set_id)

        self.assertIsNone(weather.surface)

    def test_timing_consistency(self):
        with self.assertRaises(ValidationError):
            TelemetryTiming(
                driver_id="D00",
                completed_laps=0,
                last_lap_time_seconds=90.0,
            )

        with self.assertRaises(ValidationError):
            TelemetryTiming(
                driver_id="D00",
                completed_laps=5,
                laps_down=1,
                gap_to_leader_seconds=20.0,
            )

    def test_control_scope_validation(self):
        with self.assertRaises(ValidationError):
            TelemetryRaceControl(
                scope=TelemetryControlScope.SECTOR,
                message="Yellow",
            )

        with self.assertRaises(ValidationError):
            TelemetryRaceControl(
                scope=TelemetryControlScope.SECTOR,
                sector=1,
                pit_lane_closed=True,
            )

        with self.assertRaises(ValidationError):
            TelemetryRaceControl(
                driver_id="D00",
                message="Note",
            )

        with self.assertRaises(ValidationError):
            TelemetryRaceControl()

    def test_fingerprints_bind_availability_and_source(self):
        first = observation()

        retransmission = observation(available_time=200)

        self.assertEqual(
            first.content_fingerprint(),
            retransmission.content_fingerprint(),
        )

        self.assertNotEqual(
            first.fingerprint(),
            retransmission.fingerprint(),
        )

        self.assertNotEqual(
            first.content_fingerprint(),
            observation(source="other").content_fingerprint(),
        )

        with self.assertRaises(ValidationError):
            TelemetryEnvelope.model_validate(
                {
                    **first.model_dump(),
                    "source_artifact_sha256": "invalid",
                }
            )

        bound = TelemetryEnvelope.model_validate(
            {
                **first.model_dump(),
                "source_artifact_sha256": "a" * 64,
            }
        )

        self.assertNotEqual(
            first.content_fingerprint(),
            bound.content_fingerprint(),
        )


class TelemetryJournalTests(TestCase):
    def test_no_future_information(self):
        first = observation()

        second = observation(
            "b",
            120,
            300,
        )

        journal = TelemetryJournal(session=session()).ingest((first, second))

        self.assertEqual(
            journal.as_of(149).records,
            (),
        )

        self.assertEqual(
            journal.as_of(150).records,
            (first,),
        )

        self.assertEqual(
            journal.as_of(299).latest(("car", "D00")),
            first,
        )

        self.assertEqual(
            journal.as_of(300).latest(("car", "D00")),
            second,
        )

    def test_out_of_order_event_time(self):
        newer = observation(
            "new",
            200,
            230,
            sequence=2,
        )

        delayed = observation(
            "old",
            100,
            250,
            sequence=1,
        )

        journal = TelemetryJournal(session=session()).ingest((newer, delayed))

        view = journal.as_of(300)

        self.assertEqual(
            view.history_for(("car", "D00")),
            (newer, delayed),
        )

        self.assertEqual(
            view.latest(("car", "D00")),
            newer,
        )

    def test_duplicate_retransmission_is_idempotent(self):
        first = observation(sequence=1)

        later = observation(
            available_time=300,
            sequence=1,
        )

        journal = TelemetryJournal(session=session()).ingest((first,))

        self.assertIs(
            journal.ingest((first, later)),
            journal,
        )

        self.assertEqual(
            journal.last_available_time_ms,
            150,
        )

    def test_conflicting_identity_and_backdated_retransmission(self):
        journal = TelemetryJournal(session=session()).ingest((observation(),))

        altered = observation(
            payload=TelemetryCarSample(
                driver_id="D00",
                speed_kph=240.0,
            )
        )

        with self.assertRaises(TelemetryStreamError):
            journal.ingest((altered,))

        with self.assertRaises(TelemetryStreamError):
            journal.ingest((observation(available_time=120),))

    def test_source_sequence_conflict_and_source_isolation(self):
        first = observation(sequence=1)

        journal = TelemetryJournal(session=session()).ingest((first,))

        with self.assertRaises(TelemetryStreamError):
            journal.ingest(
                (
                    observation(
                        "b",
                        sequence=1,
                    ),
                )
            )

        another = observation(
            source="other",
            sequence=1,
        )

        self.assertEqual(
            len(journal.ingest((another,)).records),
            2,
        )

    def test_new_receipt_cannot_be_backdated(self):
        first = observation(available_time=200)

        journal = TelemetryJournal(session=session()).ingest((first,))

        with self.assertRaises(TelemetryStreamError):
            journal.ingest(
                (
                    observation(
                        "b",
                        available_time=199,
                    ),
                )
            )

    def test_batch_failure_is_atomic(self):
        first = observation()

        journal = TelemetryJournal(session=session()).ingest((first,))

        digest = journal.fingerprint()

        valid = observation(
            "b",
            200,
            300,
        )

        invalid = observation(
            "c",
            100,
            400,
            race_session=session(2),
        )

        with self.assertRaises(TelemetryStreamError):
            journal.ingest((valid, invalid))

        self.assertEqual(
            journal.records,
            (first,),
        )

        self.assertEqual(
            journal.fingerprint(),
            digest,
        )

    def test_record_budget(self):
        journal = TelemetryJournal(
            session=session(),
            maximum_records=1,
        )

        journal = journal.ingest((observation(),))

        with self.assertRaises(TelemetryStreamError):
            journal.ingest(
                (
                    observation(
                        "b",
                        available_time=200,
                    ),
                )
            )

        self.assertEqual(
            len(journal.records),
            1,
        )

    def test_latest_conflict_not_silently_resolved(self):
        first = observation()

        second = observation(
            "b",
            available_time=200,
            source="other",
            payload=TelemetryCarSample(
                driver_id="D00",
                speed_kph=251.0,
            ),
        )

        journal = TelemetryJournal(session=session()).ingest((first, second))

        self.assertEqual(
            journal.as_of(150).latest(("car", "D00")),
            first,
        )

        self.assertEqual(
            journal.as_of(200).latest_candidates(("car", "D00")),
            (first, second),
        )

        with self.assertRaises(TelemetryStreamError):
            journal.as_of(200).latest(("car", "D00"))

    def test_identical_sources_and_quality_conflict(self):
        first = observation()

        second = observation(source="second")

        third = observation(
            source="third",
            quality=RaceDataQuality.SUSPECT,
        )

        journal = TelemetryJournal(session=session()).ingest((first, second))

        self.assertEqual(
            journal.as_of(150).latest(("car", "D00")),
            first,
        )

        with self.assertRaises(TelemetryStreamError):
            journal.ingest((third,)).as_of(150).latest(("car", "D00"))

    def test_sector_control_is_not_global_control(self):
        green = observation(payload=TelemetryRaceControl(condition=TelemetryTrackCondition.GREEN))

        yellow = observation(
            "b",
            available_time=200,
            payload=TelemetryRaceControl(
                scope=TelemetryControlScope.SECTOR,
                sector=2,
                condition=TelemetryTrackCondition.YELLOW,
            ),
        )

        view = TelemetryJournal(session=session()).ingest((green, yellow)).as_of(200)

        self.assertEqual(
            view.latest(("race_control", "session")),
            green,
        )

        self.assertEqual(
            view.latest(("race_control", "sector:2")),
            yellow,
        )

    def test_forged_view_and_invalid_envelope_rejected(self):
        record = observation()

        with self.assertRaises(ValidationError):
            TelemetryView(
                session=session(),
                cutoff_ms=149,
                records=(record,),
            )

        with self.assertRaises(TelemetryStreamError):
            TelemetryJournal(session=session()).ingest(
                (record.model_copy(update={"available_time_ms": 99}),)
            )

        with self.assertRaises(TelemetryStreamError):
            TelemetryJournal(session=session()).as_of(True)

    def test_invalid_direct_history_rejected(self):
        record = observation()

        with self.assertRaises(ValidationError):
            TelemetryJournal(
                session=session(),
                records=(
                    record,
                    record,
                ),
            )

        with self.assertRaises(ValidationError):
            TelemetryJournal(
                session=session(),
                records=(
                    observation(
                        "b",
                        available_time=200,
                    ),
                    record,
                ),
            )


class TelemetryReplayTests(TestCase):
    def test_round_trip_and_view_fingerprint(self):
        journal = TelemetryJournal(session=session()).ingest(
            (
                observation(
                    "a",
                    100,
                    150,
                ),
                observation(
                    "b",
                    90,
                    200,
                ),
                observation(
                    "c",
                    210,
                    250,
                    payload=TelemetryWeather(rainfall=False),
                ),
            )
        )

        lines = tuple(encode_telemetry_lines(journal))

        replayed = replay_telemetry_lines(
            session(),
            lines,
        )

        self.assertEqual(
            replayed,
            journal,
        )

        self.assertEqual(
            replayed.fingerprint(),
            journal.fingerprint(),
        )

        self.assertEqual(
            replayed.as_of(200).fingerprint(),
            journal.as_of(200).fingerprint(),
        )

    def test_json_rejects_duplicate_keys_and_nonfinite_constants(self):
        line = observation().model_dump_json()

        duplicate = line.replace(
            '"event_time_ms":100',
            '"event_time_ms":0,"event_time_ms":100',
        )

        self.assertNotEqual(
            line,
            duplicate,
        )

        for data in (
            duplicate,
            line.replace(
                '"speed_kph":250.0',
                '"speed_kph":NaN',
            ),
            "{",
            "",
        ):
            with self.subTest(data=data), self.assertRaises(TelemetryStreamError):
                replay_telemetry_lines(
                    session(),
                    (data,),
                )

    def test_replay_budgets(self):
        line = observation().model_dump_json()

        for limits in (
            {"maximum_line_bytes": 1},
            {"maximum_input_bytes": 1},
            {"maximum_input_lines": 1},
        ):
            with self.subTest(limits=limits), self.assertRaises(TelemetryStreamError):
                replay_telemetry_lines(
                    session(),
                    (line, line),
                    **limits,
                )

        with self.assertRaises(TelemetryStreamError):
            replay_telemetry_lines(
                session(),
                (
                    line,
                    observation("b").model_dump_json(),
                ),
                maximum_records=1,
            )

    def test_replay_does_not_sort_backdated_receipts(self):
        first = observation(
            "a",
            available_time=200,
        )

        second = observation(
            "b",
            available_time=150,
        )

        with self.assertRaises(TelemetryStreamError):
            replay_telemetry_lines(
                session(),
                (
                    first.model_dump_json(),
                    second.model_dump_json(),
                ),
            )
