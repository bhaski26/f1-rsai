"""Phase 8.3 observed-state reconstruction and reconciliation tests."""

from unittest import TestCase

from pydantic import ValidationError
from test_telemetry_replay_store import dataset, replay
from test_telemetry_stream import observation, session

from f1_rsai.data.canonical_race import RaceDataQuality
from f1_rsai.data.telemetry_contract import (
    TelemetryCarSample,
    TelemetryControlScope,
    TelemetryRaceControl,
    TelemetrySurface,
    TelemetryTiming,
    TelemetryTrackCondition,
    TelemetryTyreObservation,
    TelemetryWeather,
)
from f1_rsai.data.telemetry_state_contract import (
    ObservationStatus,
    ObservedRaceConfiguration,
    ObservedRaceState,
    ReconstructionPolicy,
    TelemetryReconstructionError,
)
from f1_rsai.data.telemetry_state_reconstruction import (
    TelemetryRaceStateTracker,
    configuration_from_canonical,
    reconstruct_observed_state,
    verify_observed_state,
)
from f1_rsai.data.telemetry_stream import TelemetryJournal


def configuration():
    return ObservedRaceConfiguration(
        session=session(),
        scheduled_laps=50,
        driver_ids=("D00", "D01"),
    )


def record(
    record_id,
    event,
    available,
    payload,
    **kwargs,
):
    return observation(
        record_id,
        event,
        available,
        payload=payload,
        **kwargs,
    )


def timing(laps, **kwargs):
    return TelemetryTiming(
        driver_id="D00",
        completed_laps=laps,
        **kwargs,
    )


def tyre(age, set_id, stint=1):
    return TelemetryTyreObservation(
        driver_id="D00",
        age_laps=age,
        tyre_set_id=set_id,
        stint_number=stint,
    )


def snapshot(records=(), cutoff=100, policy=None):
    journal = TelemetryJournal(session=session()).ingest(tuple(records))

    return reconstruct_observed_state(
        journal.as_of(cutoff),
        configuration(),
        policy,
    )


class ObservedRaceStateTests(TestCase):
    def test_missing_state_has_no_invented_values(self):
        state = snapshot()

        self.assertEqual(
            tuple(d.driver_id for d in state.drivers),
            ("D00", "D01"),
        )

        self.assertEqual(
            state.driver_for("D00").timing.status,
            ObservationStatus.MISSING,
        )

        self.assertIsNone(state.observed_leader_completed_laps)

        self.assertIsNone(state.control_for("session").condition.current_value)

        self.assertFalse(state.deployment_authorized)

    def test_availability_filters_future_and_late_events(self):
        items = (
            record("a", 10, 20, timing(1)),
            record("b", 5, 30, timing(0)),
            record("c", 40, 50, timing(2)),
        )

        before = snapshot(items, 30)

        self.assertEqual(
            before.driver_for("D00").timing.current_value.completed_laps,
            1,
        )

        self.assertEqual(
            before,
            snapshot(items[:2], 30),
        )

        self.assertEqual(
            snapshot(items, 50).observed_leader_completed_laps,
            2,
        )

    def test_freshness_uses_event_not_arrival(self):
        state = snapshot(
            (record("a", 10, 50, timing(1)),),
            60,
            ReconstructionPolicy(timing_max_age_ms=20),
        )

        field = state.driver_for("D00").timing

        self.assertEqual(
            field.status,
            ObservationStatus.STALE,
        )

        self.assertEqual(
            field.value.completed_laps,
            1,
        )

        self.assertIsNone(field.current_value)

        self.assertIsNone(state.observed_leader_completed_laps)

    def test_freshness_boundary(self):
        items = (record("a", 10, 20, timing(1)),)

        policy = ReconstructionPolicy(timing_max_age_ms=20)

        self.assertEqual(
            snapshot(items, 30, policy).drivers[0].timing.status,
            ObservationStatus.CURRENT,
        )

        self.assertEqual(
            snapshot(items, 31, policy).drivers[0].timing.status,
            ObservationStatus.STALE,
        )

    def test_same_event_conflict_has_all_evidence(self):
        items = (
            record("a", 10, 10, timing(1)),
            record("b", 20, 20, timing(2)),
            record(
                "c",
                20,
                21,
                timing(3),
                source="other",
            ),
        )

        field = snapshot(items).drivers[0].timing

        self.assertEqual(
            field.status,
            ObservationStatus.CONFLICT,
        )

        self.assertIsNone(field.value)

        self.assertEqual(
            {ref.record_id for ref in field.evidence},
            {"b", "c"},
        )

    def test_quality_rejection_and_explicit_opt_in(self):
        items = (
            record("a", 10, 10, timing(1)),
            record(
                "b",
                20,
                20,
                timing(2),
                quality=RaceDataQuality.DERIVED,
            ),
        )

        self.assertEqual(
            snapshot(items).drivers[0].timing.status,
            ObservationStatus.UNUSABLE,
        )

        policy = ReconstructionPolicy(
            accepted_quality=(
                RaceDataQuality.VALID,
                RaceDataQuality.DERIVED,
            )
        )

        self.assertEqual(
            snapshot(
                items,
                policy=policy,
            ).observed_leader_completed_laps,
            2,
        )

    def test_whole_timing_and_tyre_packets_remain_coherent(self):
        items = (
            record(
                "a",
                10,
                10,
                timing(
                    1,
                    position=1,
                    retired=False,
                ),
            ),
            record("b", 10, 10, tyre(5, "old")),
            record("c", 20, 20, timing(2)),
            record(
                "d",
                20,
                20,
                TelemetryTyreObservation(driver_id="D00"),
            ),
        )

        driver = snapshot(items).drivers[0]

        self.assertIsNone(driver.timing.current_value.position)

        self.assertIsNone(driver.tyre.current_value.age_laps)

        self.assertIsNone(driver.tyre.current_value.tyre_set_id)

        self.assertIs(
            driver.retirement.current_value,
            False,
        )

    def test_weather_fields_have_independent_provenance(self):
        items = (
            record(
                "a",
                10,
                10,
                TelemetryWeather(
                    rainfall=True,
                    track_temperature_celsius=32,
                ),
            ),
            record(
                "b",
                70,
                70,
                TelemetryWeather(rainfall=False),
            ),
        )

        weather = snapshot(
            items,
            80,
            ReconstructionPolicy(weather_max_age_ms=20),
        ).weather

        self.assertIs(
            weather.rainfall.current_value,
            False,
        )

        self.assertEqual(
            weather.track_temperature_celsius.status,
            ObservationStatus.STALE,
        )

        self.assertEqual(
            weather.track_temperature_celsius.value,
            32,
        )

        self.assertEqual(
            weather.rainfall.evidence[0].record_id,
            "b",
        )

        self.assertEqual(
            weather.track_temperature_celsius.evidence[0].record_id,
            "a",
        )

    def test_control_scope_partial_updates_and_explicit_unknown(self):
        items = (
            record(
                "a",
                10,
                10,
                TelemetryRaceControl(condition=TelemetryTrackCondition.GREEN),
            ),
            record(
                "b",
                20,
                20,
                TelemetryRaceControl(message="Update"),
            ),
            record(
                "c",
                30,
                30,
                TelemetryRaceControl(
                    scope=TelemetryControlScope.SECTOR,
                    sector=2,
                    condition=TelemetryTrackCondition.YELLOW,
                ),
            ),
            record(
                "d",
                40,
                40,
                TelemetryRaceControl(condition=TelemetryTrackCondition.UNKNOWN),
            ),
        )

        state = snapshot(items, 35)

        self.assertEqual(
            state.control_for("session").condition.current_value,
            TelemetryTrackCondition.GREEN,
        )

        self.assertEqual(
            state.control_for("sector:2").condition.current_value,
            TelemetryTrackCondition.YELLOW,
        )

        self.assertEqual(
            state.control_for("session").message.current_value,
            "Update",
        )

        self.assertEqual(
            snapshot(items).control_for("session").condition.status,
            ObservationStatus.UNKNOWN,
        )

    def test_surface_unknown_does_not_infer_from_rain(self):
        items = (
            record(
                "a",
                10,
                10,
                TelemetryWeather(surface=TelemetrySurface.WET),
            ),
            record(
                "b",
                20,
                20,
                TelemetryWeather(
                    surface=TelemetrySurface.UNKNOWN,
                    rainfall=False,
                ),
            ),
        )

        self.assertEqual(
            snapshot(items).weather.surface.status,
            ObservationStatus.UNKNOWN,
        )

    def test_invalid_race_progress_and_bounds(self):
        cases = (
            (
                (
                    record("a", 10, 10, timing(3)),
                    record("b", 20, 20, timing(2)),
                ),
                "timing_progress_conflict",
            ),
            (
                (record("a", 10, 10, timing(51)),),
                "race_bounds",
            ),
            (
                (
                    record(
                        "a",
                        10,
                        10,
                        timing(1, position=3),
                    ),
                ),
                "race_bounds",
            ),
        )

        for items, code in cases:
            with self.subTest(code=code):
                state = snapshot(items)

                self.assertEqual(
                    state.drivers[0].timing.status,
                    ObservationStatus.CONFLICT,
                )

                self.assertIn(
                    code,
                    {issue.code for issue in state.issues},
                )

    def test_retirement_reversal_and_progress(self):
        state = snapshot(
            (
                record(
                    "a",
                    10,
                    10,
                    timing(3, retired=True),
                ),
                record(
                    "b",
                    20,
                    20,
                    timing(4, retired=False),
                ),
            )
        )

        self.assertEqual(
            state.drivers[0].retirement.status,
            ObservationStatus.CONFLICT,
        )

        self.assertEqual(
            state.drivers[0].timing.status,
            ObservationStatus.CONFLICT,
        )

        self.assertIn(
            "retirement_reversal",
            {issue.code for issue in state.issues},
        )

    def test_tyre_age_reset_valid_only_across_distinct_sets(self):
        first = record(
            "a",
            10,
            10,
            tyre(8, "A"),
        )

        legal = snapshot(
            (
                first,
                record(
                    "b",
                    20,
                    20,
                    tyre(1, "B", 2),
                ),
            )
        )

        conflict = snapshot(
            (
                first,
                record(
                    "b",
                    20,
                    20,
                    tyre(1, "A", 2),
                ),
            )
        )

        unknown = snapshot(
            (
                first,
                record(
                    "b",
                    20,
                    20,
                    tyre(1, None, 2),
                ),
            )
        )

        self.assertEqual(
            legal.drivers[0].tyre.status,
            ObservationStatus.CURRENT,
        )

        self.assertEqual(
            conflict.drivers[0].tyre.status,
            ObservationStatus.CONFLICT,
        )

        self.assertEqual(
            unknown.drivers[0].tyre.status,
            ObservationStatus.CURRENT,
        )

    def test_remount_age_and_stint_regression(self):
        items = (
            record("a", 10, 10, tyre(8, "A")),
            record("b", 20, 20, tyre(1, "B", 2)),
            record("c", 30, 30, tyre(9, "A", 3)),
        )

        self.assertEqual(
            snapshot(items).drivers[0].tyre.status,
            ObservationStatus.CURRENT,
        )

        invalid = snapshot(
            (
                *items,
                record(
                    "d",
                    40,
                    40,
                    tyre(10, "A", 2),
                ),
            )
        )

        self.assertEqual(
            invalid.drivers[0].tyre.status,
            ObservationStatus.CONFLICT,
        )

    def test_unknown_driver_and_overlapping_positions(self):
        state = snapshot(
            (
                record(
                    "a",
                    10,
                    10,
                    timing(1, position=1),
                ),
                record(
                    "b",
                    12,
                    12,
                    TelemetryTiming(
                        driver_id="D01",
                        completed_laps=1,
                        position=1,
                    ),
                ),
                record(
                    "c",
                    15,
                    15,
                    TelemetryCarSample(
                        driver_id="OTHER",
                        speed_kph=20,
                    ),
                ),
            )
        )

        self.assertEqual(
            {issue.code for issue in state.issues},
            {
                "unknown_driver",
                "position_collision",
            },
        )

        self.assertEqual(
            len(state.drivers),
            2,
        )

        self.assertTrue(all(d.timing.status == ObservationStatus.CURRENT for d in state.drivers))

    def test_snapshot_integrity_and_future_reference_validation(self):
        journal = TelemetryJournal(session=session()).ingest((record("a", 10, 10, timing(1)),))

        view = journal.as_of(20)

        state = reconstruct_observed_state(
            view,
            configuration(),
        )

        verify_observed_state(
            view,
            state,
        )

        restored = ObservedRaceState.model_validate_json(state.model_dump_json())

        self.assertEqual(
            restored.fingerprint(),
            state.fingerprint(),
        )

        forged = state.model_copy(update={"view_fingerprint": "f" * 64})

        with self.assertRaises(TelemetryReconstructionError):
            verify_observed_state(
                view,
                forged,
            )

        raw = state.model_dump(mode="json")

        raw["drivers"][0]["timing"]["evidence"][0]["available_time_ms"] = 21

        with self.assertRaises(ValidationError):
            ObservedRaceState.model_validate(raw)

    def test_replay_configuration_and_causal_reconstruction(self):
        with self.assertRaises(TelemetryReconstructionError):
            configuration_from_canonical(dataset())

        config = configuration_from_canonical(
            dataset(),
            scheduled_laps=50,
        )

        journal = replay().journal

        state = reconstruct_observed_state(
            journal.as_of(91001),
            config,
        )

        self.assertEqual(
            state.observed_leader_completed_laps,
            1,
        )

        self.assertEqual(
            state.drivers[0].tyre.status,
            ObservationStatus.MISSING,
        )

        later = reconstruct_observed_state(
            journal.as_of(92001),
            config,
        )

        self.assertIsNone(later.drivers[0].tyre.current_value.tyre_set_id)

        self.assertIsNone(later.drivers[0].retirement.current_value)


class TelemetryRaceStateTrackerTests(TestCase):
    def test_append_and_resume_match_batch(self):
        first = record(
            "a",
            10,
            20,
            timing(1),
        )

        second = record(
            "b",
            30,
            40,
            timing(2),
        )

        initial = TelemetryRaceStateTracker.start(configuration())

        earlier = initial.advance(
            (first,),
            20,
        )

        later = earlier.advance(
            (second,),
            40,
        )

        self.assertEqual(
            later.state,
            snapshot(
                (first, second),
                40,
            ),
        )

        self.assertEqual(
            earlier.state.observed_leader_completed_laps,
            1,
        )

        resumed = TelemetryRaceStateTracker.resume(
            later.journal,
            configuration(),
            40,
        )

        self.assertEqual(resumed, later)

        self.assertEqual(
            TelemetryRaceStateTracker.model_validate_json(later.model_dump_json()),
            later,
        )

    def test_backdated_receipts_future_receipts_and_clock_regression(self):
        tracker = TelemetryRaceStateTracker.start(configuration()).advance(
            (),
            30,
        )

        cases = (
            (
                (record("a", 10, 20, timing(1)),),
                40,
            ),
            (
                (record("b", 30, 30, timing(1)),),
                40,
            ),
            (
                (record("c", 40, 50, timing(1)),),
                40,
            ),
            (
                (),
                29,
            ),
        )

        original = tracker.model_dump_json()

        for items, cutoff in cases:
            with (
                self.subTest(cutoff=cutoff),
                self.assertRaises(TelemetryReconstructionError),
            ):
                tracker.advance(
                    items,
                    cutoff,
                )

        self.assertEqual(
            tracker.model_dump_json(),
            original,
        )

    def test_duplicate_and_idle_cutoff(self):
        item = record(
            "a",
            10,
            20,
            timing(1),
        )

        tracker = TelemetryRaceStateTracker.start(
            configuration(),
            ReconstructionPolicy(timing_max_age_ms=20),
        ).advance(
            (item,),
            20,
        )

        self.assertEqual(
            tracker.advance((item,), 20),
            tracker,
        )

        idle = tracker.advance(
            (),
            31,
        )

        self.assertEqual(
            idle.state.drivers[0].timing.status,
            ObservationStatus.STALE,
        )

        self.assertEqual(
            idle.journal,
            tracker.journal,
        )

    def test_late_event_with_new_receipt_is_allowed(self):
        initial = TelemetryRaceStateTracker.start(configuration())

        before = initial.advance(
            (record("a", 20, 30, timing(2)),),
            30,
        )

        after = before.advance(
            (record("b", 10, 40, timing(1)),),
            40,
        )

        self.assertEqual(
            after.state.observed_leader_completed_laps,
            2,
        )

        self.assertEqual(
            len(after.journal.records),
            2,
        )

    def test_resume_rejects_future_prefix(self):
        journal = TelemetryJournal(session=session()).ingest((record("a", 10, 50, timing(1)),))

        with self.assertRaises(TelemetryReconstructionError):
            TelemetryRaceStateTracker.resume(
                journal,
                configuration(),
                40,
            )
