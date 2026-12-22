import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_checkpoint import (
    FastF1BatchCheckpoint,
    FastF1BatchCheckpointError,
)
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_intent import (
    AcquisitionIntentStage,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)


@pytest.fixture
def checkpoint(tmp_path):
    request = FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2023, 1),
            FastF1SessionRequest(2024, 4),
        )
    )

    config = FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            raw_dir=tmp_path / "raw",
            cache_dir=tmp_path / "cache",
        )
    )

    result = FastF1BatchCheckpoint(
        tmp_path / "checkpoints",
        request,
        config=config,
    )

    result.initialize()

    return result


def execute_sql(checkpoint, sql, parameters=()):
    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute(sql, parameters)


def downgrade_to_v2(checkpoint):
    """Construct an exact version-2 checkpoint schema."""

    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute("DROP TABLE snapshot_provenance")

        connection.execute("DROP TABLE acquisition_intents")

        connection.execute("""
            UPDATE metadata
            SET value = '2'
            WHERE key = 'schema_version'
            """)


def failure(request):
    return FastF1BatchRaceResult(
        request=request,
        status=BatchRaceStatus.FAILED,
        failure_kind=AcquisitionFailureKind.NETWORK,
    )


def success(checkpoint, intent):
    request = intent.request

    directory = (
        checkpoint.config.acquisition.raw_dir
        / f"{request.season}_{request.round}_race"
        / intent.expected_snapshot_name
    )

    reference = FastF1SnapshotReference(
        season=request.season,
        round_number=request.round,
        retrieved_at=intent.expected_retrieved_at,
        directory=directory,
    )

    return FastF1BatchRaceResult(
        request=request,
        status=BatchRaceStatus.ACQUIRED,
        reference=reference,
    )


def test_initial_intent_is_absent(checkpoint):
    assert checkpoint.load_intent() is None


def test_begin_intent_is_durable(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    reopened = FastF1BatchCheckpoint(
        checkpoint.directory,
        checkpoint.request,
        config=checkpoint.config,
    )

    reopened.initialize()

    assert reopened.load_intent() == intent
    assert intent.stage is AcquisitionIntentStage.STARTED
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()


def test_duplicate_intent_rejected(checkpoint):
    first = checkpoint.begin_intent(checkpoint.request.races[0])

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.begin_intent(checkpoint.request.races[1])

    assert checkpoint.load_intent() == first


def test_unrequested_intent_rejected(checkpoint):
    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.begin_intent(FastF1SessionRequest(2024, 5))

    assert checkpoint.load_intent() is None


def test_prepare_publication_is_durable(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    timestamp = datetime.now(UTC)

    prepared = checkpoint.prepare_publication(
        intent,
        timestamp,
    )

    assert prepared.stage is (AcquisitionIntentStage.PUBLICATION_PENDING)

    assert prepared.expected_retrieved_at == timestamp
    assert checkpoint.load_intent() == prepared


def test_stale_intent_cannot_prepare(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    prepared = checkpoint.prepare_publication(
        intent,
        datetime.now(UTC),
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.prepare_publication(
            intent,
            datetime.now(UTC),
        )

    assert checkpoint.load_intent() == prepared


def test_record_cannot_bypass_intent(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(failure(intent.request))

    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()
    assert checkpoint.load_intent() == intent


def test_failure_resolves_started_intent(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    checkpoint.record(
        failure(intent.request),
        resolve_intent=intent,
    )

    assert checkpoint.load_intent() is None
    assert checkpoint.load()[0]["status"] == "failed"
    assert len(checkpoint.load_history()) == 1


def test_success_resolves_prepared_intent(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    prepared = checkpoint.prepare_publication(
        intent,
        datetime.now(UTC),
    )

    checkpoint.record(
        success(checkpoint, prepared),
        resolve_intent=prepared,
    )

    assert checkpoint.load_intent() is None
    assert checkpoint.load()[0]["status"] == "acquired"
    assert len(checkpoint.load_history()) == 1


def test_wrong_race_cannot_resolve_intent(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(
            failure(checkpoint.request.races[1]),
            resolve_intent=intent,
        )

    assert checkpoint.load_intent() == intent
    assert checkpoint.load() == ()


def test_resolution_rollback_preserves_intent(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    execute_sql(
        checkpoint,
        """
        INSERT INTO runtime_state (key, value)
        VALUES ('invalid', 'invalid')
        """,
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(
            failure(intent.request),
            resolve_intent=intent,
            cooldown_until=datetime.now(UTC),
        )

    assert checkpoint.load_intent() == intent
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()


def test_stale_resolution_rejected(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    prepared = checkpoint.prepare_publication(
        intent,
        datetime.now(UTC),
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(
            failure(intent.request),
            resolve_intent=intent,
        )

    assert checkpoint.load_intent() == prepared


def test_invalid_intent_payload_rejected(checkpoint):
    checkpoint.begin_intent(checkpoint.request.races[0])

    execute_sql(
        checkpoint,
        """
        UPDATE acquisition_intents
        SET payload = ?
        """,
        ("invalid-json",),
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load_intent()


def test_completed_race_cannot_begin_intent(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    prepared = checkpoint.prepare_publication(
        intent,
        datetime.now(UTC),
    )

    checkpoint.record(
        success(checkpoint, prepared),
        resolve_intent=prepared,
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.begin_intent(intent.request)

    assert checkpoint.load_intent() is None


def test_wrong_publication_timestamp_rejected(checkpoint):
    intent = checkpoint.begin_intent(checkpoint.request.races[0])

    timestamp = datetime.now(UTC)

    prepared = checkpoint.prepare_publication(
        intent,
        timestamp,
    )

    wrong = intent.prepare_publication(timestamp + timedelta(seconds=1))

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(
            success(checkpoint, wrong),
            resolve_intent=prepared,
        )

    assert checkpoint.load_intent() == prepared
    assert checkpoint.load() == ()


def test_v2_migration_preserves_history(checkpoint):
    request = checkpoint.request.races[0]

    deadline = datetime.now(UTC) + timedelta(seconds=60)

    checkpoint.record(
        failure(request),
        cooldown_until=deadline,
    )

    previous_history = checkpoint.load_history()
    previous_outcomes = checkpoint.load()
    previous_fingerprint = checkpoint.fingerprint

    downgrade_to_v2(checkpoint)

    checkpoint.initialize()

    assert checkpoint.fingerprint == previous_fingerprint
    assert checkpoint.load_history() == previous_history
    assert checkpoint.load() == previous_outcomes
    assert checkpoint.load_cooldown() == deadline
    assert checkpoint.load_intent() is None
    assert checkpoint.load_all_provenance() == ()

    with closing(sqlite3.connect(checkpoint.database_path)) as connection:
        version = connection.execute("""
            SELECT value
            FROM metadata
            WHERE key = 'schema_version'
            """).fetchone()

        tables = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """).fetchall()

    assert version == ("4",)
    assert ("acquisition_intents",) in tables
    assert ("snapshot_provenance",) in tables

    intent = checkpoint.begin_intent(request)

    assert checkpoint.load_intent() == intent


def test_invalid_v2_migration_rolls_back(checkpoint):
    downgrade_to_v2(checkpoint)

    execute_sql(
        checkpoint,
        "CREATE TABLE unexpected (value TEXT)",
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.initialize()

    with closing(sqlite3.connect(checkpoint.database_path)) as connection:
        version = connection.execute("""
            SELECT value
            FROM metadata
            WHERE key = 'schema_version'
            """).fetchone()

        tables = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """).fetchall()

    assert version == ("2",)
    assert ("acquisition_intents",) not in tables
    assert ("snapshot_provenance",) not in tables
    assert ("unexpected",) in tables
