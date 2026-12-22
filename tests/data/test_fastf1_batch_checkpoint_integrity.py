import sqlite3
from contextlib import closing
from dataclasses import replace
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
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.filesystem_safety import FilesystemSafetyError


def make_checkpoint(tmp_path):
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

    checkpoint = FastF1BatchCheckpoint(
        tmp_path / "checkpoints",
        request,
        config=config,
    )

    checkpoint.initialize()

    return checkpoint


def make_failure(checkpoint):
    return FastF1BatchRaceResult(
        request=checkpoint.request.races[0],
        status=BatchRaceStatus.FAILED,
        failure_kind=AcquisitionFailureKind.NETWORK,
        elapsed_seconds=1.5,
    )


def execute_sql(checkpoint, sql, parameters=()):
    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute(sql, parameters)


def test_configuration_changes_checkpoint_identity(tmp_path):
    first = make_checkpoint(tmp_path)

    second = FastF1BatchCheckpoint(
        first.directory,
        first.request,
        config=replace(
            first.config,
            minimum_interval_seconds=10,
        ),
    )

    assert first.fingerprint != second.fingerprint
    assert first.database_path != second.database_path


def test_history_retains_previous_outcomes(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    failure = make_failure(checkpoint)

    checkpoint.record(failure)

    checkpoint.record(
        FastF1BatchRaceResult(
            request=failure.request,
            status=BatchRaceStatus.MISSING,
            failure_kind=AcquisitionFailureKind.MISSING_DATA,
        )
    )

    assert len(checkpoint.load()) == 1

    history = checkpoint.load_history()

    assert len(history) == 2
    assert history[0]["status"] == "failed"
    assert history[1]["status"] == "missing"
    assert history[0]["sequence"] < history[1]["sequence"]


def test_history_survives_reopening(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint))

    reopened = FastF1BatchCheckpoint(
        checkpoint.directory,
        checkpoint.request,
        config=checkpoint.config,
    )

    reopened.initialize()

    assert reopened.load_history() == checkpoint.load_history()


def test_initial_cooldown_is_absent(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    assert checkpoint.load_cooldown() is None


def test_cooldown_persistence(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    deadline = datetime.now(UTC) + timedelta(seconds=60)

    checkpoint.record(
        make_failure(checkpoint),
        cooldown_until=deadline,
    )

    reopened = FastF1BatchCheckpoint(
        checkpoint.directory,
        checkpoint.request,
        config=checkpoint.config,
    )

    reopened.initialize()

    assert reopened.load_cooldown() == deadline


def test_cooldown_cannot_be_shortened(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    now = datetime.now(UTC)

    later = now + timedelta(seconds=120)
    earlier = now + timedelta(seconds=30)

    checkpoint.record(
        make_failure(checkpoint),
        cooldown_until=later,
    )

    checkpoint.record(
        make_failure(checkpoint),
        cooldown_until=earlier,
    )

    assert checkpoint.load_cooldown() == later


def test_naive_cooldown_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    deadline = datetime.now(UTC).replace(tzinfo=None)

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(
            make_failure(checkpoint),
            cooldown_until=deadline,
        )

    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()


@pytest.mark.parametrize(
    "elapsed",
    [-1.0, float("inf"), "invalid"],
)
def test_invalid_elapsed_time_rejected(tmp_path, elapsed):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint))

    execute_sql(
        checkpoint,
        "UPDATE outcomes SET elapsed_seconds = ?",
        (elapsed,),
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load()


@pytest.mark.parametrize(
    "timestamp",
    ["invalid", "2026-01-01T12:00:00"],
)
def test_invalid_timestamp_rejected(tmp_path, timestamp):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint))

    execute_sql(
        checkpoint,
        "UPDATE outcomes SET updated_at = ?",
        (timestamp,),
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load()


def test_failed_outcome_requires_failure_category(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint))

    execute_sql(
        checkpoint,
        "UPDATE outcomes SET failure_kind = NULL",
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load()


def test_missing_outcome_requires_missing_category(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint))

    execute_sql(
        checkpoint,
        "UPDATE outcomes SET status = 'missing'",
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load()


def test_skipped_outcome_rejects_failure_category(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint))

    execute_sql(
        checkpoint,
        "UPDATE outcomes SET status = 'skipped'",
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load()


def test_unexpected_table_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    execute_sql(
        checkpoint,
        "CREATE TABLE unexpected (value TEXT)",
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.initialize()


def test_unexpected_trigger_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    execute_sql(
        checkpoint,
        """
        CREATE TRIGGER unexpected
        AFTER INSERT ON outcomes
        BEGIN
            SELECT 1;
        END
        """,
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(make_failure(checkpoint))


def test_modified_schema_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    execute_sql(
        checkpoint,
        "ALTER TABLE outcomes ADD COLUMN unexpected TEXT",
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load()


def test_metadata_checked_before_recording(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    execute_sql(
        checkpoint,
        """
        UPDATE metadata
        SET value = 'invalid'
        WHERE key = 'execution_fingerprint'
        """,
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(make_failure(checkpoint))


def test_invalid_runtime_state_rolls_back_outcome(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    execute_sql(
        checkpoint,
        """
        INSERT INTO runtime_state (key, value)
        VALUES ('unexpected', 'invalid')
        """,
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(
            make_failure(checkpoint),
            cooldown_until=datetime.now(UTC),
        )

    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()


def test_hard_linked_database_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    alias = tmp_path / "alias.sqlite3"

    try:
        alias.hardlink_to(checkpoint.database_path)

    except OSError:
        pytest.skip("Hard links unavailable.")

    with pytest.raises(FilesystemSafetyError):
        checkpoint.load()


def test_missing_database_is_not_recreated_by_load(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.database_path.unlink()

    with pytest.raises(sqlite3.OperationalError):
        checkpoint.load()

    assert not checkpoint.database_path.exists()


def test_invalid_history_record_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint))

    execute_sql(
        checkpoint,
        "UPDATE history SET status = 'invalid'",
    )

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load_history()
