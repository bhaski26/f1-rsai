import sqlite3
from contextlib import closing

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_checkpoint import (
    FastF1BatchCheckpoint,
    FastF1BatchCheckpointError,
    batch_request_fingerprint,
)
from f1_rsai.data.fastf1_batch_contract import FastF1BatchRequest
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind


def make_request():
    return FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2023, 1),
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2024, 5),
        )
    )


def make_checkpoint(tmp_path):
    checkpoint = FastF1BatchCheckpoint(
        tmp_path / "checkpoints",
        make_request(),
    )

    checkpoint.initialize()

    return checkpoint


def make_failure(request):
    return FastF1BatchRaceResult(
        request=request,
        status=BatchRaceStatus.FAILED,
        failure_kind=AcquisitionFailureKind.NETWORK,
        elapsed_seconds=1.25,
    )


def test_fingerprint_deterministic():
    request = make_request()

    reversed_request = FastF1BatchRequest(races=tuple(reversed(request.races)))

    assert batch_request_fingerprint(request) == batch_request_fingerprint(reversed_request)


def test_fingerprint_length():
    assert len(batch_request_fingerprint(make_request())) == 64


def test_different_requests_have_different_identity():
    first = make_request()

    second = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    assert batch_request_fingerprint(first) != batch_request_fingerprint(second)


def test_initialize_empty_checkpoint(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    assert checkpoint.database_path.is_file()
    assert checkpoint.load() == ()


def test_initialize_is_idempotent(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.initialize()
    checkpoint.initialize()

    assert checkpoint.load() == ()


def test_record_failure(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    request = checkpoint.request.races[0]

    checkpoint.record(make_failure(request))

    rows = checkpoint.load()

    assert len(rows) == 1
    assert rows[0]["season"] == request.season
    assert rows[0]["round_number"] == request.round
    assert rows[0]["status"] == "failed"
    assert rows[0]["failure_kind"] == "network"
    assert rows[0]["elapsed_seconds"] == 1.25


def test_checkpoint_survives_reopening(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint.request.races[0]))

    reopened = FastF1BatchCheckpoint(
        checkpoint.directory,
        checkpoint.request,
    )

    reopened.initialize()

    assert reopened.load() == checkpoint.load()


def test_record_updates_existing_outcome(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    request = checkpoint.request.races[0]

    checkpoint.record(make_failure(request))

    checkpoint.record(
        FastF1BatchRaceResult(
            request=request,
            status=BatchRaceStatus.MISSING,
            failure_kind=AcquisitionFailureKind.MISSING_DATA,
        )
    )

    rows = checkpoint.load()

    assert len(rows) == 1
    assert rows[0]["status"] == "missing"
    assert rows[0]["failure_kind"] == "missing_data"


def test_record_order_is_deterministic(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    for request in reversed(checkpoint.request.races):
        checkpoint.record(make_failure(request))

    rows = checkpoint.load()

    assert [(row["season"], row["round_number"]) for row in rows] == [
        (2023, 1),
        (2024, 4),
        (2024, 5),
    ]


def test_unrequested_race_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(make_failure(FastF1SessionRequest(2022, 1)))

    assert checkpoint.load() == ()


def test_invalid_outcome_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.record(None)


def test_metadata_mismatch_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute("""
                UPDATE metadata
                SET value = 'invalid'
                WHERE key = 'request_fingerprint'
                """)

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.initialize()


def test_schema_version_mismatch_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute("""
                UPDATE metadata
                SET value = '999'
                WHERE key = 'schema_version'
                """)

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.initialize()


def test_invalid_persisted_status_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint.request.races[0]))

    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute("""
                UPDATE outcomes
                SET status = 'invalid'
                """)

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load()


def test_invalid_failure_category_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint.request.races[0]))

    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute("""
                UPDATE outcomes
                SET failure_kind = 'invalid'
                """)

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load()


def test_execution_lock_released(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    with checkpoint.execution_lock():
        checkpoint.record(make_failure(checkpoint.request.races[0]))

    with checkpoint.execution_lock():
        assert len(checkpoint.load()) == 1


def test_execution_lock_released_after_failure(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    with pytest.raises(RuntimeError), checkpoint.execution_lock():
        raise RuntimeError("Interrupted execution.")

    with checkpoint.execution_lock():
        assert checkpoint.load() == ()


def test_success_without_snapshot_rejected(tmp_path):
    checkpoint = make_checkpoint(tmp_path)

    checkpoint.record(make_failure(checkpoint.request.races[0]))

    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute("""
                UPDATE outcomes
                SET status = 'acquired',
                    failure_kind = NULL
                """)

    with pytest.raises(FastF1BatchCheckpointError):
        checkpoint.load()
