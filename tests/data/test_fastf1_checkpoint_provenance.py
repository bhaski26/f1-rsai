from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_checkpoint import (
    FastF1BatchCheckpoint,
    FastF1BatchCheckpointError,
)
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_checkpoint_provenance import (
    FastF1CheckpointProvenanceError,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)

REQUEST = FastF1SessionRequest(2024, 4)

BATCH_REQUEST = FastF1BatchRequest(races=(REQUEST,))

RETRIEVED_AT = datetime(
    2026,
    12,
    21,
    12,
    tzinfo=UTC,
)


@pytest.fixture
def checkpoint(tmp_path):
    result = FastF1BatchCheckpoint(
        tmp_path / "checkpoints",
        BATCH_REQUEST,
    )

    result.initialize()

    return result


@pytest.fixture
def reference(tmp_path):
    directory = tmp_path / "raw" / "2024_4_race" / "retrieved_20261221T120000000000Z"

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_bytes(b'{"publication":"original"}')

    return FastF1SnapshotReference(
        season=2024,
        round_number=4,
        retrieved_at=RETRIEVED_AT,
        directory=directory,
    )


@pytest.fixture
def provenance(reference):
    return FastF1SnapshotProvenance.capture(reference)


def success(
    reference,
    status=BatchRaceStatus.REUSED,
):
    return FastF1BatchRaceResult(
        request=REQUEST,
        status=status,
        reference=reference,
    )


def failure():
    return FastF1BatchRaceResult(
        request=REQUEST,
        status=BatchRaceStatus.FAILED,
        failure_kind=AcquisitionFailureKind.NETWORK,
    )


def downgrade_checkpoint(
    checkpoint,
    version,
):
    """Construct an exact legacy schema for migration tests."""

    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute("DROP TABLE snapshot_provenance")

        if version == 2:
            connection.execute("DROP TABLE acquisition_intents")

        connection.execute(
            """
            UPDATE metadata
            SET value = ?
            WHERE key = 'schema_version'
            """,
            (str(version),),
        )


# ------------------------------------------------------------
# Schema and initial state
# ------------------------------------------------------------


def test_new_checkpoint_schema_version(checkpoint):
    with closing(sqlite3.connect(checkpoint.database_path)) as connection:
        version = connection.execute("""
            SELECT value
            FROM metadata
            WHERE key = 'schema_version'
            """).fetchone()

    assert version == ("4",)


def test_initial_provenance_is_empty(checkpoint):
    assert checkpoint.load_all_provenance() == ()


# ------------------------------------------------------------
# Provenance persistence and immutability
# ------------------------------------------------------------


def test_record_reused_snapshot(
    checkpoint,
    reference,
    provenance,
):
    checkpoint.record(
        success(reference),
        provenance=provenance,
    )

    assert checkpoint.load_provenance(reference.directory) == provenance

    assert checkpoint.load_all_provenance() == (provenance,)

    assert len(checkpoint.load()) == 1
    assert len(checkpoint.load_history()) == 1


def test_provenance_survives_reopening(
    checkpoint,
    reference,
    provenance,
):
    checkpoint.record(
        success(reference),
        provenance=provenance,
    )

    reopened = FastF1BatchCheckpoint(
        checkpoint.directory,
        checkpoint.request,
    )

    reopened.initialize()

    assert reopened.load_provenance(reference.directory) == provenance


def test_repeated_record_preserves_identity(
    checkpoint,
    reference,
    provenance,
):
    for _ in range(2):
        checkpoint.record(
            success(reference),
            provenance=provenance,
        )

    assert checkpoint.load_all_provenance() == (provenance,)

    assert len(checkpoint.load_history()) == 2


def test_provenance_cannot_be_replaced(
    checkpoint,
    reference,
    provenance,
):
    checkpoint.record(
        success(reference),
        provenance=provenance,
    )

    (reference.directory / "manifest.json").write_bytes(b'{"publication":"replacement"}')

    replacement = FastF1SnapshotProvenance.capture(reference)

    with pytest.raises(
        FastF1CheckpointProvenanceError,
        match="cannot be replaced",
    ):
        checkpoint.record(
            success(reference),
            provenance=replacement,
        )

    assert checkpoint.load_provenance(reference.directory) == provenance

    assert len(checkpoint.load_history()) == 1


def test_modified_snapshot_rejected(
    checkpoint,
    reference,
    provenance,
):
    (reference.directory / "manifest.json").write_bytes(b'{"publication":"modified"}')

    with pytest.raises(
        FastF1CheckpointProvenanceError,
        match="verification failed",
    ):
        checkpoint.record(
            success(reference),
            provenance=provenance,
        )

    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()
    assert checkpoint.load_all_provenance() == ()


def test_failed_outcome_cannot_have_provenance(
    checkpoint,
    provenance,
):
    with pytest.raises(
        FastF1BatchCheckpointError,
        match="does not match snapshot",
    ):
        checkpoint.record(
            failure(),
            provenance=provenance,
        )


# ------------------------------------------------------------
# Acquisition intent integration
# ------------------------------------------------------------


def test_bound_intent_automatically_persists_provenance(
    checkpoint,
    reference,
    provenance,
):
    intent = checkpoint.begin_intent(REQUEST)

    prepared = checkpoint.prepare_publication(
        intent,
        RETRIEVED_AT,
        manifest_sha256=provenance.manifest_sha256,
    )

    checkpoint.record(
        success(
            reference,
            BatchRaceStatus.ACQUIRED,
        ),
        resolve_intent=prepared,
    )

    assert checkpoint.load_intent() is None

    assert checkpoint.load_provenance(reference.directory) == provenance


def test_conflicting_intent_provenance_rejected(
    checkpoint,
    reference,
    provenance,
):
    intent = checkpoint.begin_intent(REQUEST)

    prepared = checkpoint.prepare_publication(
        intent,
        RETRIEVED_AT,
        manifest_sha256=provenance.manifest_sha256,
    )

    conflicting = replace(
        provenance,
        manifest_sha256="a" * 64,
    )

    with pytest.raises(
        FastF1BatchCheckpointError,
        match="differs from acquisition intent",
    ):
        checkpoint.record(
            success(
                reference,
                BatchRaceStatus.ACQUIRED,
            ),
            resolve_intent=prepared,
            provenance=conflicting,
        )

    assert checkpoint.load_intent() == prepared

    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()
    assert checkpoint.load_all_provenance() == ()


# ------------------------------------------------------------
# Transactional rollback
# ------------------------------------------------------------


def test_provenance_rolls_back_with_outcome(
    checkpoint,
    reference,
    provenance,
    monkeypatch,
):
    intent = checkpoint.begin_intent(REQUEST)

    prepared = checkpoint.prepare_publication(
        intent,
        RETRIEVED_AT,
        manifest_sha256=provenance.manifest_sha256,
    )

    def reject_row(_row):
        raise FastF1BatchCheckpointError("Simulated final validation failure.")

    with monkeypatch.context() as patch:
        patch.setattr(
            checkpoint,
            "_validate_row",
            reject_row,
        )

        with pytest.raises(
            FastF1BatchCheckpointError,
            match="Simulated final validation failure",
        ):
            checkpoint.record(
                success(
                    reference,
                    BatchRaceStatus.ACQUIRED,
                ),
                resolve_intent=prepared,
            )

    assert checkpoint.load_intent() == prepared
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()
    assert checkpoint.load_all_provenance() == ()


# ------------------------------------------------------------
# Backward-compatible checkpoint migration
# ------------------------------------------------------------


@pytest.mark.parametrize(
    "version",
    [2, 3],
)
def test_legacy_migration_preserves_history(
    checkpoint,
    version,
):
    checkpoint.record(failure())

    original_rows = checkpoint.load()
    original_history = checkpoint.load_history()
    original_fingerprint = checkpoint.fingerprint

    downgrade_checkpoint(
        checkpoint,
        version,
    )

    checkpoint.initialize()

    assert checkpoint.load() == original_rows

    assert checkpoint.load_history() == (original_history)

    assert checkpoint.fingerprint == (original_fingerprint)

    assert checkpoint.load_all_provenance() == ()


def test_version_three_migration_preserves_bound_intent(
    checkpoint,
    provenance,
):
    intent = checkpoint.begin_intent(REQUEST)

    prepared = checkpoint.prepare_publication(
        intent,
        RETRIEVED_AT,
        manifest_sha256=provenance.manifest_sha256,
    )

    downgrade_checkpoint(
        checkpoint,
        3,
    )

    checkpoint.initialize()

    assert checkpoint.load_intent() == prepared


def test_migration_does_not_invent_legacy_provenance(
    checkpoint,
    reference,
):
    checkpoint.record(success(reference))

    downgrade_checkpoint(
        checkpoint,
        3,
    )

    checkpoint.initialize()

    assert len(checkpoint.load()) == 1

    assert checkpoint.load_provenance(reference.directory) is None


def test_invalid_legacy_schema_rejected(
    checkpoint,
):
    downgrade_checkpoint(
        checkpoint,
        3,
    )

    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute("CREATE TABLE unexpected (value TEXT)")

    with pytest.raises(
        FastF1BatchCheckpointError,
        match="schema mismatch",
    ):
        checkpoint.initialize()


# ------------------------------------------------------------
# Persisted provenance validation
# ------------------------------------------------------------


def test_invalid_persisted_provenance_rejected(
    checkpoint,
    reference,
    provenance,
):
    checkpoint.record(
        success(reference),
        provenance=provenance,
    )

    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute("""
            UPDATE snapshot_provenance
            SET payload = '{}'
            """)

    with pytest.raises(
        FastF1CheckpointProvenanceError,
    ):
        checkpoint.load_all_provenance()


def test_missing_provenance_returns_none(
    checkpoint,
    reference,
):
    assert checkpoint.load_provenance(reference.directory) is None


def test_failed_attempt_does_not_remove_prior_provenance(
    checkpoint,
    reference,
    provenance,
):
    checkpoint.record(
        success(reference),
        provenance=provenance,
    )

    checkpoint.record(failure())

    assert checkpoint.load_provenance(reference.directory) == provenance

    assert len(checkpoint.load_history()) == 2
