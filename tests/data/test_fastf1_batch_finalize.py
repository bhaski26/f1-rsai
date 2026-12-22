import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_checkpoint import (
    FastF1BatchCheckpoint,
)
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_finalize import (
    FastF1BatchFinalizationError,
    build_checkpoint_manifest,
    finalize_batch,
)
from f1_rsai.data.fastf1_batch_manifest_store import (
    FastF1BatchManifestStore,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
    FastF1BatchResult,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)

TIMESTAMP = datetime(2026, 12, 21, 12, tzinfo=UTC)


@pytest.fixture
def state(tmp_path):
    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    config = FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            mode=AcquisitionMode.SNAPSHOT_ONLY,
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

    directory = config.acquisition.raw_dir / "2024_4_race" / "retrieved_20261221T120000000000Z"

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_bytes(b'{"original":true}')

    reference = FastF1SnapshotReference(
        season=2024,
        round_number=4,
        retrieved_at=TIMESTAMP,
        directory=directory,
    )

    provenance = FastF1SnapshotProvenance.capture(reference)

    outcome = FastF1BatchRaceResult(
        request=race,
        status=BatchRaceStatus.ACQUIRED,
        reference=reference,
    )

    result = FastF1BatchResult(
        request=request,
        outcomes=(outcome,),
    )

    store = FastF1BatchManifestStore(tmp_path / "manifests")

    return checkpoint, result, provenance, store


def record_success(state):
    checkpoint, result, provenance, _store = state

    checkpoint.record(
        result.outcomes[0],
        provenance=provenance,
    )


def execute_sql(checkpoint, sql):
    with closing(sqlite3.connect(checkpoint.database_path)) as connection, connection:
        connection.execute(sql)


def test_finalization_round_trip(state):
    record_success(state)

    checkpoint, result, provenance, store = state

    manifest, path = finalize_batch(
        result,
        checkpoint,
        store,
        created_at=TIMESTAMP,
    )

    assert path.is_file()
    assert manifest.complete_success

    assert manifest.execution_fingerprint == checkpoint.fingerprint
    assert manifest.entries[0].provenance == provenance

    assert (
        store.load(
            manifest.fingerprint,
            verify_publications=True,
        )
        == manifest
    )


def test_finalization_is_idempotent(state):
    record_success(state)

    checkpoint, result, _provenance, store = state

    first, first_path = finalize_batch(
        result,
        checkpoint,
        store,
        created_at=TIMESTAMP,
    )

    second, second_path = finalize_batch(
        result,
        checkpoint,
        store,
        created_at=TIMESTAMP,
    )

    assert first == second
    assert first_path == second_path


def test_resumed_result_uses_original_provenance(state):
    record_success(state)

    checkpoint, result, provenance, _store = state

    resumed = FastF1BatchResult(
        request=result.request,
        outcomes=(
            FastF1BatchRaceResult(
                request=result.request.races[0],
                status=BatchRaceStatus.REUSED,
                reference=result.outcomes[0].reference,
            ),
        ),
    )

    original_manifest = build_checkpoint_manifest(
        result,
        checkpoint,
    )

    resumed_manifest = build_checkpoint_manifest(
        resumed,
        checkpoint,
    )

    assert resumed_manifest.entries[0].provenance == provenance

    assert original_manifest.dataset_fingerprint == resumed_manifest.dataset_fingerprint

    assert resumed_manifest.count(BatchRaceStatus.REUSED) == 1


def test_missing_provenance_rejected(state):
    checkpoint, result, _provenance, store = state

    checkpoint.record(result.outcomes[0])

    with pytest.raises(
        FastF1BatchFinalizationError,
        match="lacks trusted provenance",
    ):
        finalize_batch(
            result,
            checkpoint,
            store,
        )


def test_changed_manifest_rejected(state):
    record_success(state)

    checkpoint, result, provenance, store = state

    (provenance.directory / "manifest.json").write_bytes(b'{"changed":true}')

    with pytest.raises(
        FastF1BatchFinalizationError,
        match="identity verification failed",
    ):
        finalize_batch(
            result,
            checkpoint,
            store,
        )

    assert not list(store.directory.glob("*.json"))


def test_incomplete_checkpoint_rejected(state):
    checkpoint, result, _provenance, _store = state

    with pytest.raises(
        FastF1BatchFinalizationError,
        match="every requested race",
    ):
        build_checkpoint_manifest(
            result,
            checkpoint,
        )


def test_unresolved_intent_rejected(state):
    checkpoint, result, _provenance, _store = state

    checkpoint.begin_intent(result.request.races[0])

    with pytest.raises(
        FastF1BatchFinalizationError,
        match="unresolved acquisition",
    ):
        build_checkpoint_manifest(
            result,
            checkpoint,
        )


def test_history_mismatch_rejected(state):
    record_success(state)

    checkpoint, result, _provenance, _store = state

    execute_sql(
        checkpoint,
        "DELETE FROM history",
    )

    with pytest.raises(
        FastF1BatchFinalizationError,
        match="disagree with history",
    ):
        build_checkpoint_manifest(
            result,
            checkpoint,
        )


def test_result_status_mismatch_rejected(state):
    record_success(state)

    checkpoint, result, _provenance, _store = state

    failed = FastF1BatchResult(
        request=result.request,
        outcomes=(
            FastF1BatchRaceResult(
                request=result.request.races[0],
                status=BatchRaceStatus.SKIPPED,
            ),
        ),
    )

    with pytest.raises(
        FastF1BatchFinalizationError,
        match="Unsuccessful result differs",
    ):
        build_checkpoint_manifest(
            failed,
            checkpoint,
        )


def test_partial_coverage_manifest(state):
    checkpoint, result, _provenance, store = state

    missing = FastF1BatchRaceResult(
        request=result.request.races[0],
        status=BatchRaceStatus.MISSING,
        failure_kind=AcquisitionFailureKind.MISSING_DATA,
    )

    checkpoint.record(missing)

    partial = FastF1BatchResult(
        request=result.request,
        outcomes=(missing,),
    )

    manifest, path = finalize_batch(
        partial,
        checkpoint,
        store,
    )

    assert path.is_file()
    assert not manifest.complete_success
    assert manifest.coverage_fraction == 0
    assert manifest.successful_count == 0


def test_request_mismatch_rejected(state):
    checkpoint, _result, _provenance, _store = state

    race = FastF1SessionRequest(2024, 5)

    result = FastF1BatchResult(
        request=FastF1BatchRequest(races=(race,)),
        outcomes=(
            FastF1BatchRaceResult(
                request=race,
                status=BatchRaceStatus.SKIPPED,
            ),
        ),
    )

    with pytest.raises(
        FastF1BatchFinalizationError,
        match="does not match checkpoint request",
    ):
        build_checkpoint_manifest(
            result,
            checkpoint,
        )
