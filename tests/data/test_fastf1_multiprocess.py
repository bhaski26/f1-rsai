from __future__ import annotations

import multiprocessing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from f1_rsai.data.fastf1_storage import (
    build_snapshot_name,
    calculate_sha256,
    is_staging_directory,
)
from f1_rsai.data.ingestion.fastf1_raw import (
    FastF1RawIngestionError,
    FastF1RawIngestor,
)
from f1_rsai.data.ingestion.fastf1_recovery import (
    FastF1SnapshotRecovery,
)
from f1_rsai.data.validation.fastf1_raw import (
    FastF1RawValidator,
)

PROCESS_TIMEOUT = 90


def _writer_worker(
    raw_dir,
    data,
    barrier,
    results,
):
    """Persist a snapshot from an independent process."""

    try:
        ingestor = FastF1RawIngestor(raw_dir=raw_dir)

        barrier.wait(timeout=PROCESS_TIMEOUT)

        saved = ingestor.save(data)

        results.put(("success", str(saved)))

    except FastF1RawIngestionError as exc:
        results.put(("ingestion_error", str(exc)))

    except Exception as exc:  # noqa: BLE001
        results.put(("unexpected_error", repr(exc)))


def _interrupted_writer_worker(
    raw_dir,
    data,
    ready,
    release,
):
    """Suspend a writer after its first persisted table."""

    original_write = FastF1RawIngestor._write_table

    def interrupted_write(
        table,
        output_path,
    ):
        metadata = original_write(
            table,
            output_path,
        )

        ready.set()

        if not release.wait(timeout=PROCESS_TIMEOUT):
            raise RuntimeError("Interrupted writer timed out.")

        return metadata

    FastF1RawIngestor._write_table = staticmethod(interrupted_write)

    ingestor = FastF1RawIngestor(raw_dir=raw_dir)

    ingestor.save(data)


def _stop_processes(processes):
    """Ensure child processes cannot survive a failed test."""

    for process in processes:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()

            process.join(timeout=10)

            if process.is_alive():
                process.kill()
                process.join(timeout=10)

            assert not process.is_alive()

            process.close()


def _run_writers(
    raw_dir,
    datasets,
):
    """Start independent writers using Windows-compatible spawn."""

    context = multiprocessing.get_context("spawn")

    barrier = context.Barrier(len(datasets))

    results = context.Queue()

    processes = [
        context.Process(
            target=_writer_worker,
            args=(
                raw_dir,
                data,
                barrier,
                results,
            ),
        )
        for data in datasets
    ]

    try:
        for process in processes:
            process.start()

        outcomes = [results.get(timeout=PROCESS_TIMEOUT) for _ in processes]

        for process in processes:
            process.join(timeout=PROCESS_TIMEOUT)

            assert not process.is_alive()
            assert process.exitcode == 0

        return outcomes

    finally:
        _stop_processes(processes)

        results.close()
        results.join_thread()


def _published_snapshots(race_dir):
    return sorted(
        path for path in race_dir.iterdir() if path.is_dir() and path.name.startswith("retrieved_")
    )


def _staging_directories(race_dir):
    return sorted(path for path in race_dir.iterdir() if is_staging_directory(path))


def _snapshot_checksums(snapshot):
    return {path.name: calculate_sha256(path) for path in snapshot.iterdir() if path.is_file()}


def test_multiprocess_duplicate_snapshot(
    tmp_path,
    session_data,
):
    raw_dir = tmp_path / "raw"

    outcomes = _run_writers(
        raw_dir,
        [
            session_data,
            session_data,
        ],
    )

    successes = [value for status, value in outcomes if status == "success"]

    errors = [value for status, value in outcomes if status == "ingestion_error"]

    assert len(successes) == 1
    assert len(errors) == 1

    assert "Snapshot already exists" in errors[0]

    snapshot = Path(successes[0])

    report = FastF1RawValidator().validate(snapshot)

    assert report["valid"] is True

    race_dir = raw_dir / "2024_4_race"

    assert _published_snapshots(race_dir) == [snapshot]

    assert _staging_directories(race_dir) == []


def test_multiprocess_distinct_snapshots(
    tmp_path,
    session_data,
):
    raw_dir = tmp_path / "raw"

    datasets = [
        replace(
            session_data,
            retrieved_at=(session_data.retrieved_at - timedelta(minutes=index)),
        )
        for index in range(3)
    ]

    outcomes = _run_writers(
        raw_dir,
        datasets,
    )

    assert all(status == "success" for status, _ in outcomes), outcomes

    paths = [Path(value) for _, value in outcomes]

    assert len(set(paths)) == 3

    validator = FastF1RawValidator()

    for path in paths:
        report = validator.validate(path)

        assert report["valid"] is True
        assert report["table_count"] == 4

    race_dir = raw_dir / "2024_4_race"

    assert len(_published_snapshots(race_dir)) == 3

    assert _staging_directories(race_dir) == []


@pytest.mark.parametrize(
    "preserve_existing",
    [False, True],
)
def test_process_crash_recovery(
    tmp_path,
    session_data,
    preserve_existing,
):
    raw_dir = tmp_path / "raw"

    ingestor = FastF1RawIngestor(raw_dir=raw_dir)

    existing_snapshot = None
    existing_checksums = None

    if preserve_existing:
        existing_data = replace(
            session_data,
            retrieved_at=(session_data.retrieved_at - timedelta(minutes=1)),
        )

        existing_snapshot = ingestor.save(existing_data)

        existing_checksums = _snapshot_checksums(existing_snapshot)

    context = multiprocessing.get_context("spawn")

    ready = context.Event()
    release = context.Event()

    process = context.Process(
        target=_interrupted_writer_worker,
        args=(
            raw_dir,
            session_data,
            ready,
            release,
        ),
    )

    race_dir = raw_dir / "2024_4_race"

    expected_snapshot = race_dir / build_snapshot_name(session_data.retrieved_at)

    try:
        process.start()

        assert ready.wait(timeout=PROCESS_TIMEOUT), "Writer did not reach its staging checkpoint."

        assert process.is_alive()

        staging = _staging_directories(race_dir)

        assert len(staging) == 1

        assert (staging[0] / "laps.parquet").is_file()

        assert not expected_snapshot.exists()

        process.terminate()

        process.join(timeout=10)

        assert not process.is_alive()
        assert process.exitcode != 0

    finally:
        _stop_processes([process])

    assert not expected_snapshot.exists()

    abandoned = _staging_directories(race_dir)

    assert len(abandoned) == 1

    recovery = FastF1SnapshotRecovery(raw_dir=raw_dir)

    dry_run = recovery.recover(
        2024,
        4,
        dry_run=True,
    )

    assert dry_run.abandoned_count == 1
    assert dry_run.removed_count == 0
    assert abandoned[0].exists()

    recovered = recovery.recover(
        2024,
        4,
        dry_run=False,
    )

    assert recovered.abandoned_count == 1
    assert recovered.removed_count == 1

    assert not abandoned[0].exists()

    assert _staging_directories(race_dir) == []

    repeated = recovery.recover(
        2024,
        4,
        dry_run=False,
    )

    assert repeated.abandoned_count == 0
    assert repeated.removed_count == 0

    if existing_snapshot is not None:
        assert existing_snapshot.exists()

        assert _snapshot_checksums(existing_snapshot) == existing_checksums

        assert FastF1RawValidator().validate(existing_snapshot)["valid"] is True

    retried_snapshot = ingestor.save(session_data)

    assert retried_snapshot == expected_snapshot

    report = FastF1RawValidator().validate(retried_snapshot)

    assert report["valid"] is True
    assert report["table_count"] == 4

    assert _staging_directories(race_dir) == []

    expected_count = 2 if preserve_existing else 1

    assert len(_published_snapshots(race_dir)) == expected_count
