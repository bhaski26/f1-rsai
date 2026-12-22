from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    ExistingSnapshotPolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_intent import (
    AcquisitionIntentStage,
)
from f1_rsai.data.fastf1_batch_resume import (
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fastf1"

RACE = FastF1SessionRequest(2024, 4)

PUBLICATION_CRASH_EXIT_CODE = 81
PREPARATION_CRASH_EXIT_CODE = 82
TRANSACTION_CRASH_EXIT_CODE = 83
PROVIDER_CRASH_EXIT_CODE = 84


WORKER_SOURCE = r'''
import os
import sqlite3
import sys

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    ExistingSnapshotPolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_resume import (
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_offline import FastF1OfflineClient


action = sys.argv[1]
workspace = Path(sys.argv[2])
source_raw = Path(sys.argv[3])

race = FastF1SessionRequest(2024, 4)
request = FastF1BatchRequest(races=(race,))

config = FastF1BatchConfig(
    acquisition=FastF1AcquisitionConfig(
        mode=AcquisitionMode.CACHE_ONLY,
        raw_dir=workspace / "raw",
        cache_dir=workspace / "cache",
    ),
    existing_snapshot_policy=ExistingSnapshotPolicy.REFRESH,
    minimum_interval_seconds=0,
)

executor = FastF1ResumableBatchExecutor(
    config,
    checkpoint_dir=workspace / "checkpoints",
)

checkpoint = executor.checkpoint_for(request)


def fetch_from_snapshot(request):
    result = FastF1OfflineClient(
        raw_dir=source_raw
    ).fetch_race(request)

    return replace(
        result.data,
        retrieved_at=datetime.now(UTC),
    )


def forbidden_provider(*args, **kwargs):
    raise AssertionError(
        "Provider access must not occur during recovery."
    )


if action == "crash_after_publication":
    executor.client.fetch_race = fetch_from_snapshot

    original_save = executor.ingestor.save

    def save_and_crash(data, **kwargs):
        directory = original_save(data, **kwargs)

        assert directory.is_dir()
        assert (directory / "manifest.json").is_file()

        os._exit(81)

    executor.ingestor.save = save_and_crash

    executor.execute(request)

    raise AssertionError("Expected publication crash.")


elif action == "crash_before_publication":
    executor.client.fetch_race = fetch_from_snapshot

    original_save = executor.ingestor.save

    def save_and_crash(data, *, bind_publication):
        def prepare_and_crash(binding):
            bind_publication(binding)

            intent = checkpoint.load_intent()

            assert intent is not None
            assert intent.manifest_sha256 == (
                binding.identity.manifest_sha256
            )

            binding.verify_staging()

            assert not binding.destination_directory.exists()

            os._exit(82)

        return original_save(
            data,
            bind_publication=prepare_and_crash,
        )

    executor.ingestor.save = save_and_crash

    executor.execute(request)

    raise AssertionError("Expected preparation crash.")


elif action == "crash_during_provider":
    def fetch_and_crash(request):
        intent = checkpoint.load_intent()

        assert intent is not None
        assert intent.request == request

        os._exit(84)

    executor.client.fetch_race = fetch_and_crash

    executor.execute(request)

    raise AssertionError("Expected provider crash.")


elif action == "crash_during_transaction":
    checkpoint.initialize()

    connection = sqlite3.connect(
        checkpoint.database_path,
        timeout=30,
    )

    connection.execute("PRAGMA synchronous = FULL")
    connection.execute("BEGIN IMMEDIATE")

    values = (
        race.season,
        race.round,
        "failed",
        None,
        "unknown",
        1.0,
        datetime.now(UTC).isoformat(),
    )

    connection.execute(
        """
        INSERT INTO outcomes (
            season,
            round_number,
            status,
            snapshot_directory,
            failure_kind,
            elapsed_seconds,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        values,
    )

    connection.execute(
        """
        INSERT INTO history (
            season,
            round_number,
            status,
            snapshot_directory,
            failure_kind,
            elapsed_seconds,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        values,
    )

    connection.execute(
        "DELETE FROM acquisition_intents"
    )

    os._exit(83)


elif action == "recover_without_provider":
    executor.client.fetch_race = forbidden_provider

    result = executor.execute(request)

    assert result.complete_success
    assert result.reused_count == 1
    assert result.acquired_count == 0
    assert checkpoint.load_intent() is None

    print("RECOVERED_WITHOUT_PROVIDER", flush=True)


elif action == "recover_with_provider":
    executor.client.fetch_race = fetch_from_snapshot

    result = executor.execute(request)

    assert result.complete_success
    assert result.acquired_count == 1
    assert checkpoint.load_intent() is None

    print("RECOVERED_WITH_PROVIDER", flush=True)


else:
    raise ValueError(f"Unknown worker action: {action}")
'''


@pytest.fixture
def source_raw_dir():
    catalog = FastF1SnapshotCatalog(SOURCE_RAW_DIR)

    references = catalog.discover(
        RACE.season,
        RACE.round,
    )

    if not references:
        pytest.skip("Japanese GP reference snapshot is unavailable.")

    # A present but corrupt snapshot must fail, not skip.
    result = FastF1OfflineClient(raw_dir=SOURCE_RAW_DIR).fetch_race(RACE)

    assert result.data.request == RACE

    return SOURCE_RAW_DIR


@pytest.fixture
def workspace(tmp_path):
    return tmp_path


def make_executor(workspace):
    config = FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            mode=AcquisitionMode.CACHE_ONLY,
            raw_dir=workspace / "raw",
            cache_dir=workspace / "cache",
        ),
        existing_snapshot_policy=ExistingSnapshotPolicy.REFRESH,
        minimum_interval_seconds=0,
    )

    return FastF1ResumableBatchExecutor(
        config,
        checkpoint_dir=workspace / "checkpoints",
    )


def make_request():
    return FastF1BatchRequest(races=(RACE,))


def run_worker(
    action,
    workspace,
    source_raw_dir=SOURCE_RAW_DIR,
    *,
    expected_exit_code=0,
):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER_SOURCE,
            action,
            str(workspace),
            str(source_raw_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == expected_exit_code, (
        f"Unexpected worker exit code: {result.returncode}\n"
        f"Expected: {expected_exit_code}\n"
        f"Action: {action}\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    return result


def discover_publications(workspace):
    return FastF1SnapshotCatalog(workspace / "raw").discover(
        RACE.season,
        RACE.round,
    )


def test_real_publication_survives_abrupt_process_exit(
    workspace,
    source_raw_dir,
):
    run_worker(
        "crash_after_publication",
        workspace,
        source_raw_dir,
        expected_exit_code=PUBLICATION_CRASH_EXIT_CODE,
    )

    executor = make_executor(workspace)
    checkpoint = executor.checkpoint_for(make_request())

    intent = checkpoint.load_intent()

    assert intent is not None
    assert intent.stage is (AcquisitionIntentStage.PUBLICATION_PENDING)

    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()

    references = discover_publications(workspace)

    assert len(references) == 1

    reference = references[0]

    assert reference.retrieved_at == (intent.expected_retrieved_at)

    assert reference.snapshot_name == (intent.expected_snapshot_name)

    replay = FastF1OfflineClient(raw_dir=workspace / "raw").replay(reference)

    assert replay.data.request == RACE
    assert not replay.data.laps.empty
    assert not replay.data.weather.empty
    assert not replay.data.race_control_messages.empty
    assert not replay.data.results.empty


def test_refresh_recovers_real_publication_without_provider(
    workspace,
    source_raw_dir,
):
    run_worker(
        "crash_after_publication",
        workspace,
        source_raw_dir,
        expected_exit_code=PUBLICATION_CRASH_EXIT_CODE,
    )

    original_references = discover_publications(workspace)

    assert len(original_references) == 1

    result = run_worker(
        "recover_without_provider",
        workspace,
        source_raw_dir,
    )

    assert "RECOVERED_WITHOUT_PROVIDER" in result.stdout

    assert discover_publications(workspace) == (original_references)

    checkpoint = make_executor(workspace).checkpoint_for(make_request())

    assert checkpoint.load_intent() is None

    outcomes = checkpoint.load()
    history = checkpoint.load_history()

    assert len(outcomes) == 1
    assert len(history) == 1

    assert outcomes[0]["status"] == "acquired"
    assert history[0]["status"] == "acquired"

    assert outcomes[0]["snapshot_directory"] == str(original_references[0].directory)


def test_repeated_restart_preserves_original_provenance(
    workspace,
    source_raw_dir,
):
    run_worker(
        "crash_after_publication",
        workspace,
        source_raw_dir,
        expected_exit_code=PUBLICATION_CRASH_EXIT_CODE,
    )

    run_worker(
        "recover_without_provider",
        workspace,
        source_raw_dir,
    )

    checkpoint = make_executor(workspace).checkpoint_for(make_request())

    original_history = checkpoint.load_history()
    original_outcomes = checkpoint.load()
    original_references = discover_publications(workspace)

    for _ in range(2):
        run_worker(
            "recover_without_provider",
            workspace,
            source_raw_dir,
        )

    assert checkpoint.load_history() == original_history
    assert checkpoint.load() == original_outcomes
    assert checkpoint.load_intent() is None

    assert discover_publications(workspace) == (original_references)


def test_crash_before_publication_leaves_no_visible_snapshot(
    workspace,
    source_raw_dir,
):
    run_worker(
        "crash_before_publication",
        workspace,
        source_raw_dir,
        expected_exit_code=PREPARATION_CRASH_EXIT_CODE,
    )

    checkpoint = make_executor(workspace).checkpoint_for(make_request())

    intent = checkpoint.load_intent()

    assert intent is not None
    assert intent.stage is (AcquisitionIntentStage.PUBLICATION_PENDING)

    assert discover_publications(workspace) == ()
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()

    race_directory = workspace / "raw" / "2024_4_race"

    staging_directories = tuple(
        path
        for path in race_directory.iterdir()
        if path.is_dir() and path.name.startswith(".retrieved_")
    )

    assert len(staging_directories) == 1

    assert (staging_directories[0] / "manifest.json").is_file()


def test_unpublished_snapshot_is_retried_after_restart(
    workspace,
    source_raw_dir,
):
    run_worker(
        "crash_before_publication",
        workspace,
        source_raw_dir,
        expected_exit_code=PREPARATION_CRASH_EXIT_CODE,
    )

    result = run_worker(
        "recover_with_provider",
        workspace,
        source_raw_dir,
    )

    assert "RECOVERED_WITH_PROVIDER" in result.stdout

    checkpoint = make_executor(workspace).checkpoint_for(make_request())

    history = checkpoint.load_history()

    assert checkpoint.load_intent() is None
    assert len(history) == 2

    assert history[0]["status"] == "failed"
    assert history[0]["failure_kind"] == "unknown"
    assert history[1]["status"] == "acquired"

    assert len(discover_publications(workspace)) == 1


def test_provider_crash_preserves_started_intent(
    workspace,
):
    run_worker(
        "crash_during_provider",
        workspace,
        expected_exit_code=PROVIDER_CRASH_EXIT_CODE,
    )

    checkpoint = make_executor(workspace).checkpoint_for(make_request())

    intent = checkpoint.load_intent()

    assert intent is not None
    assert intent.request == RACE
    assert intent.stage is AcquisitionIntentStage.STARTED

    assert intent.expected_retrieved_at is None
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()

    assert discover_publications(workspace) == ()


def test_provider_crash_can_be_retried(
    workspace,
    source_raw_dir,
):
    run_worker(
        "crash_during_provider",
        workspace,
        expected_exit_code=PROVIDER_CRASH_EXIT_CODE,
    )

    run_worker(
        "recover_with_provider",
        workspace,
        source_raw_dir,
    )

    checkpoint = make_executor(workspace).checkpoint_for(make_request())

    history = checkpoint.load_history()

    assert checkpoint.load_intent() is None
    assert len(history) == 2

    assert history[0]["status"] == "failed"
    assert history[1]["status"] == "acquired"

    assert len(discover_publications(workspace)) == 1


def test_abrupt_sqlite_transaction_rolls_back_every_change(
    workspace,
):
    checkpoint = make_executor(workspace).checkpoint_for(make_request())

    checkpoint.initialize()

    intent = checkpoint.begin_intent(RACE)

    run_worker(
        "crash_during_transaction",
        workspace,
        expected_exit_code=TRANSACTION_CRASH_EXIT_CODE,
    )

    checkpoint.initialize()

    assert checkpoint.load_intent() == intent
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()


def test_transaction_crash_after_publication_is_recoverable(
    workspace,
    source_raw_dir,
):
    run_worker(
        "crash_after_publication",
        workspace,
        source_raw_dir,
        expected_exit_code=PUBLICATION_CRASH_EXIT_CODE,
    )

    checkpoint = make_executor(workspace).checkpoint_for(make_request())

    original_intent = checkpoint.load_intent()
    original_references = discover_publications(workspace)

    assert original_intent is not None

    run_worker(
        "crash_during_transaction",
        workspace,
        source_raw_dir,
        expected_exit_code=TRANSACTION_CRASH_EXIT_CODE,
    )

    assert checkpoint.load_intent() == original_intent
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()

    run_worker(
        "recover_without_provider",
        workspace,
        source_raw_dir,
    )

    assert checkpoint.load_intent() is None

    assert checkpoint.load()[0]["status"] == "acquired"
    assert len(checkpoint.load_history()) == 1

    assert discover_publications(workspace) == (original_references)


def test_corrupt_published_snapshot_retains_intent(
    workspace,
    source_raw_dir,
):
    run_worker(
        "crash_after_publication",
        workspace,
        source_raw_dir,
        expected_exit_code=PUBLICATION_CRASH_EXIT_CODE,
    )

    executor = make_executor(workspace)
    request = make_request()

    checkpoint = executor.checkpoint_for(request)

    original_intent = checkpoint.load_intent()

    reference = discover_publications(workspace)[0]

    # Corrupt only the isolated test copy.
    laps_path = reference.directory / "laps.parquet"

    with laps_path.open("ab") as file:
        file.write(b"intentional-test-corruption")

    from unittest.mock import Mock

    from f1_rsai.data.fastf1_batch_resume import (
        FastF1BatchResumeError,
    )

    provider = Mock(side_effect=AssertionError("Corrupt publication must not trigger acquisition."))

    executor.client.fetch_race = provider

    with pytest.raises(
        FastF1BatchResumeError,
        match="reconciled safely",
    ):
        executor.execute(request)

    provider.assert_not_called()

    assert checkpoint.load_intent() == original_intent
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()
