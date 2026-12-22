from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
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
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
)

PUBLICATION_CRASH_EXIT = 81
PREPARATION_CRASH_EXIT = 82
PROVIDER_CRASH_EXIT = 83
TRANSACTION_CRASH_EXIT = 84

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fastf1"

RACE = FastF1SessionRequest(2024, 4)

WORKER_SOURCE = r"""
import os
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_checkpoint import (
    FastF1BatchCheckpoint,
)
from f1_rsai.data.fastf1_batch_contract import (
    ExistingSnapshotPolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_resume import (
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_offline import FastF1OfflineClient

root = Path(sys.argv[1])
source_raw = Path(sys.argv[2])
scenario = sys.argv[3]
policy = ExistingSnapshotPolicy(sys.argv[4])

race = FastF1SessionRequest(2024, 4)
request = FastF1BatchRequest(races=(race,))

config = FastF1BatchConfig(
    acquisition=FastF1AcquisitionConfig(
        raw_dir=root / "raw",
        cache_dir=root / "cache",
    ),
    existing_snapshot_policy=policy,
    minimum_interval_seconds=0,
)

executor = FastF1ResumableBatchExecutor(
    config,
    checkpoint_dir=root / "checkpoints",
)

checkpoint = executor.checkpoint_for(request)

source = FastF1OfflineClient(raw_dir=source_raw)

def fetch(requested_race):
    if scenario == "provider_crash":
        os._exit(83)

    if scenario == "recover_only":
        raise AssertionError(
            "Recovery unexpectedly accessed the provider."
        )

    data = source.fetch_race(requested_race).data

    return replace(
        data,
        retrieved_at=datetime.now(UTC),
    )

executor.client.fetch_race = fetch

if scenario == "publication_crash":
    original_save = executor.ingestor.save

    def save_then_crash(data, **kwargs):
        directory = original_save(data, **kwargs)

        if not directory.is_dir():
            raise AssertionError(
                "Snapshot was not published."
            )

        intent = checkpoint.load_intent()

        if intent is None:
            raise AssertionError(
                "Publication intent was not persisted."
            )

        os._exit(81)

    executor.ingestor.save = save_then_crash

elif scenario == "preparation_crash":
    original_save = executor.ingestor.save

    def prepare_then_crash(data, **kwargs):
        original_callback = kwargs["bind_publication"]

        def crash_callback(binding):
            original_callback(binding)

            intent = checkpoint.load_intent()

            assert intent is not None
            assert intent.manifest_sha256 == (
                binding.identity.manifest_sha256
            )

            binding.verify_staging()

            if binding.destination_directory.exists():
                raise AssertionError(
                    "Publication occurred before crash."
                )

            os._exit(82)

        return original_save(
            data,
            bind_publication=crash_callback,
        )

    executor.ingestor.save = prepare_then_crash

elif scenario == "transaction_crash":
    checkpoint.initialize()

    intent = checkpoint.begin_intent(race)

    with checkpoint._connection() as connection:
        connection.execute(
            '''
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
            ''',
            (
                race.season,
                race.round,
                "failed",
                None,
                "unknown",
                1.0,
                datetime.now(UTC).isoformat(),
            ),
        )

        connection.execute(
            '''
            INSERT INTO history (
                season,
                round_number,
                status,
                snapshot_directory,
                failure_kind,
                elapsed_seconds,
                updated_at
            )
            SELECT
                season,
                round_number,
                status,
                snapshot_directory,
                failure_kind,
                elapsed_seconds,
                updated_at
            FROM outcomes
            '''
        )

        connection.execute(
            "DELETE FROM acquisition_intents WHERE slot = 1"
        )

        os._exit(84)

result = executor.execute(request)

if not result.complete_success:
    raise AssertionError(
        f"Execution did not succeed: {result}"
    )

print(
    f"acquired={result.acquired_count} "
    f"reused={result.reused_count}"
)
"""


@pytest.fixture(scope="module")
def source_raw_dir():
    catalog = FastF1SnapshotCatalog(SOURCE_RAW_DIR)

    references = catalog.discover(
        RACE.season,
        RACE.round,
    )

    if not references:
        pytest.skip("Japanese GP source snapshot is unavailable.")

    FastF1OfflineClient(raw_dir=SOURCE_RAW_DIR).replay(references[-1])

    return SOURCE_RAW_DIR


def make_executor(
    root,
    policy=ExistingSnapshotPolicy.REFRESH,
):
    config = FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            raw_dir=root / "raw",
            cache_dir=root / "cache",
        ),
        existing_snapshot_policy=policy,
        minimum_interval_seconds=0,
    )

    return FastF1ResumableBatchExecutor(
        config,
        checkpoint_dir=root / "checkpoints",
    )


def make_request():
    return FastF1BatchRequest(races=(RACE,))


def run_worker(
    root,
    source_raw,
    scenario,
    policy=ExistingSnapshotPolicy.REFRESH,
):
    environment = os.environ.copy()

    source_path = str(PROJECT_ROOT / "src")

    existing_pythonpath = environment.get("PYTHONPATH")

    environment["PYTHONPATH"] = (
        source_path + os.pathsep + existing_pythonpath if existing_pythonpath else source_path
    )

    return subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER_SOURCE,
            str(root),
            str(source_raw),
            scenario,
            policy.value,
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def assert_exit(result, expected):
    assert result.returncode == expected, (
        f"Expected exit code {expected}, "
        f"received {result.returncode}\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )


def discover(executor):
    return executor.catalog.discover(
        RACE.season,
        RACE.round,
    )


@pytest.mark.parametrize(
    "policy",
    [
        ExistingSnapshotPolicy.REUSE,
        ExistingSnapshotPolicy.REFRESH,
    ],
)
def test_real_publication_survives_process_crash(
    tmp_path,
    source_raw_dir,
    policy,
):
    request = make_request()

    crashed = run_worker(
        tmp_path,
        source_raw_dir,
        "publication_crash",
        policy,
    )

    assert_exit(crashed, PUBLICATION_CRASH_EXIT)

    executor = make_executor(tmp_path, policy)
    checkpoint = executor.checkpoint_for(request)

    checkpoint.initialize()

    intent = checkpoint.load_intent()

    assert intent is not None
    assert intent.stage is (AcquisitionIntentStage.PUBLICATION_PENDING)

    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()

    references = discover(executor)

    assert len(references) == 1

    reference = references[0]

    assert reference.retrieved_at == (intent.expected_retrieved_at)

    assert reference.snapshot_name == (intent.expected_snapshot_name)

    validated = executor.offline.replay(reference)

    assert validated.data.request == RACE
    assert not validated.data.laps.empty
    assert not validated.data.weather.empty
    assert not validated.data.results.empty
    assert not validated.data.race_control_messages.empty

    recovered = run_worker(
        tmp_path,
        source_raw_dir,
        "recover_only",
        policy,
    )

    assert_exit(recovered, 0)

    assert "acquired=0 reused=1" in recovered.stdout

    assert checkpoint.load_intent() is None

    outcomes = checkpoint.load()
    history = checkpoint.load_history()

    assert len(outcomes) == 1
    assert len(history) == 1

    assert outcomes[0]["status"] == "acquired"
    assert outcomes[0]["snapshot_directory"] == str(reference.directory)

    assert discover(executor) == references

    repeated = run_worker(
        tmp_path,
        source_raw_dir,
        "recover_only",
        policy,
    )

    assert_exit(repeated, 0)

    assert "acquired=0 reused=1" in repeated.stdout
    assert len(checkpoint.load_history()) == 1
    assert discover(executor) == references


def test_crash_before_publication_retries_safely(
    tmp_path,
    source_raw_dir,
):
    request = make_request()

    crashed = run_worker(
        tmp_path,
        source_raw_dir,
        "preparation_crash",
    )

    assert_exit(crashed, PREPARATION_CRASH_EXIT)

    executor = make_executor(tmp_path)
    checkpoint = executor.checkpoint_for(request)

    intent = checkpoint.load_intent()

    assert intent is not None
    assert intent.stage is (AcquisitionIntentStage.PUBLICATION_PENDING)

    assert checkpoint.load() == ()
    assert discover(executor) == ()

    recovered = run_worker(
        tmp_path,
        source_raw_dir,
        "normal",
    )

    assert_exit(recovered, 0)

    assert "acquired=1 reused=0" in recovered.stdout

    assert checkpoint.load_intent() is None

    history = checkpoint.load_history()

    assert len(history) == 2
    assert history[0]["status"] == "failed"
    assert history[0]["failure_kind"] == "unknown"
    assert history[1]["status"] == "acquired"

    references = discover(executor)

    assert len(references) == 1

    assert references[0].retrieved_at != (intent.expected_retrieved_at)

    executor.offline.replay(references[0])


def test_crash_during_provider_access_retries_safely(
    tmp_path,
    source_raw_dir,
):
    request = make_request()

    crashed = run_worker(
        tmp_path,
        source_raw_dir,
        "provider_crash",
    )

    assert_exit(crashed, PROVIDER_CRASH_EXIT)

    executor = make_executor(tmp_path)
    checkpoint = executor.checkpoint_for(request)

    intent = checkpoint.load_intent()

    assert intent is not None
    assert intent.stage is AcquisitionIntentStage.STARTED
    assert intent.expected_retrieved_at is None

    assert checkpoint.load() == ()
    assert discover(executor) == ()

    recovered = run_worker(
        tmp_path,
        source_raw_dir,
        "normal",
    )

    assert_exit(recovered, 0)

    assert checkpoint.load_intent() is None

    history = checkpoint.load_history()

    assert len(history) == 2
    assert history[0]["status"] == "failed"
    assert history[1]["status"] == "acquired"

    references = discover(executor)

    assert len(references) == 1

    executor.offline.replay(references[0])


def test_abrupt_transaction_termination_rolls_back(
    tmp_path,
):
    request = make_request()

    crashed = run_worker(
        tmp_path,
        SOURCE_RAW_DIR,
        "transaction_crash",
    )

    assert_exit(crashed, TRANSACTION_CRASH_EXIT)

    executor = make_executor(tmp_path)
    checkpoint = executor.checkpoint_for(request)

    checkpoint.initialize()

    intent = checkpoint.load_intent()

    assert intent is not None
    assert intent.stage is AcquisitionIntentStage.STARTED

    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()

    with closing(sqlite3.connect(checkpoint.database_path)) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchall()

    assert integrity == [("ok",)]


def test_corrupt_publication_fails_closed(
    tmp_path,
    source_raw_dir,
):
    request = make_request()

    crashed = run_worker(
        tmp_path,
        source_raw_dir,
        "publication_crash",
    )

    assert_exit(crashed, PUBLICATION_CRASH_EXIT)

    executor = make_executor(tmp_path)
    checkpoint = executor.checkpoint_for(request)

    references = discover(executor)

    assert len(references) == 1

    reference = references[0]

    laps_file = reference.directory / "laps.parquet"

    with laps_file.open("ab") as file:
        file.write(b"intentional-test-corruption")

    original_intent = checkpoint.load_intent()

    recovered = run_worker(
        tmp_path,
        source_raw_dir,
        "recover_only",
    )

    assert recovered.returncode != 0

    assert "reconciled safely" in recovered.stderr

    assert checkpoint.load_intent() == original_intent
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()


def test_existing_snapshot_collision_does_not_prepare_intent(
    tmp_path,
    source_raw_dir,
):
    executor = make_executor(tmp_path)

    request = make_request()

    source = FastF1OfflineClient(raw_dir=source_raw_dir)

    data = source.fetch_race(RACE).data

    directory = executor.ingestor.save(data)

    checkpoint = executor.checkpoint_for(request)
    checkpoint.initialize()

    intent = checkpoint.begin_intent(RACE)

    callback_calls = []

    def prepare(path):
        callback_calls.append(path)

        checkpoint.prepare_publication(
            intent,
            data.retrieved_at,
        )

    from f1_rsai.data.ingestion.fastf1_raw import (
        FastF1RawIngestionError,
    )

    with pytest.raises(
        FastF1RawIngestionError,
        match="already exists",
    ):
        executor.ingestor.save(
            data,
            before_publication=prepare,
        )

    assert callback_calls == []
    assert checkpoint.load_intent() == intent

    references = discover(executor)

    assert len(references) == 1
    assert references[0].directory == directory

    executor.offline.replay(references[0])
