import subprocess
import sys
from pathlib import Path
from textwrap import dedent

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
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

PROCESS_TIMEOUT = 60


WORKER_SOURCE = dedent("""
    import os
    import sys
    from pathlib import Path

    from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
    from f1_rsai.data.fastf1_batch_contract import (
        FastF1BatchConfig,
        FastF1BatchRequest,
    )
    from f1_rsai.data.fastf1_batch_lock import (
        FastF1BatchLock,
        FastF1BatchLockTimeout,
    )
    from f1_rsai.data.fastf1_batch_resume import (
        FastF1ResumableBatchExecutor,
    )
    from f1_rsai.data.fastf1_config import (
        AcquisitionMode,
        FastF1AcquisitionConfig,
    )

    root = Path(sys.argv[1])
    action = sys.argv[2]

    config = FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            mode=AcquisitionMode.SNAPSHOT_ONLY,
            raw_dir=root / "raw",
            cache_dir=root / "cache",
        )
    )

    request = FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2023, 1),
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2024, 5),
        )
    )

    executor = FastF1ResumableBatchExecutor(
        config,
        checkpoint_dir=root / "checkpoints",
    )

    if action == "interrupt":
        def callback(progress, outcome):
            if progress.completed == 1:
                os._exit(73)

        executor.execute(
            request,
            progress_callback=callback,
        )

        raise RuntimeError(
            "Expected abrupt process termination."
        )

    elif action == "resume":
        result = executor.execute(request)

        assert result.missing_count == 3
        assert result.failed_count == 0

        print("RESUME_PASS", flush=True)

    elif action == "lock_contention":
        lock = FastF1BatchLock(
            root / "raw",
            timeout_seconds=0.2,
        )

        try:
            with lock.acquire():
                print("UNEXPECTED_LOCK", flush=True)

        except FastF1BatchLockTimeout:
            print("CONTENTION_PASS", flush=True)

    elif action == "lock_crash":
        with executor.batch_lock.acquire():
            os._exit(74)

    elif action == "lock_available":
        with executor.batch_lock.acquire():
            print("LOCK_PASS", flush=True)

    else:
        raise ValueError("Unknown worker action.")
    """)


def make_executor(tmp_path):
    return FastF1ResumableBatchExecutor(
        FastF1BatchConfig(
            acquisition=FastF1AcquisitionConfig(
                mode=AcquisitionMode.SNAPSHOT_ONLY,
                raw_dir=tmp_path / "raw",
                cache_dir=tmp_path / "cache",
            )
        ),
        checkpoint_dir=tmp_path / "checkpoints",
    )


def make_request():
    return FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2023, 1),
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2024, 5),
        )
    )


def run_worker(
    root: Path,
    action: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER_SOURCE,
            str(root),
            action,
        ],
        capture_output=True,
        text=True,
        timeout=PROCESS_TIMEOUT,
        check=False,
    )


def test_abrupt_exit_preserves_committed_outcome(
    tmp_path,
):
    result = run_worker(
        tmp_path,
        "interrupt",
    )

    assert result.returncode == 73, result.stderr

    executor = make_executor(tmp_path)

    checkpoint = executor.checkpoint_for(make_request())

    rows = checkpoint.load()

    assert len(rows) == 1
    assert rows[0]["season"] == 2023
    assert rows[0]["round_number"] == 1
    assert rows[0]["status"] == "missing"

    assert len(checkpoint.load_history()) == 1


def test_resume_in_separate_process(tmp_path):
    interrupted = run_worker(
        tmp_path,
        "interrupt",
    )

    assert interrupted.returncode == 73

    resumed = run_worker(
        tmp_path,
        "resume",
    )

    assert resumed.returncode == 0, resumed.stderr
    assert "RESUME_PASS" in resumed.stdout

    executor = make_executor(tmp_path)

    checkpoint = executor.checkpoint_for(make_request())

    assert len(checkpoint.load()) == 3
    assert len(checkpoint.load_history()) == 4


def test_cross_process_lock_contention(tmp_path):
    executor = make_executor(tmp_path)

    with executor.batch_lock.acquire():
        result = run_worker(
            tmp_path,
            "lock_contention",
        )

    assert result.returncode == 0, result.stderr
    assert "CONTENTION_PASS" in result.stdout
    assert "UNEXPECTED_LOCK" not in result.stdout


def test_abrupt_exit_releases_batch_lock(tmp_path):
    interrupted = run_worker(
        tmp_path,
        "lock_crash",
    )

    assert interrupted.returncode == 74

    recovered = run_worker(
        tmp_path,
        "lock_available",
    )

    assert recovered.returncode == 0, recovered.stderr
    assert "LOCK_PASS" in recovered.stdout


def test_checkpoint_lock_released_after_abrupt_exit(
    tmp_path,
):
    interrupted = run_worker(
        tmp_path,
        "interrupt",
    )

    assert interrupted.returncode == 73

    executor = make_executor(tmp_path)

    checkpoint = executor.checkpoint_for(make_request())

    with checkpoint.execution_lock():
        assert len(checkpoint.load()) == 1


def test_repeated_process_recovery(tmp_path):
    interrupted = run_worker(
        tmp_path,
        "interrupt",
    )

    assert interrupted.returncode == 73

    for _ in range(2):
        result = run_worker(
            tmp_path,
            "resume",
        )

        assert result.returncode == 0, result.stderr
        assert "RESUME_PASS" in result.stdout

    executor = make_executor(tmp_path)

    checkpoint = executor.checkpoint_for(make_request())

    assert len(checkpoint.load()) == 3
    assert len(checkpoint.load_history()) == 7
