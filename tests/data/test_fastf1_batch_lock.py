from concurrent.futures import ThreadPoolExecutor

import pytest

from f1_rsai.data.fastf1_batch_lock import (
    FastF1BatchLock,
    FastF1BatchLockError,
    FastF1BatchLockTimeout,
)
from f1_rsai.data.filesystem_safety import (
    FilesystemSafetyError,
)


def test_lock_identity(tmp_path):
    first = FastF1BatchLock(tmp_path / "raw")

    second = FastF1BatchLock(tmp_path / "raw")

    assert first.lock_path == second.lock_path


def test_distinct_roots_have_distinct_locks(
    tmp_path,
):
    first = FastF1BatchLock(tmp_path / "raw_one")

    second = FastF1BatchLock(tmp_path / "raw_two")

    assert first.lock_path != second.lock_path


def test_lock_acquisition(tmp_path):
    lock = FastF1BatchLock(tmp_path / "raw")

    with lock.acquire():
        assert lock.lock_path.is_file()


def test_lock_can_be_reacquired(tmp_path):
    lock = FastF1BatchLock(tmp_path / "raw")

    with lock.acquire():
        pass

    with lock.acquire():
        assert lock.lock_path.is_file()


def test_lock_released_after_exception(tmp_path):
    lock = FastF1BatchLock(tmp_path / "raw")

    with pytest.raises(RuntimeError), lock.acquire():
        raise RuntimeError("Interrupted execution.")

    with lock.acquire():
        assert lock.lock_path.is_file()


def test_overlapping_batches_are_serialized(
    tmp_path,
):
    first = FastF1BatchLock(tmp_path / "raw")

    second = FastF1BatchLock(
        tmp_path / "raw",
        timeout_seconds=0.1,
    )

    with first.acquire(), pytest.raises(FastF1BatchLockTimeout), second.acquire():
        pytest.fail("Concurrent batch was admitted.")


def test_cross_thread_contention(tmp_path):
    first = FastF1BatchLock(tmp_path / "raw")

    def competing_execution():
        second = FastF1BatchLock(
            tmp_path / "raw",
            timeout_seconds=0.1,
        )

        with second.acquire():
            return True

    with first.acquire(), ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(competing_execution)

        with pytest.raises(FastF1BatchLockTimeout):
            future.result(timeout=5)


def test_independent_roots_can_execute(
    tmp_path,
):
    first = FastF1BatchLock(tmp_path / "raw_one")

    second = FastF1BatchLock(tmp_path / "raw_two")

    with first.acquire(), second.acquire():
        assert first.lock_path.is_file()
        assert second.lock_path.is_file()


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        True,
        "1",
        float("nan"),
        float("inf"),
        86401,
    ],
)
def test_invalid_timeout_rejected(
    tmp_path,
    timeout,
):
    with pytest.raises(FastF1BatchLockError):
        FastF1BatchLock(
            tmp_path / "raw",
            timeout_seconds=timeout,
        )


def test_existing_directory_at_lock_path_rejected(
    tmp_path,
):
    lock = FastF1BatchLock(tmp_path / "raw")

    lock.lock_path.mkdir()

    with pytest.raises(FilesystemSafetyError), lock.acquire():
        pytest.fail("Unsafe lock path was accepted.")


def test_raw_path_replaced_with_file_rejected(
    tmp_path,
):
    lock = FastF1BatchLock(tmp_path / "raw")

    lock.raw_dir.write_text(
        "invalid",
        encoding="utf-8",
    )

    with pytest.raises(FastF1BatchLockError), lock.acquire():
        pytest.fail("Invalid raw path was accepted.")


def test_hard_linked_lock_rejected(tmp_path):
    lock = FastF1BatchLock(tmp_path / "raw")

    original = tmp_path / "original.lock"

    original.write_bytes(b"")

    try:
        lock.lock_path.hardlink_to(original)

    except OSError:
        pytest.skip("Hard links unavailable.")

    with pytest.raises(FilesystemSafetyError), lock.acquire():
        pytest.fail("Hard-linked lock was accepted.")
