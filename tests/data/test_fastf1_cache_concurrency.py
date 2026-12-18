from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from threading import Event
from time import monotonic
from unittest.mock import Mock

import pytest
from filelock import FileLock, Timeout

from f1_rsai.data.fastf1_cache import (
    FastF1CacheError,
    FastF1CacheManager,
)
from f1_rsai.data.fastf1_config import (
    FastF1AcquisitionConfig,
    FastF1ConfigurationError,
)


def build_manager(root, timeout=2.0, cache_name="cache"):
    return FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=root / cache_name,
            raw_dir=root / "raw",
            lock_timeout_seconds=timeout,
        )
    )


def process_hold_lock(lock_path, ready, release):
    with FileLock(str(lock_path), timeout=5):
        ready.set()

        if not release.wait(20):
            raise RuntimeError("Release signal not received.")


def process_inspect_cache(root, output):
    try:
        manager = build_manager(root, timeout=10)
        info = manager.inspect()

        output.put(
            (
                "success",
                info.file_count,
                info.size_bytes,
            )
        )

    except (
        FastF1CacheError,
        FastF1ConfigurationError,
        OSError,
        Timeout,
    ) as exc:
        output.put(("error", type(exc).__name__))


@pytest.fixture
def provider(monkeypatch):
    calls = Mock()

    monkeypatch.setattr(
        "fastf1.Cache.configure",
        calls.configure,
    )

    monkeypatch.setattr(
        "fastf1.Cache.set_enabled",
        calls.set_enabled,
    )

    monkeypatch.setattr(
        "fastf1.Cache.offline_mode",
        calls.offline_mode,
    )

    monkeypatch.setattr(
        "fastf1.Cache.clear_cache",
        calls.clear_cache,
    )

    return calls


@pytest.fixture
def manager(tmp_path):
    return build_manager(tmp_path)


def test_thread_lock_timeout(tmp_path, provider):
    owner = build_manager(tmp_path)
    contender = build_manager(tmp_path, timeout=0.2)

    with ThreadPoolExecutor(max_workers=1) as executor, owner.provider_context():
        started = monotonic()

        future = executor.submit(contender.inspect)

        with pytest.raises(
            FastF1CacheError,
            match="thread lock acquisition timed out",
        ) as exc_info:
            future.result(timeout=5)

        elapsed = monotonic() - started

        assert isinstance(
            exc_info.value.__cause__,
            Timeout,
        )

        assert elapsed >= 0.15
        assert elapsed < 5

    assert contender.inspect().exists


def test_thread_lock_is_global_across_cache_directories(
    tmp_path,
    provider,
):
    first = build_manager(
        tmp_path,
        cache_name="first",
    )

    second = build_manager(
        tmp_path,
        timeout=0.2,
        cache_name="second",
    )

    with ThreadPoolExecutor(max_workers=1) as executor, first.provider_context():
        future = executor.submit(second.inspect)

        with pytest.raises(
            FastF1CacheError,
            match="thread lock acquisition timed out",
        ):
            future.result(timeout=5)

    assert not second.inspect().exists


def test_nested_operation_fails_without_deadlock(
    tmp_path,
    provider,
):
    manager = build_manager(
        tmp_path,
        timeout=0.2,
    )

    with (
        manager.provider_context(),
        pytest.raises(
            FastF1CacheError,
            match="thread lock acquisition timed out",
        ),
    ):
        manager.inspect()

    assert manager.inspect().exists


def test_concurrent_acquisitions_are_serialized(
    manager,
    provider,
):
    entered = Event()
    release = Event()
    second_started = Event()
    second_entered = Event()

    def first_acquisition():
        with manager.provider_context():
            entered.set()

            if not release.wait(5):
                raise RuntimeError("Release signal not received.")

    def second_acquisition():
        second_started.set()

        with manager.provider_context():
            second_entered.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_acquisition)

        try:
            assert entered.wait(5)

            second = executor.submit(second_acquisition)

            assert second_started.wait(5)
            assert not second_entered.wait(0.1)

        finally:
            release.set()

        first.result(timeout=5)
        second.result(timeout=5)

    assert second_entered.is_set()
    assert provider.configure.call_count == 2


def test_cleanup_blocked_during_acquisition(
    tmp_path,
    provider,
):
    owner = build_manager(tmp_path)
    cleaner = build_manager(tmp_path, timeout=0.2)

    with ThreadPoolExecutor(max_workers=1) as executor, owner.provider_context():
        file = owner.cache_dir / "sample.bin"
        file.write_bytes(b"preserve")

        future = executor.submit(
            cleaner.clear,
            dry_run=False,
            confirm=True,
        )

        with pytest.raises(
            FastF1CacheError,
            match="thread lock acquisition timed out",
        ):
            future.result(timeout=5)

        assert file.read_bytes() == b"preserve"

    provider.clear_cache.assert_not_called()


def test_thread_lock_released_after_exception(
    manager,
    provider,
):
    def failing_acquisition():
        with manager.provider_context():
            raise RuntimeError("Simulated failure")

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(failing_acquisition)

        with pytest.raises(
            RuntimeError,
            match="Simulated failure",
        ):
            future.result(timeout=5)

    assert manager.inspect().exists


def test_timeout_inside_provider_context_is_preserved(
    manager,
    provider,
):
    original = Timeout("internal-provider.lock")

    with pytest.raises(Timeout) as exc_info, manager.provider_context():
        raise original

    assert exc_info.value is original
    assert manager.inspect().exists


def test_filesystem_lock_timeout(tmp_path):
    manager = build_manager(
        tmp_path,
        timeout=0.2,
    )

    with (
        FileLock(
            str(manager.lock_path),
            timeout=2,
        ),
        pytest.raises(
            FastF1CacheError,
            match="cache lock acquisition timed out",
        ) as exc_info,
    ):
        manager.inspect()

    assert isinstance(
        exc_info.value.__cause__,
        Timeout,
    )

    assert not manager.inspect().exists


def test_filesystem_lock_released_after_exception(
    manager,
    provider,
):
    with pytest.raises(RuntimeError), manager.provider_context():
        raise RuntimeError("Simulated failure")

    with FileLock(
        str(manager.lock_path),
        timeout=1,
    ):
        assert True


def test_interprocess_lock_timeout(tmp_path):
    manager = build_manager(
        tmp_path,
        timeout=0.2,
    )

    context = get_context("spawn")

    ready = context.Event()
    release = context.Event()

    process = context.Process(
        target=process_hold_lock,
        args=(
            manager.lock_path,
            ready,
            release,
        ),
    )

    process.start()

    try:
        assert ready.wait(15)

        with pytest.raises(
            FastF1CacheError,
            match="cache lock acquisition timed out",
        ):
            manager.inspect()

    finally:
        release.set()
        process.join(timeout=15)

        if process.is_alive():
            process.terminate()
            process.join(timeout=5)

    assert process.exitcode == 0
    assert not manager.inspect().exists


def test_interprocess_lock_recovers_after_termination(
    tmp_path,
):
    manager = build_manager(tmp_path)

    context = get_context("spawn")

    ready = context.Event()
    release = context.Event()

    process = context.Process(
        target=process_hold_lock,
        args=(
            manager.lock_path,
            ready,
            release,
        ),
    )

    process.start()

    try:
        assert ready.wait(15)

    finally:
        if process.is_alive():
            process.terminate()

        process.join(timeout=10)

    assert not process.is_alive()
    assert process.exitcode is not None
    assert process.exitcode != 0

    assert not manager.inspect().exists


def test_concurrent_process_inspection(tmp_path):
    manager = build_manager(tmp_path)

    manager.cache_dir.mkdir()

    (manager.cache_dir / "first.bin").write_bytes(b"123")
    (manager.cache_dir / "second.bin").write_bytes(b"45678")

    context = get_context("spawn")
    output = context.Queue()

    processes = [
        context.Process(
            target=process_inspect_cache,
            args=(tmp_path, output),
        )
        for _ in range(3)
    ]

    started = []

    try:
        for process in processes:
            process.start()
            started.append(process)

        results = [output.get(timeout=30) for _ in processes]

        for process in processes:
            process.join(timeout=15)

        assert all(process.exitcode == 0 for process in processes)

        assert results == [
            ("success", 2, 8),
            ("success", 2, 8),
            ("success", 2, 8),
        ]

    finally:
        for process in started:
            if process.is_alive():
                process.terminate()

            process.join(timeout=5)

        output.close()
        output.join_thread()


def test_cleanup_blocked_by_external_process(
    tmp_path,
    provider,
):
    manager = build_manager(
        tmp_path,
        timeout=0.2,
    )

    with manager.provider_context():
        pass

    file = manager.cache_dir / "sample.bin"
    file.write_bytes(b"preserve")

    context = get_context("spawn")

    ready = context.Event()
    release = context.Event()

    process = context.Process(
        target=process_hold_lock,
        args=(
            manager.lock_path,
            ready,
            release,
        ),
    )

    process.start()

    try:
        assert ready.wait(15)

        with pytest.raises(
            FastF1CacheError,
            match="cache lock acquisition timed out",
        ):
            manager.clear(
                dry_run=False,
                confirm=True,
            )

        assert file.read_bytes() == b"preserve"

        provider.clear_cache.assert_not_called()

    finally:
        release.set()
        process.join(timeout=15)

        if process.is_alive():
            process.terminate()
            process.join(timeout=5)

    assert process.exitcode == 0
    assert manager.inspect().file_count == 1
