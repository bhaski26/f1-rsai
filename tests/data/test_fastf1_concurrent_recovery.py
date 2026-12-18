from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from f1_rsai.data import fastf1_cache
from f1_rsai.data.fastf1_cache import FastF1CacheManager
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_lifecycle import (
    FastF1LifecycleError,
    LifecycleFailureKind,
    ProviderHealthGuard,
    record_lifecycle_failure,
)


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(
        fastf1_cache,
        "PROVIDER_HEALTH",
        ProviderHealthGuard(),
    )

    return FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            lock_timeout_seconds=5.0,
        )
    )


@pytest.mark.parametrize(
    "kind",
    [
        LifecycleFailureKind.AUTHENTICATION_RESET,
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
        LifecycleFailureKind.SQLITE_ROLLBACK,
        LifecycleFailureKind.SQLITE_CONNECTION_CLOSE,
    ],
)
def test_quarantine_recorded_before_thread_release(
    manager,
    monkeypatch,
    kind,
):
    original_lock = fastf1_cache._PROVIDER_LOCK

    observed = []

    class ObservedLock:
        def acquire(self, *args, **kwargs):
            return original_lock.acquire(*args, **kwargs)

        def release(self):
            observed.append(fastf1_cache.PROVIDER_HEALTH.failures)

            original_lock.release()

    monkeypatch.setattr(
        fastf1_cache,
        "_PROVIDER_LOCK",
        ObservedLock(),
    )

    original = RuntimeError("Lifecycle failure")

    record_lifecycle_failure(
        original,
        kind,
        "Unsafe provider state.",
    )

    with (
        pytest.raises(RuntimeError) as exc_info,
        manager._locked(),
    ):
        raise original

    assert exc_info.value is original

    assert observed == [(kind,)]

    assert not original_lock.locked()


def test_file_release_failure_quarantines_before_thread_release(
    manager,
    monkeypatch,
):
    original_lock = fastf1_cache._PROVIDER_LOCK

    observed = []

    class ObservedLock:
        def acquire(self, *args, **kwargs):
            return original_lock.acquire(*args, **kwargs)

        def release(self):
            observed.append(fastf1_cache.PROVIDER_HEALTH.failures)

            original_lock.release()

    monkeypatch.setattr(
        fastf1_cache,
        "_PROVIDER_LOCK",
        ObservedLock(),
    )

    file_lock = Mock()

    file_lock.release.side_effect = RuntimeError("File lock release failed")

    monkeypatch.setattr(
        manager,
        "_create_lock",
        Mock(return_value=file_lock),
    )

    with (
        pytest.raises(RuntimeError),
        manager._locked(),
    ):
        pass

    assert observed == [(LifecycleFailureKind.FILE_LOCK_RELEASE,)]

    assert not original_lock.locked()


def test_waiting_thread_cannot_enter_quarantined_provider(
    manager,
    monkeypatch,
):
    entered = Event()
    waiting = Event()
    proceed = Event()

    original_lock = fastf1_cache._PROVIDER_LOCK

    class ObservedLock:
        def acquire(self, *args, **kwargs):
            if original_lock.locked():
                waiting.set()

            return original_lock.acquire(*args, **kwargs)

        def release(self):
            original_lock.release()

    monkeypatch.setattr(
        fastf1_cache,
        "_PROVIDER_LOCK",
        ObservedLock(),
    )

    second_operation = Mock()

    def first_worker():
        original = RuntimeError("Restoration failed")

        record_lifecycle_failure(
            original,
            LifecycleFailureKind.PROVIDER_STATE_RESTORE,
            "Unsafe provider state.",
        )

        with (
            pytest.raises(RuntimeError),
            manager._locked(),
        ):
            entered.set()

            assert proceed.wait(timeout=5)

            raise original

    def second_worker():
        with (
            pytest.raises(FastF1LifecycleError),
            manager._locked(),
        ):
            second_operation()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_worker)

        try:
            assert entered.wait(timeout=5)

            second = executor.submit(second_worker)

            assert waiting.wait(timeout=5)

        finally:
            proceed.set()

        first.result(timeout=10)
        second.result(timeout=10)

    second_operation.assert_not_called()

    assert not fastf1_cache.PROVIDER_HEALTH.is_healthy

    assert not original_lock.locked()


def test_ordinary_failure_does_not_quarantine_before_release(
    manager,
):
    with (
        pytest.raises(ValueError),
        manager._locked(),
    ):
        raise ValueError("Ordinary acquisition failure")

    with manager._locked():
        pass

    assert fastf1_cache.PROVIDER_HEALTH.is_healthy
