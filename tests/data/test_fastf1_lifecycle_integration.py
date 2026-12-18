import sqlite3
from unittest.mock import Mock

import pytest
import requests

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_cache import FastF1CacheManager
from f1_rsai.data.fastf1_cache_cleanup import FastF1CleanupError
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
    classify_acquisition_failure,
)
from f1_rsai.data.fastf1_lifecycle import (
    FastF1LifecycleError,
    LifecycleFailureKind,
    collect_lifecycle_failures,
    record_lifecycle_failure,
)
from f1_rsai.data.fastf1_provider_state import (
    FastF1ProviderStateError,
)


@pytest.fixture
def config(tmp_path):
    return FastF1AcquisitionConfig(
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
    )


@pytest.mark.parametrize(
    "kind",
    list(LifecycleFailureKind),
)
@pytest.mark.parametrize(
    "error_type",
    [
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
    ],
)
def test_lifecycle_failure_blocks_retry(
    config,
    monkeypatch,
    kind,
    error_type,
):
    client = FastF1Client(config=config)

    original = error_type("Transient failure")

    record_lifecycle_failure(
        original,
        kind,
        "Resource cleanup failed.",
    )

    acquire = Mock(side_effect=original)
    delay = Mock()

    monkeypatch.setattr(
        client,
        "_acquire_once",
        acquire,
    )

    monkeypatch.setattr(
        "f1_rsai.data.clients.fastf1.sleep",
        delay,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(FastF1SessionRequest(2024, 4))

    failure = exc_info.value

    assert failure.attempts == 1
    assert not failure.retryable
    assert failure.__cause__ is original

    assert collect_lifecycle_failures(failure) == (kind,)

    acquire.assert_called_once()
    delay.assert_not_called()


def test_nested_lifecycle_failure_blocks_retry(
    config,
    monkeypatch,
):
    client = FastF1Client(config=config)

    original = requests.exceptions.Timeout("Request timed out")

    record_lifecycle_failure(
        original,
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
        "Provider restoration failed.",
    )

    wrapper = RuntimeError("Provider failure")
    wrapper.__cause__ = original

    acquire = Mock(side_effect=wrapper)
    delay = Mock()

    monkeypatch.setattr(
        client,
        "_acquire_once",
        acquire,
    )

    monkeypatch.setattr(
        "f1_rsai.data.clients.fastf1.sleep",
        delay,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(FastF1SessionRequest(2024, 4))

    assert exc_info.value.attempts == 1
    assert not exc_info.value.retryable

    assert collect_lifecycle_failures(exc_info.value) == (
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
    )

    acquire.assert_called_once()
    delay.assert_not_called()


def test_existing_client_error_preserves_identity(
    config,
    monkeypatch,
):
    client = FastF1Client(config=config)

    original = FastF1ClientError(
        "Network failure",
        kind=AcquisitionFailureKind.NETWORK,
        retryable=True,
    )

    record_lifecycle_failure(
        original,
        LifecycleFailureKind.FILE_LOCK_RELEASE,
        "File lock release failed.",
    )

    acquire = Mock(side_effect=original)

    monkeypatch.setattr(
        client,
        "_acquire_once",
        acquire,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(FastF1SessionRequest(2024, 4))

    assert exc_info.value is original
    assert original.attempts == 1
    assert not original.retryable

    acquire.assert_called_once()


@pytest.mark.parametrize(
    "error_type",
    [
        FastF1ProviderStateError,
        FastF1LifecycleError,
    ],
)
def test_provider_cleanup_failure_classification(
    error_type,
):
    error = error_type("Cleanup failed")

    error.__cause__ = requests.exceptions.Timeout()

    assert classify_acquisition_failure(error) == AcquisitionFailureKind.PROVIDER


@pytest.mark.parametrize(
    "error",
    [
        sqlite3.DatabaseError(),
        sqlite3.OperationalError(),
        sqlite3.IntegrityError(),
        FastF1CleanupError("Cleanup failed"),
    ],
)
def test_storage_failure_classification(error):
    assert classify_acquisition_failure(error) == AcquisitionFailureKind.STORAGE


def test_file_lock_release_preserves_primary(
    config,
    monkeypatch,
):
    manager = FastF1CacheManager(config)

    lock = Mock()

    lock.release.side_effect = RuntimeError("Release failed")

    monkeypatch.setattr(
        manager,
        "_create_lock",
        Mock(return_value=lock),
    )

    original = ValueError("Primary failure")

    with (
        pytest.raises(ValueError) as exc_info,
        manager._locked(),
    ):
        raise original

    assert exc_info.value is original

    assert collect_lifecycle_failures(original) == (LifecycleFailureKind.FILE_LOCK_RELEASE,)

    lock.release.assert_called_once()


def test_file_lock_release_failure_after_success(
    config,
    monkeypatch,
):
    manager = FastF1CacheManager(config)

    original = RuntimeError("Release failed")

    lock = Mock()
    lock.release.side_effect = original

    monkeypatch.setattr(
        manager,
        "_create_lock",
        Mock(return_value=lock),
    )

    with (
        pytest.raises(RuntimeError) as exc_info,
        manager._locked(),
    ):
        pass

    assert exc_info.value is original

    assert collect_lifecycle_failures(original) == (LifecycleFailureKind.FILE_LOCK_RELEASE,)


def test_thread_lock_release_preserves_primary(
    config,
    monkeypatch,
):
    manager = FastF1CacheManager(config)

    thread_lock = Mock()
    thread_lock.acquire.return_value = True

    thread_lock.release.side_effect = RuntimeError("Thread lock release failed")

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_cache._PROVIDER_LOCK",
        thread_lock,
    )

    file_lock = Mock()

    monkeypatch.setattr(
        manager,
        "_create_lock",
        Mock(return_value=file_lock),
    )

    original = ValueError("Primary failure")

    with (
        pytest.raises(ValueError) as exc_info,
        manager._locked(),
    ):
        raise original

    assert exc_info.value is original

    assert collect_lifecycle_failures(original) == (LifecycleFailureKind.THREAD_LOCK_RELEASE,)

    file_lock.release.assert_called_once()
    thread_lock.release.assert_called_once()


def test_both_lock_release_failures_preserve_primary(
    config,
    monkeypatch,
):
    manager = FastF1CacheManager(config)

    thread_lock = Mock()
    thread_lock.acquire.return_value = True
    thread_lock.release.side_effect = RuntimeError()

    file_lock = Mock()
    file_lock.release.side_effect = RuntimeError()

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_cache._PROVIDER_LOCK",
        thread_lock,
    )

    monkeypatch.setattr(
        manager,
        "_create_lock",
        Mock(return_value=file_lock),
    )

    original = ValueError("Primary failure")

    with (
        pytest.raises(ValueError) as exc_info,
        manager._locked(),
    ):
        raise original

    assert exc_info.value is original

    assert collect_lifecycle_failures(original) == (
        LifecycleFailureKind.FILE_LOCK_RELEASE,
        LifecycleFailureKind.THREAD_LOCK_RELEASE,
    )

    file_lock.release.assert_called_once()
    thread_lock.release.assert_called_once()


def test_thread_lock_released_after_file_release_failure(
    config,
    monkeypatch,
):
    from f1_rsai.data import fastf1_cache

    manager = FastF1CacheManager(config)

    failing_lock = Mock()
    failing_lock.release.side_effect = RuntimeError()

    factory = Mock(return_value=failing_lock)

    monkeypatch.setattr(
        manager,
        "_create_lock",
        factory,
    )

    with (
        pytest.raises(RuntimeError),
        manager._locked(),
    ):
        pass

    assert not fastf1_cache._PROVIDER_LOCK.locked()

    assert not fastf1_cache.PROVIDER_HEALTH.is_healthy

    assert LifecycleFailureKind.FILE_LOCK_RELEASE in fastf1_cache.PROVIDER_HEALTH.failures

    with (
        pytest.raises(FastF1LifecycleError),
        manager._locked(),
    ):
        pass

    factory.assert_called_once()
    failing_lock.release.assert_called_once()
