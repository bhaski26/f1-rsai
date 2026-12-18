from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from f1_rsai.data import fastf1_cache
from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_cache import FastF1CacheManager
from f1_rsai.data.fastf1_cache_subprocess import (
    FastF1CacheSubprocess,
    FastF1CacheSubprocessError,
)
from f1_rsai.data.fastf1_cache_worker import (
    classify_worker_failure,
)
from f1_rsai.data.fastf1_config import (
    FastF1AcquisitionConfig,
    FastF1RetryConfig,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
)
from f1_rsai.data.fastf1_lifecycle import (
    FastF1LifecycleError,
    LifecycleFailureKind,
    ProviderHealthGuard,
    record_lifecycle_failure,
)


@pytest.fixture
def config(tmp_path):
    return FastF1AcquisitionConfig(
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
    )


@pytest.fixture
def manager(config, monkeypatch):
    monkeypatch.setattr(
        fastf1_cache,
        "PROVIDER_HEALTH",
        ProviderHealthGuard(),
    )

    return FastF1CacheManager(config)


def quarantine_provider():
    error = RuntimeError("Provider restoration failed")

    record_lifecycle_failure(
        error,
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
        "Provider state is uncertain.",
    )

    fastf1_cache.PROVIDER_HEALTH.record_failure(error)


def test_quarantine_after_thread_lock_acquisition(
    manager,
    monkeypatch,
):
    original_lock = fastf1_cache._PROVIDER_LOCK

    class QuarantiningLock:
        def acquire(self, *args, **kwargs):
            acquired = original_lock.acquire(*args, **kwargs)

            if acquired:
                quarantine_provider()

            return acquired

        def release(self):
            original_lock.release()

    monkeypatch.setattr(
        fastf1_cache,
        "_PROVIDER_LOCK",
        QuarantiningLock(),
    )

    create_lock = Mock()

    monkeypatch.setattr(
        manager,
        "_create_lock",
        create_lock,
    )

    with pytest.raises(FastF1LifecycleError), manager._locked():
        pytest.fail("Quarantined provider was entered")

    create_lock.assert_not_called()

    assert not original_lock.locked()


def test_quarantine_after_file_lock_acquisition(
    manager,
    monkeypatch,
):
    file_lock = Mock()

    file_lock.acquire.side_effect = quarantine_provider

    monkeypatch.setattr(
        manager,
        "_create_lock",
        Mock(return_value=file_lock),
    )

    with pytest.raises(FastF1LifecycleError), manager._locked():
        pytest.fail("Quarantined provider was entered")

    file_lock.acquire.assert_called_once()

    file_lock.release.assert_called_once()

    assert not fastf1_cache._PROVIDER_LOCK.locked()


@pytest.mark.parametrize(
    "kind",
    list(AcquisitionFailureKind),
)
def test_worker_preserves_structured_client_error(kind):
    error = FastF1ClientError(
        "Acquisition failed",
        kind=kind,
    )

    assert classify_worker_failure(error) == kind.value


def test_worker_unknown_client_error_uses_cause():
    error = FastF1ClientError("Acquisition failed")

    error.__cause__ = requests.exceptions.Timeout()

    assert classify_worker_failure(error) == "timeout"


@pytest.mark.parametrize(
    "error",
    [
        PermissionError("Access denied"),
        OSError("Storage unavailable"),
        FileNotFoundError("File disappeared"),
    ],
)
def test_worker_output_preserves_storage_failure(
    monkeypatch,
    tmp_path,
    error,
):
    offline_client = Mock()

    offline_client.discover.side_effect = error

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_cache_subprocess.FastF1OfflineClient",
        Mock(return_value=offline_client),
    )

    request = FastF1SessionRequest(
        season=2024,
        round=4,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        FastF1CacheSubprocess._load_result(
            request,
            tmp_path,
        )

    assert exc_info.value.kind is AcquisitionFailureKind.STORAGE

    assert exc_info.value.__cause__ is error


def test_worker_output_unknown_failure_remains_invalid_data(
    monkeypatch,
    tmp_path,
):
    offline_client = Mock()

    offline_client.discover.side_effect = RuntimeError("Unexpected snapshot failure")

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_cache_subprocess.FastF1OfflineClient",
        Mock(return_value=offline_client),
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        FastF1CacheSubprocess._load_result(
            FastF1SessionRequest(2024, 4),
            tmp_path,
        )

    assert exc_info.value.kind is AcquisitionFailureKind.INVALID_DATA


@pytest.mark.parametrize(
    "error_type",
    [
        requests.exceptions.Timeout,
        requests.exceptions.ConnectionError,
    ],
)
def test_force_renew_never_repeats_destructive_acquisition(
    tmp_path,
    monkeypatch,
    error_type,
):
    config = FastF1AcquisitionConfig(
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
        force_renew=True,
        retry=FastF1RetryConfig(max_attempts=3),
    )

    client = FastF1Client(config=config)

    acquire = Mock(
        side_effect=error_type("Transient provider failure"),
    )

    sleep = Mock()

    monkeypatch.setattr(
        client,
        "_acquire_once",
        acquire,
    )

    monkeypatch.setattr(
        "f1_rsai.data.clients.fastf1.sleep",
        sleep,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(
            FastF1SessionRequest(2024, 4),
        )

    acquire.assert_called_once()

    sleep.assert_not_called()

    assert exc_info.value.attempts == 1

    assert not exc_info.value.retryable


def test_normal_online_acquisition_still_retries(
    config,
    monkeypatch,
):
    client = FastF1Client(config=config)

    acquire = Mock(
        side_effect=requests.exceptions.Timeout("Transient provider failure"),
    )

    sleep = Mock()

    monkeypatch.setattr(
        client,
        "_acquire_once",
        acquire,
    )

    monkeypatch.setattr(
        "f1_rsai.data.clients.fastf1.sleep",
        sleep,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(
            FastF1SessionRequest(2024, 4),
        )

    assert acquire.call_count == config.retry.max_attempts

    assert sleep.call_count == config.retry.max_attempts - 1

    assert exc_info.value.retryable


def test_dependency_versions_match_supported_provider():
    import tomllib

    from f1_rsai.data.fastf1_provider_state import (
        SUPPORTED_PROVIDER_VERSION,
    )

    project_root = Path(__file__).resolve().parents[2]

    with (project_root / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)

    dependencies = project["project"]["dependencies"]

    assert f"fastf1=={SUPPORTED_PROVIDER_VERSION}" in dependencies

    assert "requests-cache==1.3.3" in dependencies
