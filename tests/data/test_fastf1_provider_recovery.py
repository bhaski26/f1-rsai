from unittest.mock import Mock

import pytest
import requests

from f1_rsai.data.fastf1_cache import FastF1CacheManager
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_lifecycle import (
    UNSAFE_PROVIDER_FAILURES,
    FastF1LifecycleError,
    LifecycleFailureKind,
    ProviderHealthGuard,
    collect_lifecycle_failures,
    record_lifecycle_failure,
)


@pytest.fixture
def guard():
    return ProviderHealthGuard()


@pytest.fixture
def manager(tmp_path, monkeypatch, guard):
    monkeypatch.setattr(
        "f1_rsai.data.fastf1_cache.PROVIDER_HEALTH",
        guard,
    )

    return FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )


def make_failure(kind):
    error = RuntimeError("Lifecycle failure")

    record_lifecycle_failure(
        error,
        kind,
        "Lifecycle cleanup failed.",
    )

    return error


def test_initial_provider_health(guard):
    assert guard.is_healthy
    assert guard.failures == ()

    guard.require_healthy()


@pytest.mark.parametrize(
    "kind",
    sorted(UNSAFE_PROVIDER_FAILURES),
)
def test_unsafe_failure_quarantines_provider(
    guard,
    kind,
):
    guard.record_failure(make_failure(kind))

    assert not guard.is_healthy
    assert guard.failures == (kind,)

    with pytest.raises(FastF1LifecycleError) as exc_info:
        guard.require_healthy()

    assert collect_lifecycle_failures(exc_info.value) == (kind,)


def test_ordinary_failure_does_not_quarantine(guard):
    guard.record_failure(requests.exceptions.Timeout())

    assert guard.is_healthy


def test_resource_closure_failure_does_not_quarantine(
    guard,
):
    guard.record_failure(make_failure(LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP))

    assert guard.is_healthy


def test_duplicate_failures_are_deduplicated(guard):
    kind = LifecycleFailureKind.AUTHENTICATION_RESET

    for _ in range(5):
        guard.record_failure(make_failure(kind))

    assert guard.failures == (kind,)


def test_multiple_failures_accumulate(guard):
    first = LifecycleFailureKind.AUTHENTICATION_RESET
    second = LifecycleFailureKind.PROVIDER_STATE_RESTORE

    guard.record_failure(make_failure(first))
    guard.record_failure(make_failure(second))

    assert guard.failures == (first, second)


def test_nested_failure_quarantines_provider(guard):
    kind = LifecycleFailureKind.PROVIDER_STATE_RESTORE

    original = make_failure(kind)

    wrapper = RuntimeError("Acquisition failed")
    wrapper.__cause__ = original

    guard.record_failure(wrapper)

    assert guard.failures == (kind,)


def test_operation_context_success(guard):
    with guard.operation_context():
        pass

    assert guard.is_healthy


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_operation_context_preserves_primary(
    guard,
    error_type,
):
    original = error_type("Primary failure")

    record_lifecycle_failure(
        original,
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
        "Restoration failed.",
    )

    with (
        pytest.raises(error_type) as exc_info,
        guard.operation_context(),
    ):
        raise original

    assert exc_info.value is original
    assert not guard.is_healthy


def test_quarantined_operation_never_executes(guard):
    guard.record_failure(make_failure(LifecycleFailureKind.AUTHENTICATION_RESET))

    operation = Mock()

    with (
        pytest.raises(FastF1LifecycleError),
        guard.operation_context(),
    ):
        operation()

    operation.assert_not_called()


def test_manager_rejects_quarantined_provider(
    manager,
    guard,
    monkeypatch,
):
    guard.record_failure(make_failure(LifecycleFailureKind.PROVIDER_STATE_RESTORE))

    configure = Mock()

    monkeypatch.setattr(
        manager,
        "_configure_locked",
        configure,
    )

    with (
        pytest.raises(FastF1LifecycleError),
        manager.provider_context(),
    ):
        pass

    configure.assert_not_called()


def test_manager_records_unsafe_failure(
    manager,
    guard,
):
    original = make_failure(LifecycleFailureKind.AUTHENTICATION_RESET)

    with (
        pytest.raises(RuntimeError) as exc_info,
        manager._locked(),
    ):
        raise original

    assert exc_info.value is original
    assert not guard.is_healthy


def test_manager_blocks_subsequent_operation(
    manager,
    guard,
):
    original = make_failure(LifecycleFailureKind.PROVIDER_STATE_RESTORE)

    with (
        pytest.raises(RuntimeError),
        manager._locked(),
    ):
        raise original

    with (
        pytest.raises(FastF1LifecycleError),
        manager._locked(),
    ):
        pass

    assert not guard.is_healthy


def test_ordinary_failure_allows_subsequent_operation(
    manager,
    guard,
):
    with (
        pytest.raises(ValueError),
        manager._locked(),
    ):
        raise ValueError("Ordinary failure")

    with manager._locked():
        pass

    assert guard.is_healthy


def test_independent_health_guards():
    first = ProviderHealthGuard()
    second = ProviderHealthGuard()

    first.record_failure(make_failure(LifecycleFailureKind.AUTHENTICATION_RESET))

    assert not first.is_healthy
    assert second.is_healthy
