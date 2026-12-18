from unittest.mock import Mock

import fastf1
import pytest

from f1_rsai.data.fastf1_cache import FastF1CacheManager
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_lifecycle import (
    LifecycleFailureKind,
    collect_lifecycle_failures,
)
from f1_rsai.data.fastf1_provider_state import (
    FastF1ProviderStateError,
    FastF1ProviderStateManager,
    ProviderStateSnapshot,
)


@pytest.fixture
def manager(tmp_path):
    return FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )


def test_real_uncached_session_isolated(manager):
    original = fastf1.Cache._requests_session

    with manager.provider_context():
        isolated = fastf1.Cache._requests_session

        assert isolated is not original
        assert type(isolated) is type(original)

    assert fastf1.Cache._requests_session is original


def test_rate_limit_history_preserved(manager):
    original = fastf1.Cache._requests_session

    with manager.provider_context():
        isolated = fastf1.Cache._requests_session

        assert isolated._RATE_LIMITS is original._RATE_LIMITS


def test_session_headers_isolated(manager):
    original = fastf1.Cache._requests_session

    original_headers = dict(original.headers)

    with manager.provider_context():
        isolated = fastf1.Cache._requests_session

        isolated.headers["X-F1-RSAI-Test"] = "isolated"

        assert dict(original.headers) == original_headers

    assert dict(original.headers) == original_headers


def test_session_cookies_isolated(manager):
    original = fastf1.Cache._requests_session

    original_cookies = original.cookies.get_dict()

    with manager.provider_context():
        isolated = fastf1.Cache._requests_session

        isolated.cookies.set(
            "f1_rsai_test",
            "isolated",
        )

        assert original.cookies.get_dict() == original_cookies

    assert original.cookies.get_dict() == original_cookies


def test_uncached_session_closed(manager, monkeypatch):
    with manager.provider_context():
        isolated = fastf1.Cache._requests_session

        close = Mock(wraps=isolated.close)

        monkeypatch.setattr(
            isolated,
            "close",
            close,
        )

    close.assert_called_once_with()


def test_original_session_not_closed(manager, monkeypatch):
    original = fastf1.Cache._requests_session

    close = Mock()

    monkeypatch.setattr(
        original,
        "close",
        close,
    )

    with manager.provider_context():
        pass

    close.assert_not_called()


def test_distinct_sessions_across_acquisitions(manager):
    sessions = []

    for _ in range(5):
        with manager.provider_context():
            sessions.append(fastf1.Cache._requests_session)

    assert len({id(session) for session in sessions}) == 5


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_session_restored_after_failure(
    manager,
    error_type,
):
    original = fastf1.Cache._requests_session

    with (
        pytest.raises(error_type),
        manager.provider_context(),
    ):
        assert fastf1.Cache._requests_session is not original

        raise error_type("Acquisition failed")

    assert fastf1.Cache._requests_session is original


def test_intermediate_sessions_closed():
    state = FastF1ProviderStateManager()

    first = Mock()
    second = Mock()
    third = Mock()

    with state.provider_state_context():
        fastf1.Cache._requests_session_cached = first
        state.observe_sessions()

        fastf1.Cache._requests_session_cached = second
        state.observe_sessions()

        fastf1.Cache._requests_session_cached = third

    first.close.assert_called_once_with()
    second.close.assert_called_once_with()
    third.close.assert_called_once_with()


def test_observed_session_closed_only_once():
    state = FastF1ProviderStateManager()

    session = Mock()

    with state.provider_state_context():
        fastf1.Cache._requests_session_cached = session

        for _ in range(5):
            state.observe_sessions()

        fastf1.Cache._requests_session = session

    session.close.assert_called_once_with()


def test_intermediate_session_closed_after_failure():
    state = FastF1ProviderStateManager()

    session = Mock()

    with (
        pytest.raises(ValueError),
        state.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = session

        state.observe_sessions()

        fastf1.Cache._requests_session_cached = None

        raise ValueError("Acquisition failed")

    session.close.assert_called_once_with()


def test_cleanup_failure_has_structured_diagnostics():
    state = FastF1ProviderStateManager()

    session = Mock()
    session.close.side_effect = RuntimeError("Closure failed")

    with (
        pytest.raises(FastF1ProviderStateError) as exc_info,
        state.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = session

    assert collect_lifecycle_failures(exc_info.value) == (
        LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP,
    )


def test_primary_failure_has_structured_diagnostics():
    state = FastF1ProviderStateManager()

    session = Mock()
    session.close.side_effect = RuntimeError("Closure failed")

    original = ValueError("Acquisition failed")

    with (
        pytest.raises(ValueError) as exc_info,
        state.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = session

        raise original

    assert exc_info.value is original

    assert collect_lifecycle_failures(original) == (LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP,)


def test_restoration_failure_has_structured_diagnostics(
    monkeypatch,
):
    state = FastF1ProviderStateManager()

    original_restore = ProviderStateSnapshot.restore

    def failing_restore(snapshot):
        original_restore(snapshot)

        raise RuntimeError("Restoration failed")

    monkeypatch.setattr(
        ProviderStateSnapshot,
        "restore",
        failing_restore,
    )

    with (
        pytest.raises(FastF1ProviderStateError) as exc_info,
        state.provider_state_context(),
    ):
        pass

    assert collect_lifecycle_failures(exc_info.value) == (
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
    )


def test_observation_requires_active_context():
    state = FastF1ProviderStateManager()

    with pytest.raises(FastF1ProviderStateError):
        state.observe_sessions()


def test_isolation_requires_active_context():
    state = FastF1ProviderStateManager()

    with pytest.raises(FastF1ProviderStateError):
        state.isolate_uncached_session()


def test_nested_context_rejected():
    state = FastF1ProviderStateManager()

    with (
        state.provider_state_context(),
        pytest.raises(FastF1ProviderStateError),
        state.provider_state_context(),
    ):
        pass


def test_state_manager_reusable():
    state = FastF1ProviderStateManager()

    for _ in range(3):
        with state.provider_state_context():
            state.observe_sessions()
