from unittest.mock import Mock

import fastf1
import pytest

from f1_rsai.data.fastf1_provider_state import (
    PROVIDER_STATE_ATTRIBUTES,
    PROVIDER_STATE_FAILURE_NOTE,
    SUPPORTED_PROVIDER_VERSION,
    FastF1ProviderStateError,
    FastF1ProviderStateManager,
    ProviderStateSnapshot,
)


@pytest.fixture
def provider(monkeypatch):
    cached = Mock()
    uncached = Mock()

    original = {
        "_CACHE_DIR": "original-cache",
        "_FORCE_RENEW": True,
        "_IGNORE_VERSION": True,
        "_requests_session_cached": cached,
        "_requests_session": uncached,
        "_http_tmp_disabled": True,
        "_func_tmp_disabled": True,
        "_no_cached_warned": True,
    }

    for name, value in original.items():
        monkeypatch.setattr(
            fastf1.Cache,
            name,
            value,
        )

    return original


@pytest.fixture
def manager():
    return FastF1ProviderStateManager()


def assert_original_state(provider):
    for name, value in provider.items():
        assert getattr(fastf1.Cache, name) is value


def test_supported_provider_version():
    assert fastf1.__version__ == SUPPORTED_PROVIDER_VERSION


def test_capture_complete_state(provider):
    snapshot = ProviderStateSnapshot.capture()

    assert dict(snapshot.attributes) == provider

    assert tuple(name for name, _ in snapshot.attributes) == PROVIDER_STATE_ATTRIBUTES


def test_capture_original_sessions(provider):
    snapshot = ProviderStateSnapshot.capture()

    assert snapshot.original_sessions() == (
        provider["_requests_session_cached"],
        provider["_requests_session"],
    )


def test_unsupported_version_rejected(monkeypatch):
    monkeypatch.setattr(
        fastf1,
        "__version__",
        "99.0.0",
    )

    with pytest.raises(
        FastF1ProviderStateError,
        match="Unsupported FastF1 version",
    ):
        ProviderStateSnapshot.capture()


@pytest.mark.parametrize(
    "attribute",
    PROVIDER_STATE_ATTRIBUTES,
)
def test_missing_attribute_rejected(
    provider,
    monkeypatch,
    attribute,
):
    monkeypatch.delattr(
        fastf1.Cache,
        attribute,
    )

    with pytest.raises(
        FastF1ProviderStateError,
        match="attributes are unavailable",
    ):
        ProviderStateSnapshot.capture()


def test_snapshot_restores_all_attributes(provider):
    snapshot = ProviderStateSnapshot.capture()

    for name in PROVIDER_STATE_ATTRIBUTES:
        setattr(
            fastf1.Cache,
            name,
            None,
        )

    snapshot.restore()

    assert_original_state(provider)


def test_context_restores_provider_configuration(
    provider,
    manager,
):
    with manager.provider_state_context():
        fastf1.Cache._CACHE_DIR = "new-cache"
        fastf1.Cache._FORCE_RENEW = False
        fastf1.Cache._IGNORE_VERSION = False
        fastf1.Cache._http_tmp_disabled = False
        fastf1.Cache._func_tmp_disabled = False
        fastf1.Cache._no_cached_warned = False

    assert_original_state(provider)


def test_original_sessions_are_not_closed(
    provider,
    manager,
):
    with manager.provider_state_context():
        pass

    provider["_requests_session_cached"].close.assert_not_called()

    provider["_requests_session"].close.assert_not_called()


def test_new_cached_session_is_closed(
    provider,
    manager,
):
    session = Mock()

    with manager.provider_state_context():
        fastf1.Cache._requests_session_cached = session

    session.close.assert_called_once_with()

    provider["_requests_session_cached"].close.assert_not_called()

    assert_original_state(provider)


def test_new_uncached_session_is_closed(
    provider,
    manager,
):
    session = Mock()

    with manager.provider_state_context():
        fastf1.Cache._requests_session = session

    session.close.assert_called_once_with()

    assert_original_state(provider)


def test_both_new_sessions_are_closed(
    provider,
    manager,
):
    cached = Mock()
    uncached = Mock()

    with manager.provider_state_context():
        fastf1.Cache._requests_session_cached = cached
        fastf1.Cache._requests_session = uncached

    cached.close.assert_called_once_with()
    uncached.close.assert_called_once_with()

    assert_original_state(provider)


def test_duplicate_session_closed_only_once(
    provider,
    manager,
):
    session = Mock()

    with manager.provider_state_context():
        fastf1.Cache._requests_session_cached = session
        fastf1.Cache._requests_session = session

    session.close.assert_called_once_with()

    assert_original_state(provider)


def test_swapped_original_sessions_are_preserved(
    provider,
    manager,
):
    cached = provider["_requests_session_cached"]
    uncached = provider["_requests_session"]

    with manager.provider_state_context():
        fastf1.Cache._requests_session_cached = uncached
        fastf1.Cache._requests_session = cached

    cached.close.assert_not_called()
    uncached.close.assert_not_called()

    assert_original_state(provider)


def test_disabling_cache_preserves_original_session(
    provider,
    manager,
):
    with manager.provider_state_context():
        fastf1.Cache._requests_session_cached = None

    provider["_requests_session_cached"].close.assert_not_called()

    assert_original_state(provider)


def test_new_session_without_original(
    provider,
    manager,
):
    fastf1.Cache._requests_session_cached = None

    session = Mock()

    with manager.provider_state_context():
        fastf1.Cache._requests_session_cached = session

    session.close.assert_called_once_with()

    assert fastf1.Cache._requests_session_cached is None


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_cleanup_after_primary_failure(
    provider,
    manager,
    error_type,
):
    session = Mock()
    original = error_type("Primary failure")

    with (
        pytest.raises(error_type) as exc_info,
        manager.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = session

        raise original

    assert exc_info.value is original

    session.close.assert_called_once_with()

    assert_original_state(provider)


def test_close_failure_restores_state(
    provider,
    manager,
):
    session = Mock()

    original = RuntimeError("Close failed")

    session.close.side_effect = original

    with (
        pytest.raises(
            FastF1ProviderStateError,
            match="Unable to release",
        ) as exc_info,
        manager.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = session

    assert exc_info.value.__cause__ is original

    assert_original_state(provider)


def test_other_sessions_closed_after_close_failure(
    provider,
    manager,
):
    cached = Mock()
    uncached = Mock()

    cached.close.side_effect = RuntimeError("Close failed")

    with (
        pytest.raises(FastF1ProviderStateError),
        manager.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = cached
        fastf1.Cache._requests_session = uncached

    cached.close.assert_called_once_with()
    uncached.close.assert_called_once_with()

    assert_original_state(provider)


@pytest.mark.parametrize(
    "primary_type",
    [
        RuntimeError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
@pytest.mark.parametrize(
    "cleanup_type",
    [
        RuntimeError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_cleanup_failure_preserves_primary_error(
    provider,
    manager,
    primary_type,
    cleanup_type,
):
    original = primary_type("Primary failure")

    session = Mock()

    session.close.side_effect = cleanup_type("Secondary failure")

    with (
        pytest.raises(primary_type) as exc_info,
        manager.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = session

        raise original

    assert exc_info.value is original

    assert PROVIDER_STATE_FAILURE_NOTE in original.__notes__

    assert_original_state(provider)


@pytest.mark.parametrize(
    "error_type",
    [
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_cleanup_interrupt_without_primary_failure(
    provider,
    manager,
    error_type,
):
    session = Mock()

    original = error_type("Cleanup interrupted")

    session.close.side_effect = original

    with (
        pytest.raises(error_type) as exc_info,
        manager.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = session

    assert exc_info.value is original

    assert_original_state(provider)


def test_cleanup_note_excludes_sensitive_details(
    provider,
    manager,
):
    original = RuntimeError("Primary failure")

    session = Mock()

    session.close.side_effect = RuntimeError("sensitive-provider-value")

    with (
        pytest.raises(RuntimeError),
        manager.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = session

        raise original

    notes = " ".join(original.__notes__)

    assert PROVIDER_STATE_FAILURE_NOTE in notes

    assert "sensitive-provider-value" not in notes

    assert_original_state(provider)


def test_repeated_contexts_close_distinct_sessions(
    provider,
    manager,
):
    first = Mock()
    second = Mock()

    with manager.provider_state_context():
        fastf1.Cache._requests_session_cached = first

    assert_original_state(provider)

    with manager.provider_state_context():
        fastf1.Cache._requests_session_cached = second

    first.close.assert_called_once_with()
    second.close.assert_called_once_with()

    assert_original_state(provider)


def test_session_without_close_is_rejected(
    provider,
    manager,
):
    with (
        pytest.raises(FastF1ProviderStateError),
        manager.provider_state_context(),
    ):
        fastf1.Cache._requests_session_cached = object()

    assert_original_state(provider)
