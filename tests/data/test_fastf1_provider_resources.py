from unittest.mock import Mock

import fastf1
import pytest

from f1_rsai.data.fastf1_cache import (
    FastF1CacheError,
    FastF1CacheManager,
)
from f1_rsai.data.fastf1_config import (
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_provider_state import (
    PROVIDER_STATE_ATTRIBUTES,
    PROVIDER_STATE_FAILURE_NOTE,
    FastF1ProviderStateError,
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


def assert_restored(snapshot):
    for name, value in snapshot.attributes:
        assert getattr(fastf1.Cache, name) is value


def assert_backend_closed(session):
    assert session.cache.responses._connection is None
    assert session.cache.redirects._connection is None


def test_real_provider_state_restored(manager):
    snapshot = ProviderStateSnapshot.capture()

    with manager.provider_context():
        assert fastf1.Cache._CACHE_DIR == str(manager.cache_dir)

        assert fastf1.Cache._requests_session_cached is not None

    assert_restored(snapshot)


def test_real_provider_backend_closed(manager):
    with manager.provider_context():
        session = fastf1.Cache._requests_session_cached

        assert session.settings.autoclose

        assert len(session.cache.responses) == 0
        assert len(session.cache.redirects) == 0

    assert_backend_closed(session)


def test_real_provider_repeated_acquisitions(manager):
    snapshot = ProviderStateSnapshot.capture()

    sessions = []

    for _ in range(5):
        with manager.provider_context():
            session = fastf1.Cache._requests_session_cached

            assert len(session.cache.responses) == 0

            sessions.append(session)

        assert_backend_closed(session)
        assert_restored(snapshot)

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
def test_real_provider_cleanup_after_failure(
    manager,
    error_type,
):
    snapshot = ProviderStateSnapshot.capture()

    original = error_type("Acquisition failed")

    with (
        pytest.raises(error_type) as exc_info,
        manager.provider_context(),
    ):
        session = fastf1.Cache._requests_session_cached

        assert len(session.cache.responses) == 0

        raise original

    assert exc_info.value is original

    assert_backend_closed(session)
    assert_restored(snapshot)


def test_real_provider_preserves_existing_session(
    manager,
    tmp_path,
    monkeypatch,
):
    for name in PROVIDER_STATE_ATTRIBUTES:
        monkeypatch.setattr(
            fastf1.Cache,
            name,
            getattr(fastf1.Cache, name),
        )

    external_directory = tmp_path / "external"

    external_directory.mkdir()

    fastf1.Cache.configure(
        cache_dir=str(external_directory),
    )

    external = fastf1.Cache._requests_session_cached

    snapshot = ProviderStateSnapshot.capture()

    try:
        assert len(external.cache.responses) == 0

        with manager.provider_context():
            owned = fastf1.Cache._requests_session_cached

            assert owned is not external

            assert len(owned.cache.responses) == 0

        assert_backend_closed(owned)
        assert_restored(snapshot)

        assert external.cache.responses._connection is not None

        assert len(external.cache.responses) == 0

    finally:
        external.close()


def test_real_provider_without_http_cache(
    manager,
):
    snapshot = ProviderStateSnapshot.capture()

    uncached_manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=manager.cache_dir,
            raw_dir=manager.config.raw_dir,
            use_requests_cache=False,
        )
    )

    with uncached_manager.provider_context():
        assert fastf1.Cache._requests_session_cached is None

    assert_restored(snapshot)


def test_configuration_failure_closes_new_session(
    manager,
    monkeypatch,
):
    snapshot = ProviderStateSnapshot.capture()

    original_configure = fastf1.Cache.configure

    sessions = []

    original_error = RuntimeError("Configuration interrupted")

    def configure_then_fail(**kwargs):
        original_configure(**kwargs)

        session = fastf1.Cache._requests_session_cached

        sessions.append(session)

        raise original_error

    monkeypatch.setattr(
        fastf1.Cache,
        "configure",
        configure_then_fail,
    )

    with (
        pytest.raises(FastF1CacheError) as exc_info,
        manager.provider_context(),
    ):
        pytest.fail("Provider context must not be entered.")

    assert exc_info.value.__cause__ is original_error

    assert len(sessions) == 1

    assert_backend_closed(sessions[0])
    assert_restored(snapshot)


def test_enable_failure_closes_new_session(
    manager,
    monkeypatch,
):
    snapshot = ProviderStateSnapshot.capture()

    sessions = []

    def fail():
        sessions.append(fastf1.Cache._requests_session_cached)

        raise RuntimeError("Enable failed")

    monkeypatch.setattr(
        fastf1.Cache,
        "set_enabled",
        fail,
    )

    with (
        pytest.raises(FastF1CacheError),
        manager.provider_context(),
    ):
        pytest.fail("Provider context must not be entered.")

    assert len(sessions) == 1

    assert_backend_closed(sessions[0])
    assert_restored(snapshot)


def test_offline_configuration_failure_closes_session(
    manager,
    monkeypatch,
):
    snapshot = ProviderStateSnapshot.capture()

    sessions = []

    def fail(enabled):
        sessions.append(fastf1.Cache._requests_session_cached)

        raise RuntimeError("Offline configuration failed")

    monkeypatch.setattr(
        fastf1.Cache,
        "offline_mode",
        fail,
    )

    with (
        pytest.raises(FastF1CacheError),
        manager.provider_context(),
    ):
        pytest.fail("Provider context must not be entered.")

    assert len(sessions) == 1

    assert_backend_closed(sessions[0])
    assert_restored(snapshot)


def test_cleanup_failure_preserves_primary_exception(
    manager,
    monkeypatch,
):
    snapshot = ProviderStateSnapshot.capture()

    session = Mock()

    session.close.side_effect = RuntimeError("Resource cleanup failed")

    def configure(**kwargs):
        fastf1.Cache._requests_session_cached = session

    monkeypatch.setattr(
        fastf1.Cache,
        "configure",
        configure,
    )

    original = ValueError("Acquisition failed")

    with (
        pytest.raises(ValueError) as exc_info,
        manager.provider_context(),
    ):
        raise original

    assert exc_info.value is original

    assert PROVIDER_STATE_FAILURE_NOTE in original.__notes__

    session.close.assert_called_once_with()

    assert_restored(snapshot)


def test_cleanup_failure_after_success_is_reported(
    manager,
    monkeypatch,
):
    snapshot = ProviderStateSnapshot.capture()

    session = Mock()

    session.close.side_effect = RuntimeError("Resource cleanup failed")

    def configure(**kwargs):
        fastf1.Cache._requests_session_cached = session

    monkeypatch.setattr(
        fastf1.Cache,
        "configure",
        configure,
    )

    with (
        pytest.raises(FastF1ProviderStateError),
        manager.provider_context(),
    ):
        pass

    session.close.assert_called_once_with()

    assert_restored(snapshot)


def test_lock_released_after_resource_cleanup_failure(
    manager,
    monkeypatch,
):
    session = Mock()

    session.close.side_effect = RuntimeError("Resource cleanup failed")

    def configure(**kwargs):
        fastf1.Cache._requests_session_cached = session

    with monkeypatch.context() as patch:
        patch.setattr(
            fastf1.Cache,
            "configure",
            configure,
        )

        with (
            pytest.raises(FastF1ProviderStateError),
            manager.provider_context(),
        ):
            pass

    with manager.provider_context():
        recovered = fastf1.Cache._requests_session_cached

        assert recovered is not session

    assert_backend_closed(recovered)
