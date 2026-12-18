from unittest.mock import Mock

import fastf1
import pytest
from fastf1.internals import f1account
from fastf1.internals.f1account.tokens import TokenManager

from f1_rsai.data.clients.fastf1 import FastF1Client
from f1_rsai.data.fastf1_auth_guard import (
    FastF1AuthenticationGuard,
    FastF1WorkerAuthenticationError,
)
from f1_rsai.data.fastf1_cache_worker import (
    acquire_cached_race,
    classify_worker_failure,
)
from f1_rsai.data.ingestion.fastf1_raw import (
    FastF1RawIngestor,
)


@pytest.fixture
def token_manager(tmp_path):
    authenticate = Mock()

    manager = TokenManager(
        auth_func=authenticate,
        path=tmp_path / "token.json",
    )

    return manager, authenticate


@pytest.mark.parametrize(
    "method",
    [
        "get",
        "get_stored",
        "store",
        "clear",
    ],
)
def test_token_operations_blocked(
    token_manager,
    method,
):
    manager, authenticate = token_manager

    guard = FastF1AuthenticationGuard()

    with (
        pytest.raises(FastF1WorkerAuthenticationError),
        guard.isolation_context(),
    ):
        getattr(manager, method)()

    authenticate.assert_not_called()

    assert guard.violation_detected
    assert not guard.active
    assert not manager._token_path.exists()


@pytest.mark.parametrize(
    "method",
    [
        "set_auth_method",
        "get_token",
        "clear_token",
        "_authenticate",
        "default_login",
        "login_browser",
    ],
)
def test_account_operations_blocked(method):
    guard = FastF1AuthenticationGuard()

    with (
        pytest.raises(FastF1WorkerAuthenticationError),
        guard.isolation_context(),
    ):
        getattr(f1account, method)()

    assert guard.violation_detected


@pytest.mark.parametrize(
    "method",
    f1account.AUTH_METHODS,
)
def test_authenticator_mapping_blocked(method):
    guard = FastF1AuthenticationGuard()

    with (
        pytest.raises(FastF1WorkerAuthenticationError),
        guard.isolation_context(),
    ):
        f1account._AUTHENTICATORS[method]()

    assert guard.violation_detected


def test_existing_token_file_preserved(
    token_manager,
):
    manager, authenticate = token_manager

    original = b"existing token storage"

    manager._token_path.write_bytes(original)

    guard = FastF1AuthenticationGuard()

    with (
        pytest.raises(FastF1WorkerAuthenticationError),
        guard.isolation_context(),
    ):
        manager.clear()

    assert manager._token_path.read_bytes() == original

    authenticate.assert_not_called()


def test_suppressed_violation_rejected():
    guard = FastF1AuthenticationGuard()

    with (
        pytest.raises(
            FastF1WorkerAuthenticationError,
            match="attempted authentication",
        ),
        guard.isolation_context(),
        pytest.raises(FastF1WorkerAuthenticationError),
    ):
        fastf1.set_auth_method(None)

    assert guard.violation_detected


def test_guard_instances_cannot_overlap():
    first = FastF1AuthenticationGuard()
    second = FastF1AuthenticationGuard()

    with first.isolation_context():
        with pytest.raises(FastF1WorkerAuthenticationError), second.isolation_context():
            pytest.fail("Overlapping authentication guards")

        assert first.active
        assert not second.active

    with second.isolation_context():
        assert second.active


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_authentication_functions_restored(error_type):
    original = fastf1.set_auth_method
    original_get = TokenManager.get

    authenticators = dict(f1account._AUTHENTICATORS)

    guard = FastF1AuthenticationGuard()

    with pytest.raises(error_type), guard.isolation_context():
        raise error_type("Original failure")

    assert fastf1.set_auth_method is original
    assert TokenManager.get is original_get

    assert f1account._AUTHENTICATORS == authenticators

    assert not guard.active


def test_guard_reusable_after_violation():
    guard = FastF1AuthenticationGuard()

    with (
        pytest.raises(FastF1WorkerAuthenticationError),
        guard.isolation_context(),
    ):
        f1account.get_token()

    assert guard.violation_detected

    with guard.isolation_context():
        assert not guard.violation_detected


def test_authentication_failure_classification():
    error = FastF1WorkerAuthenticationError("Authentication prohibited")

    assert classify_worker_failure(error) == "authentication"


@pytest.mark.parametrize(
    "suppressed",
    [False, True],
)
def test_worker_rejects_implicit_authentication(
    tmp_path,
    monkeypatch,
    suppressed,
):
    cache = tmp_path / "cache"
    cache.mkdir()

    output = tmp_path / "output"

    persistence = Mock()

    def acquire(*args):
        try:
            f1account.token_manager.get()

        except FastF1WorkerAuthenticationError:
            if suppressed:
                return Mock()

            raise

        pytest.fail("Authentication was not blocked")

    monkeypatch.setattr(
        FastF1Client,
        "_acquire_once",
        acquire,
    )

    monkeypatch.setattr(
        FastF1RawIngestor,
        "save",
        persistence,
    )

    with pytest.raises(FastF1WorkerAuthenticationError):
        acquire_cached_race(
            2024,
            4,
            cache,
            output,
        )

    persistence.assert_not_called()

    assert not output.exists()
