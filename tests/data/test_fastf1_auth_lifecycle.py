from unittest.mock import Mock, call

import pytest
import requests

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_auth import (
    AUTHENTICATION_RESET_FAILURE_NOTE,
    FastF1AuthenticationError,
    FastF1AuthenticationManager,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    AuthenticationMethod,
    FastF1AcquisitionConfig,
    FastF1RetryConfig,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
)


@pytest.fixture
def config(tmp_path):
    return FastF1AcquisitionConfig(
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
        authentication_method=AuthenticationMethod.BROWSER,
    )


@pytest.fixture
def authentication():
    return FastF1AuthenticationManager()


@pytest.fixture
def provider_auth(monkeypatch):
    monkeypatch.delenv(
        "FASTF1_AUTH_METHOD",
        raising=False,
    )

    provider = Mock()

    monkeypatch.setattr(
        "fastf1.set_auth_method",
        provider,
    )

    return provider


@pytest.fixture
def client(config, monkeypatch, provider_auth):
    monkeypatch.setattr(
        "fastf1.Cache.configure",
        Mock(),
    )

    monkeypatch.setattr(
        "fastf1.Cache.set_enabled",
        Mock(),
    )

    monkeypatch.setattr(
        "fastf1.Cache.offline_mode",
        Mock(),
    )

    return FastF1Client(config=config)


@pytest.fixture
def request_data():
    return FastF1SessionRequest(2024, 4)


def test_authentication_context_success(
    authentication,
    config,
    provider_auth,
):
    with authentication.authentication_context(config) as method:
        assert method == AuthenticationMethod.BROWSER

        assert provider_auth.call_args_list == [
            call("browser"),
        ]

    assert provider_auth.call_args_list == [
        call("browser"),
        call(None),
    ]


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.CACHE_ONLY,
        AcquisitionMode.SNAPSHOT_ONLY,
    ],
)
def test_offline_context_does_not_modify_authentication(
    tmp_path,
    authentication,
    provider_auth,
    mode,
):
    config = FastF1AcquisitionConfig(
        mode=mode,
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
    )

    with authentication.authentication_context(config) as method:
        assert method == AuthenticationMethod.DEFAULT

    provider_auth.assert_not_called()


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_context_preserves_primary_failure(
    authentication,
    config,
    provider_auth,
    error_type,
):
    original = error_type("Primary failure")

    with pytest.raises(error_type) as exc_info, authentication.authentication_context(config):
        raise original

    assert exc_info.value is original

    assert provider_auth.call_args_list == [
        call("browser"),
        call(None),
    ]


def test_configuration_failure_attempts_reset(
    authentication,
    config,
    provider_auth,
):
    original = RuntimeError("Configuration failed")

    provider_auth.side_effect = [
        original,
        None,
    ]

    with (
        pytest.raises(FastF1AuthenticationError) as exc_info,
        authentication.authentication_context(config),
    ):
        pytest.fail("Context must not be entered.")

    assert exc_info.value.__cause__ is original

    assert provider_auth.call_args_list == [
        call("browser"),
        call(None),
    ]


def test_reset_failure_after_success_is_reported(
    authentication,
    config,
    provider_auth,
):
    reset_error = RuntimeError("Reset failed")

    provider_auth.side_effect = [
        None,
        reset_error,
    ]

    with (
        pytest.raises(
            FastF1AuthenticationError,
            match="Unable to reset",
        ) as exc_info,
        authentication.authentication_context(config),
    ):
        pass

    assert exc_info.value.__cause__ is reset_error


@pytest.mark.parametrize(
    "primary_type",
    [
        RuntimeError,
        ValueError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
@pytest.mark.parametrize(
    "reset_type",
    [
        RuntimeError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_reset_failure_does_not_mask_primary_failure(
    authentication,
    config,
    provider_auth,
    primary_type,
    reset_type,
):
    original = primary_type("Primary failure")

    provider_auth.side_effect = [
        None,
        reset_type("Secondary failure"),
    ]

    with pytest.raises(primary_type) as exc_info, authentication.authentication_context(config):
        raise original

    assert exc_info.value is original

    assert AUTHENTICATION_RESET_FAILURE_NOTE in original.__notes__


def test_configuration_and_reset_both_fail(
    authentication,
    config,
    provider_auth,
):
    original = RuntimeError("Configuration failed")

    provider_auth.side_effect = [
        original,
        RuntimeError("Reset failed"),
    ]

    with (
        pytest.raises(FastF1AuthenticationError) as exc_info,
        authentication.authentication_context(config),
    ):
        pytest.fail("Context must not be entered.")

    assert exc_info.value.__cause__ is original

    assert AUTHENTICATION_RESET_FAILURE_NOTE in exc_info.value.__notes__


def test_reset_failure_note_excludes_sensitive_details(
    authentication,
    config,
    provider_auth,
):
    original = RuntimeError("Primary failure")

    provider_auth.side_effect = [
        None,
        RuntimeError("sensitive-authentication-value"),
    ]

    with pytest.raises(RuntimeError), authentication.authentication_context(config):
        raise original

    notes = " ".join(original.__notes__)

    assert "sensitive-authentication-value" not in notes

    assert AUTHENTICATION_RESET_FAILURE_NOTE in notes


@pytest.mark.parametrize(
    "error_type,expected_kind",
    [
        (
            requests.exceptions.ConnectionError,
            AcquisitionFailureKind.NETWORK,
        ),
        (
            requests.exceptions.Timeout,
            AcquisitionFailureKind.TIMEOUT,
        ),
    ],
)
def test_client_does_not_retry_after_reset_failure(
    client,
    request_data,
    provider_auth,
    monkeypatch,
    error_type,
    expected_kind,
):
    original = error_type("Transient failure")

    fetch = Mock(side_effect=original)
    sleeper = Mock()

    monkeypatch.setattr(
        client,
        "_fetch_race",
        fetch,
    )

    monkeypatch.setattr(
        "f1_rsai.data.clients.fastf1.sleep",
        sleeper,
    )

    provider_auth.side_effect = [
        None,
        RuntimeError("Reset failed"),
    ]

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    error = exc_info.value

    assert error.__cause__ is original
    assert error.kind == expected_kind
    assert error.attempts == 1
    assert not error.retryable

    assert AUTHENTICATION_RESET_FAILURE_NOTE in error.__notes__

    fetch.assert_called_once_with(request_data)
    sleeper.assert_not_called()


def test_client_reset_failure_after_success(
    client,
    request_data,
    provider_auth,
    monkeypatch,
):
    fetch = Mock(return_value=object())

    monkeypatch.setattr(
        client,
        "_fetch_race",
        fetch,
    )

    provider_auth.side_effect = [
        None,
        RuntimeError("Reset failed"),
    ]

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.AUTHENTICATION

    assert exc_info.value.attempts == 1
    assert not exc_info.value.retryable

    fetch.assert_called_once_with(request_data)


def test_client_configuration_failure_prevents_fetch(
    client,
    request_data,
    provider_auth,
    monkeypatch,
):
    fetch = Mock()

    monkeypatch.setattr(
        client,
        "_fetch_race",
        fetch,
    )

    provider_auth.side_effect = [
        RuntimeError("Configuration failed"),
        None,
    ]

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.AUTHENTICATION

    assert exc_info.value.attempts == 1
    assert not exc_info.value.retryable

    fetch.assert_not_called()


@pytest.mark.parametrize(
    "error_type,expected_kind,expected_retryable",
    [
        (
            requests.exceptions.ConnectionError,
            AcquisitionFailureKind.NETWORK,
            True,
        ),
        (
            requests.exceptions.Timeout,
            AcquisitionFailureKind.TIMEOUT,
            True,
        ),
        (
            OSError,
            AcquisitionFailureKind.STORAGE,
            False,
        ),
    ],
)
def test_unknown_client_error_is_reclassified(
    tmp_path,
    request_data,
    monkeypatch,
    error_type,
    expected_kind,
    expected_retryable,
):
    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            retry=FastF1RetryConfig(max_attempts=1),
        )
    )

    original = FastF1ClientError("Wrapped failure")

    original.__cause__ = error_type("Underlying failure")

    acquire = Mock(side_effect=original)

    monkeypatch.setattr(
        client,
        "_acquire_once",
        acquire,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value is original
    assert original.kind == expected_kind
    assert original.retryable is expected_retryable
    assert original.attempts == 1


def test_client_preserves_interrupt_when_reset_fails(
    client,
    request_data,
    provider_auth,
    monkeypatch,
):
    original = KeyboardInterrupt()

    monkeypatch.setattr(
        client,
        "_fetch_race",
        Mock(side_effect=original),
    )

    provider_auth.side_effect = [
        None,
        RuntimeError("Reset failed"),
    ]

    with pytest.raises(KeyboardInterrupt) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value is original

    assert AUTHENTICATION_RESET_FAILURE_NOTE in original.__notes__


def test_subsequent_acquisition_after_successful_reset(
    client,
    request_data,
    provider_auth,
    monkeypatch,
):
    result = object()

    fetch = Mock(
        side_effect=[
            ValueError("First acquisition failed"),
            result,
        ]
    )

    monkeypatch.setattr(
        client,
        "_fetch_race",
        fetch,
    )

    with pytest.raises(FastF1ClientError):
        client.fetch_race(request_data)

    assert client.fetch_race(request_data) is result

    assert provider_auth.call_args_list == [
        call("browser"),
        call(None),
        call("browser"),
        call(None),
    ]
