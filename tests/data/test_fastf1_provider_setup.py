from unittest.mock import Mock, call

import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_config import (
    AuthenticationMethod,
    FastF1AcquisitionConfig,
)


@pytest.fixture
def provider_calls(monkeypatch):
    monkeypatch.delenv(
        "FASTF1_AUTH_METHOD",
        raising=False,
    )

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
        "fastf1.set_auth_method",
        calls.set_auth_method,
    )

    return calls


@pytest.fixture
def request_data():
    return FastF1SessionRequest(2024, 4)


@pytest.mark.parametrize(
    "method,provider_method",
    [
        (AuthenticationMethod.DEFAULT, None),
        (AuthenticationMethod.PASSWORD, "password"),
        (AuthenticationMethod.BROWSER, "browser"),
    ],
)
def test_provider_configuration_order(
    tmp_path,
    monkeypatch,
    provider_calls,
    request_data,
    method,
    provider_method,
):
    config = FastF1AcquisitionConfig(
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
        authentication_method=method,
    )

    client = FastF1Client(config=config)

    result = object()

    provider_calls.fetch.return_value = result

    monkeypatch.setattr(
        client,
        "_fetch_race",
        provider_calls.fetch,
    )

    assert client.fetch_race(request_data) is result

    assert provider_calls.mock_calls == [
        call.configure(
            cache_dir=str(config.cache_dir),
            force_renew=False,
            ignore_version=False,
            use_requests_cache=True,
        ),
        call.set_enabled(),
        call.offline_mode(False),
        call.set_auth_method(provider_method),
        call.fetch(request_data),
        call.set_auth_method(None),
    ]


def test_authentication_reset_after_failure(
    tmp_path,
    monkeypatch,
    provider_calls,
    request_data,
):
    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            authentication_method=AuthenticationMethod.BROWSER,
        )
    )

    original = RuntimeError("Provider failure")

    provider_calls.fetch.side_effect = original

    monkeypatch.setattr(
        client,
        "_fetch_race",
        provider_calls.fetch,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.__cause__ is original

    assert provider_calls.set_auth_method.call_args_list == [
        call("browser"),
        call(None),
    ]


def test_authentication_reset_after_interrupt(
    tmp_path,
    monkeypatch,
    provider_calls,
    request_data,
):
    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            authentication_method=AuthenticationMethod.PASSWORD,
        )
    )

    provider_calls.fetch.side_effect = KeyboardInterrupt

    monkeypatch.setattr(
        client,
        "_fetch_race",
        provider_calls.fetch,
    )

    with pytest.raises(KeyboardInterrupt):
        client.fetch_race(request_data)

    assert provider_calls.set_auth_method.call_args_list == [
        call("password"),
        call(None),
    ]


def test_cache_configuration_failure_prevents_fetch(
    tmp_path,
    monkeypatch,
    provider_calls,
    request_data,
):
    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )

    provider_calls.configure.side_effect = RuntimeError("Cache configuration failed")

    monkeypatch.setattr(
        client,
        "_fetch_race",
        provider_calls.fetch,
    )

    with pytest.raises(FastF1ClientError):
        client.fetch_race(request_data)

    provider_calls.fetch.assert_not_called()
    provider_calls.set_auth_method.assert_not_called()
