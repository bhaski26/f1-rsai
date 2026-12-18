from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_auth import (
    AUTH_METHOD_ENVIRONMENT_VARIABLE,
    FastF1AuthenticationError,
    FastF1AuthenticationManager,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    AuthenticationMethod,
    FastF1AcquisitionConfig,
)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.delenv(
        AUTH_METHOD_ENVIRONMENT_VARIABLE,
        raising=False,
    )


@pytest.fixture
def manager():
    return FastF1AuthenticationManager()


@pytest.fixture
def provider_auth(monkeypatch):
    mock = Mock()

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_auth.fastf1.set_auth_method",
        mock,
    )

    return mock


def test_default_method_without_environment(manager):
    assert manager.resolve_method(AuthenticationMethod.DEFAULT) == AuthenticationMethod.DEFAULT


@pytest.mark.parametrize(
    "method",
    [
        AuthenticationMethod.PASSWORD,
        AuthenticationMethod.BROWSER,
    ],
)
def test_explicit_method(manager, method):
    assert manager.resolve_method(method) == method


@pytest.mark.parametrize(
    "value,expected",
    [
        ("password", AuthenticationMethod.PASSWORD),
        ("browser", AuthenticationMethod.BROWSER),
        ("PASSWORD", AuthenticationMethod.PASSWORD),
        ("BROWSER", AuthenticationMethod.BROWSER),
        (" password ", AuthenticationMethod.PASSWORD),
        (" browser ", AuthenticationMethod.BROWSER),
    ],
)
def test_environment_method(
    manager,
    monkeypatch,
    value,
    expected,
):
    monkeypatch.setenv(
        AUTH_METHOD_ENVIRONMENT_VARIABLE,
        value,
    )

    assert manager.resolve_method(AuthenticationMethod.DEFAULT) == expected


@pytest.mark.parametrize(
    "value",
    ["", "invalid", "default", "token", "none"],
)
def test_invalid_environment_method(
    manager,
    monkeypatch,
    value,
):
    monkeypatch.setenv(
        AUTH_METHOD_ENVIRONMENT_VARIABLE,
        value,
    )

    with pytest.raises(
        FastF1AuthenticationError,
        match="Invalid FASTF1_AUTH_METHOD",
    ):
        manager.resolve_method(
            AuthenticationMethod.DEFAULT,
        )


@pytest.mark.parametrize(
    "value",
    [None, True, "password", 123],
)
def test_invalid_method_type(manager, value):
    with pytest.raises(FastF1AuthenticationError):
        manager.resolve_method(value)


def test_explicit_method_overrides_environment(
    manager,
    monkeypatch,
):
    monkeypatch.setenv(
        AUTH_METHOD_ENVIRONMENT_VARIABLE,
        "browser",
    )

    assert manager.resolve_method(AuthenticationMethod.PASSWORD) == AuthenticationMethod.PASSWORD


def test_explicit_method_overrides_invalid_environment(
    manager,
    monkeypatch,
):
    monkeypatch.setenv(
        AUTH_METHOD_ENVIRONMENT_VARIABLE,
        "invalid",
    )

    assert manager.resolve_method(AuthenticationMethod.BROWSER) == AuthenticationMethod.BROWSER


@pytest.mark.parametrize(
    "method,expected",
    [
        (AuthenticationMethod.DEFAULT, None),
        (AuthenticationMethod.PASSWORD, "password"),
        (AuthenticationMethod.BROWSER, "browser"),
    ],
)
def test_configure_online_authentication(
    manager,
    provider_auth,
    method,
    expected,
):
    config = FastF1AcquisitionConfig(
        authentication_method=method,
    )

    assert manager.configure(config) == method

    provider_auth.assert_called_once_with(expected)


def test_configure_environment_authentication(
    manager,
    provider_auth,
    monkeypatch,
):
    monkeypatch.setenv(
        AUTH_METHOD_ENVIRONMENT_VARIABLE,
        "browser",
    )

    result = manager.configure(
        FastF1AcquisitionConfig(),
    )

    assert result == AuthenticationMethod.BROWSER

    provider_auth.assert_called_once_with("browser")


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.CACHE_ONLY,
        AcquisitionMode.SNAPSHOT_ONLY,
    ],
)
def test_offline_does_not_configure_authentication(
    manager,
    provider_auth,
    monkeypatch,
    mode,
):
    monkeypatch.setenv(
        AUTH_METHOD_ENVIRONMENT_VARIABLE,
        "password",
    )

    config = FastF1AcquisitionConfig(mode=mode)

    assert manager.configure(config) == AuthenticationMethod.DEFAULT

    provider_auth.assert_not_called()


def test_invalid_environment_prevents_provider_call(
    manager,
    provider_auth,
    monkeypatch,
):
    monkeypatch.setenv(
        AUTH_METHOD_ENVIRONMENT_VARIABLE,
        "invalid",
    )

    with pytest.raises(FastF1AuthenticationError):
        manager.configure(
            FastF1AcquisitionConfig(),
        )

    provider_auth.assert_not_called()


def test_provider_configuration_failure(
    manager,
    provider_auth,
):
    original_error = RuntimeError("Simulated provider failure")

    provider_auth.side_effect = original_error

    with pytest.raises(
        FastF1AuthenticationError,
        match="Unable to configure",
    ) as exc_info:
        manager.configure(
            FastF1AcquisitionConfig(),
        )

    assert exc_info.value.__cause__ is original_error


def test_authentication_reset(
    manager,
    provider_auth,
):
    manager.reset()

    provider_auth.assert_called_once_with(None)


def test_authentication_reset_failure(
    manager,
    provider_auth,
):
    original_error = RuntimeError("Simulated reset failure")

    provider_auth.side_effect = original_error

    with pytest.raises(
        FastF1AuthenticationError,
        match="Unable to reset",
    ) as exc_info:
        manager.reset()

    assert exc_info.value.__cause__ is original_error


def test_keyboard_interrupt_is_preserved(
    manager,
    provider_auth,
):
    provider_auth.side_effect = KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        manager.configure(
            FastF1AcquisitionConfig(),
        )
