from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    AuthenticationMethod,
    FastF1AcquisitionConfig,
    FastF1ConfigurationError,
    FastF1RetryConfig,
)


def test_default_retry_configuration():
    config = FastF1RetryConfig()

    assert config.max_attempts == 3
    assert config.initial_delay_seconds == 1.0
    assert config.backoff_multiplier == 2.0
    assert config.maximum_delay_seconds == 30.0


@pytest.mark.parametrize(
    "value",
    [0, -1, 11, 1.5, True, False, "3", None],
)
def test_invalid_maximum_attempts(value):
    with pytest.raises(FastF1ConfigurationError):
        FastF1RetryConfig(max_attempts=value)


@pytest.mark.parametrize(
    "field",
    [
        "initial_delay_seconds",
        "backoff_multiplier",
        "maximum_delay_seconds",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "2",
        None,
    ],
)
def test_invalid_retry_numeric_values(field, value):
    with pytest.raises(FastF1ConfigurationError):
        FastF1RetryConfig(**{field: value})


@pytest.mark.parametrize("value", [0, -1, -0.5])
def test_nonpositive_initial_delay(value):
    with pytest.raises(FastF1ConfigurationError):
        FastF1RetryConfig(initial_delay_seconds=value)


@pytest.mark.parametrize("value", [0, -1, 0.5])
def test_invalid_backoff_multiplier(value):
    with pytest.raises(FastF1ConfigurationError):
        FastF1RetryConfig(backoff_multiplier=value)


def test_maximum_delay_below_initial_delay():
    with pytest.raises(FastF1ConfigurationError):
        FastF1RetryConfig(
            initial_delay_seconds=5,
            maximum_delay_seconds=2,
        )


def test_default_retry_delays():
    config = FastF1RetryConfig()

    assert config.delay_after_failure(1) == 1.0
    assert config.delay_after_failure(2) == 2.0


def test_exponential_backoff():
    config = FastF1RetryConfig(
        max_attempts=6,
        initial_delay_seconds=2,
        backoff_multiplier=2,
        maximum_delay_seconds=100,
    )

    assert [config.delay_after_failure(i) for i in range(1, 6)] == [2, 4, 8, 16, 32]


def test_backoff_is_capped():
    config = FastF1RetryConfig(
        max_attempts=6,
        initial_delay_seconds=2,
        backoff_multiplier=3,
        maximum_delay_seconds=10,
    )

    assert [config.delay_after_failure(i) for i in range(1, 6)] == [2, 6, 10, 10, 10]


def test_constant_backoff():
    config = FastF1RetryConfig(
        max_attempts=4,
        initial_delay_seconds=2,
        backoff_multiplier=1,
    )

    assert [config.delay_after_failure(i) for i in range(1, 4)] == [2, 2, 2]


@pytest.mark.parametrize(
    "attempt",
    [0, -1, 3, 4, True, 1.5, "1", None],
)
def test_invalid_retry_attempt(attempt):
    config = FastF1RetryConfig()

    with pytest.raises(FastF1ConfigurationError):
        config.delay_after_failure(attempt)


def test_single_attempt_disallows_retry():
    config = FastF1RetryConfig(max_attempts=1)

    with pytest.raises(FastF1ConfigurationError):
        config.delay_after_failure(1)


def test_retry_configuration_is_immutable():
    config = FastF1RetryConfig()

    with pytest.raises(FrozenInstanceError):
        config.max_attempts = 5


def test_default_acquisition_configuration():
    config = FastF1AcquisitionConfig()

    assert config.mode == AcquisitionMode.ONLINE
    assert config.authentication_method == AuthenticationMethod.DEFAULT
    assert config.force_renew is False
    assert config.ignore_cache_version is False
    assert config.use_requests_cache is True
    assert config.lock_timeout_seconds == 60.0
    assert config.retry == FastF1RetryConfig()


@pytest.mark.parametrize(
    "mode,uses_provider,permits_network,permits_authentication",
    [
        (AcquisitionMode.ONLINE, True, True, True),
        (AcquisitionMode.CACHE_ONLY, True, False, False),
        (AcquisitionMode.SNAPSHOT_ONLY, False, False, False),
    ],
)
def test_acquisition_mode_policies(
    mode,
    uses_provider,
    permits_network,
    permits_authentication,
):
    config = FastF1AcquisitionConfig(mode=mode)

    assert config.uses_provider is uses_provider
    assert config.permits_network is permits_network
    assert config.permits_authentication is permits_authentication


@pytest.mark.parametrize(
    "mode",
    ["online", "offline", "invalid", None, True, 1],
)
def test_invalid_acquisition_mode(mode):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(mode=mode)


@pytest.mark.parametrize(
    "method",
    ["password", "browser", "invalid", None, True, 1],
)
def test_invalid_authentication_method(method):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            authentication_method=method,
        )


@pytest.mark.parametrize(
    "method",
    list(AuthenticationMethod),
)
def test_online_authentication_methods(method):
    config = FastF1AcquisitionConfig(
        authentication_method=method,
    )

    assert config.authentication_method == method


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.CACHE_ONLY,
        AcquisitionMode.SNAPSHOT_ONLY,
    ],
)
@pytest.mark.parametrize(
    "method",
    [
        AuthenticationMethod.PASSWORD,
        AuthenticationMethod.BROWSER,
    ],
)
def test_offline_explicit_authentication_rejected(
    mode,
    method,
):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            mode=mode,
            authentication_method=method,
        )


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.CACHE_ONLY,
        AcquisitionMode.SNAPSHOT_ONLY,
    ],
)
def test_offline_force_renew_rejected(mode):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            mode=mode,
            force_renew=True,
        )


def test_online_force_renew_allowed():
    config = FastF1AcquisitionConfig(
        force_renew=True,
    )

    assert config.force_renew is True


def test_cache_only_requires_http_cache():
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            mode=AcquisitionMode.CACHE_ONLY,
            use_requests_cache=False,
        )


@pytest.mark.parametrize(
    "field",
    [
        "force_renew",
        "ignore_cache_version",
        "use_requests_cache",
    ],
)
@pytest.mark.parametrize(
    "value",
    [0, 1, "true", "false", None],
)
def test_invalid_boolean_configuration(field, value):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(**{field: value})


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "60",
        None,
    ],
)
def test_invalid_lock_timeout(value):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            lock_timeout_seconds=value,
        )


def test_custom_lock_timeout():
    config = FastF1AcquisitionConfig(
        lock_timeout_seconds=15.5,
    )

    assert config.lock_timeout_seconds == 15.5


@pytest.mark.parametrize(
    "value",
    [None, {}, "retry", 3, True],
)
def test_invalid_retry_configuration(value):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(retry=value)


def test_custom_retry_configuration():
    retry = FastF1RetryConfig(max_attempts=5)

    config = FastF1AcquisitionConfig(retry=retry)

    assert config.retry is retry


def test_paths_are_absolute():
    config = FastF1AcquisitionConfig()

    assert isinstance(config.cache_dir, Path)
    assert isinstance(config.raw_dir, Path)
    assert config.cache_dir.is_absolute()
    assert config.raw_dir.is_absolute()


def test_custom_storage_paths(tmp_path):
    cache_dir = tmp_path / "cache"
    raw_dir = tmp_path / "raw"

    config = FastF1AcquisitionConfig(
        cache_dir=str(cache_dir),
        raw_dir=str(raw_dir),
    )

    assert config.cache_dir == cache_dir.resolve()
    assert config.raw_dir == raw_dir.resolve()


def test_configuration_does_not_create_directories(
    tmp_path,
):
    cache_dir = tmp_path / "cache"
    raw_dir = tmp_path / "raw"

    FastF1AcquisitionConfig(
        cache_dir=cache_dir,
        raw_dir=raw_dir,
    )

    assert not cache_dir.exists()
    assert not raw_dir.exists()


@pytest.mark.parametrize(
    "field",
    ["cache_dir", "raw_dir"],
)
@pytest.mark.parametrize(
    "value",
    ["", "   ", None, 123, True, []],
)
def test_invalid_storage_paths(field, value):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(**{field: value})


def test_identical_storage_paths_rejected(tmp_path):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            cache_dir=tmp_path,
            raw_dir=tmp_path,
        )


def test_cache_inside_raw_rejected(tmp_path):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "raw" / "cache",
            raw_dir=tmp_path / "raw",
        )


def test_raw_inside_cache_rejected(tmp_path):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "cache" / "raw",
        )


def test_acquisition_configuration_is_immutable():
    config = FastF1AcquisitionConfig()

    with pytest.raises(FrozenInstanceError):
        config.mode = AcquisitionMode.CACHE_ONLY
