from unittest.mock import Mock, call

import pytest
import requests

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
    FastF1RetryConfig,
)
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind


@pytest.fixture
def request_data():
    return FastF1SessionRequest(
        season=2024,
        round=4,
    )


@pytest.fixture
def client(tmp_path):
    return FastF1Client(
        config=FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )


@pytest.fixture
def acquisition(monkeypatch, client):
    mock = Mock()

    monkeypatch.setattr(
        client,
        "_acquire_once",
        mock,
    )

    return mock


@pytest.fixture
def sleeper(monkeypatch):
    mock = Mock()

    monkeypatch.setattr(
        "f1_rsai.data.clients.fastf1.sleep",
        mock,
    )

    return mock


def test_success_without_retry(
    client,
    acquisition,
    sleeper,
    request_data,
):
    result = object()
    acquisition.return_value = result

    assert client.fetch_race(request_data) is result

    acquisition.assert_called_once_with(request_data)
    sleeper.assert_not_called()


@pytest.mark.parametrize(
    "error_type",
    [
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ConnectTimeout,
        requests.exceptions.ReadTimeout,
    ],
)
def test_transient_failure_then_success(
    client,
    acquisition,
    sleeper,
    request_data,
    error_type,
):
    result = object()

    acquisition.side_effect = [
        error_type("Transient failure"),
        result,
    ]

    assert client.fetch_race(request_data) is result

    assert acquisition.call_count == 2
    sleeper.assert_called_once_with(1.0)


def test_success_on_final_attempt(
    client,
    acquisition,
    sleeper,
    request_data,
):
    result = object()

    acquisition.side_effect = [
        requests.exceptions.Timeout("First failure"),
        requests.exceptions.ConnectionError("Second failure"),
        result,
    ]

    assert client.fetch_race(request_data) is result

    assert acquisition.call_count == 3

    assert sleeper.call_args_list == [
        call(1.0),
        call(2.0),
    ]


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
def test_retry_exhaustion(
    client,
    acquisition,
    sleeper,
    request_data,
    error_type,
    expected_kind,
):
    original = error_type("Persistent failure")
    acquisition.side_effect = original

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    error = exc_info.value

    assert error.kind == expected_kind
    assert error.attempts == 3
    assert error.retryable is True
    assert error.__cause__ is original

    assert acquisition.call_count == 3

    assert sleeper.call_args_list == [
        call(1.0),
        call(2.0),
    ]


@pytest.mark.parametrize(
    "kind",
    [
        kind
        for kind in AcquisitionFailureKind
        if kind
        not in {
            AcquisitionFailureKind.NETWORK,
            AcquisitionFailureKind.TIMEOUT,
        }
    ],
)
def test_permanent_failure_is_not_retried(
    client,
    acquisition,
    sleeper,
    request_data,
    kind,
):
    original = FastF1ClientError(
        "Permanent failure",
        kind=kind,
    )

    acquisition.side_effect = original

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value is original
    assert exc_info.value.kind == kind
    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False

    acquisition.assert_called_once_with(request_data)
    sleeper.assert_not_called()


@pytest.mark.parametrize(
    "status",
    [401, 403, 404, 429, 451],
)
def test_permanent_http_failure(
    client,
    acquisition,
    sleeper,
    request_data,
    status,
):
    response = requests.Response()
    response.status_code = status

    acquisition.side_effect = requests.exceptions.HTTPError(
        "HTTP failure",
        response=response,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False

    acquisition.assert_called_once_with(request_data)
    sleeper.assert_not_called()


@pytest.mark.parametrize(
    "status",
    [408, 500, 502, 503, 504],
)
def test_transient_http_failure(
    client,
    acquisition,
    sleeper,
    request_data,
    status,
):
    response = requests.Response()
    response.status_code = status

    result = object()

    acquisition.side_effect = [
        requests.exceptions.HTTPError(
            "Transient HTTP failure",
            response=response,
        ),
        result,
    ]

    assert client.fetch_race(request_data) is result

    assert acquisition.call_count == 2
    sleeper.assert_called_once_with(1.0)


def test_certificate_failure_is_not_retried(
    client,
    acquisition,
    sleeper,
    request_data,
):
    acquisition.side_effect = requests.exceptions.SSLError("Certificate verification failed")

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.PROVIDER
    assert exc_info.value.attempts == 1

    acquisition.assert_called_once_with(request_data)
    sleeper.assert_not_called()


def test_wrapped_transient_failure(
    client,
    acquisition,
    sleeper,
    request_data,
):
    original = requests.exceptions.Timeout("Request timed out")

    wrapper = RuntimeError("Provider failed")
    wrapper.__cause__ = original

    result = object()

    acquisition.side_effect = [
        wrapper,
        result,
    ]

    assert client.fetch_race(request_data) is result

    assert acquisition.call_count == 2
    sleeper.assert_called_once_with(1.0)


def test_permanent_failure_after_transient_failure(
    client,
    acquisition,
    sleeper,
    request_data,
):
    permanent = FastF1ClientError(
        "Authentication failed",
        kind=AcquisitionFailureKind.AUTHENTICATION,
    )

    acquisition.side_effect = [
        requests.exceptions.Timeout("Timeout"),
        permanent,
    ]

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value is permanent
    assert exc_info.value.attempts == 2
    assert exc_info.value.retryable is False

    assert acquisition.call_count == 2
    sleeper.assert_called_once_with(1.0)


def test_single_attempt_configuration(
    tmp_path,
    monkeypatch,
    sleeper,
    request_data,
):
    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            retry=FastF1RetryConfig(max_attempts=1),
        )
    )

    acquisition = Mock(side_effect=requests.exceptions.Timeout("Request timed out"))

    monkeypatch.setattr(
        client,
        "_acquire_once",
        acquisition,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.attempts == 1

    acquisition.assert_called_once_with(request_data)
    sleeper.assert_not_called()


def test_custom_retry_backoff(
    tmp_path,
    monkeypatch,
    sleeper,
    request_data,
):
    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            retry=FastF1RetryConfig(
                max_attempts=5,
                initial_delay_seconds=2,
                backoff_multiplier=3,
                maximum_delay_seconds=10,
            ),
        )
    )

    acquisition = Mock(side_effect=requests.exceptions.Timeout("Persistent timeout"))

    monkeypatch.setattr(
        client,
        "_acquire_once",
        acquisition,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.attempts == 5
    assert acquisition.call_count == 5

    assert sleeper.call_args_list == [
        call(2.0),
        call(6.0),
        call(10.0),
        call(10.0),
    ]


@pytest.mark.parametrize(
    "exception_type",
    [KeyboardInterrupt, SystemExit],
)
def test_process_control_exceptions_are_preserved(
    client,
    acquisition,
    sleeper,
    request_data,
    exception_type,
):
    acquisition.side_effect = exception_type

    with pytest.raises(exception_type):
        client.fetch_race(request_data)

    acquisition.assert_called_once_with(request_data)
    sleeper.assert_not_called()


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.CACHE_ONLY,
        AcquisitionMode.SNAPSHOT_ONLY,
    ],
)
def test_offline_modes_fail_closed(
    tmp_path,
    monkeypatch,
    sleeper,
    request_data,
    mode,
):
    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            mode=mode,
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )

    acquisition = Mock()

    monkeypatch.setattr(
        client,
        "_acquire_once",
        acquisition,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.MISSING_DATA
    assert exc_info.value.attempts == 1
    assert not exc_info.value.retryable
    assert not client.config.cache_dir.exists()
    assert not client.config.raw_dir.exists()

    acquisition.assert_not_called()
    sleeper.assert_not_called()


@pytest.mark.parametrize(
    "invalid_request",
    [None, {}, "2024/4", 123, True],
)
def test_invalid_request_prevents_acquisition(
    client,
    acquisition,
    sleeper,
    invalid_request,
):
    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(invalid_request)

    assert exc_info.value.kind == AcquisitionFailureKind.INVALID_REQUEST
    assert exc_info.value.attempts == 0

    acquisition.assert_not_called()
    sleeper.assert_not_called()


def test_constructor_rejects_conflicting_configuration(
    tmp_path,
):
    with pytest.raises(
        ValueError,
        match="Provide either cache_dir or config",
    ):
        FastF1Client(
            cache_dir=tmp_path,
            config=FastF1AcquisitionConfig(),
        )


def test_constructor_rejects_invalid_configuration():
    with pytest.raises(TypeError):
        FastF1Client(config={})
