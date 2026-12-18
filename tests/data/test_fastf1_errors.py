from unittest.mock import Mock

import pytest
import requests
from fastf1.exceptions import (
    DataNotLoadedError,
    ErgastInvalidRequestError,
    ErgastJsonError,
    F1AuthError,
    FastF1CriticalError,
    FuzzyMatchError,
    NoLapDataError,
    RateLimitExceededError,
)
from filelock import Timeout

from f1_rsai.data.fastf1_auth import (
    FastF1AuthenticationError,
)
from f1_rsai.data.fastf1_config import (
    FastF1ConfigurationError,
)
from f1_rsai.data.fastf1_contract import (
    FastF1ContractError,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
    FastF1AcquisitionError,
    classify_acquisition_failure,
    is_retryable_failure,
)


@pytest.mark.parametrize(
    "error,expected",
    [
        (
            FastF1ConfigurationError("Invalid configuration"),
            AcquisitionFailureKind.CONFIGURATION,
        ),
        (
            FastF1AuthenticationError("Authentication failed"),
            AcquisitionFailureKind.AUTHENTICATION,
        ),
        (
            FastF1ContractError("Invalid table"),
            AcquisitionFailureKind.INVALID_DATA,
        ),
        (
            Timeout("test.lock"),
            AcquisitionFailureKind.LOCK_TIMEOUT,
        ),
        (
            requests.exceptions.Timeout("Timeout"),
            AcquisitionFailureKind.TIMEOUT,
        ),
        (
            requests.exceptions.ConnectTimeout("Timeout"),
            AcquisitionFailureKind.TIMEOUT,
        ),
        (
            requests.exceptions.ReadTimeout("Timeout"),
            AcquisitionFailureKind.TIMEOUT,
        ),
        (
            requests.exceptions.ConnectionError("Disconnected"),
            AcquisitionFailureKind.NETWORK,
        ),
        (
            requests.exceptions.SSLError("Invalid certificate"),
            AcquisitionFailureKind.PROVIDER,
        ),
        (
            requests.exceptions.RequestException("Request failed"),
            AcquisitionFailureKind.PROVIDER,
        ),
        (
            OSError("Storage failed"),
            AcquisitionFailureKind.STORAGE,
        ),
        (
            PermissionError("Permission denied"),
            AcquisitionFailureKind.STORAGE,
        ),
        (
            FileNotFoundError("File missing"),
            AcquisitionFailureKind.STORAGE,
        ),
        (
            RuntimeError("Unknown failure"),
            AcquisitionFailureKind.UNKNOWN,
        ),
        (
            ValueError("Unknown value"),
            AcquisitionFailureKind.UNKNOWN,
        ),
    ],
)
def test_exception_classification(error, expected):
    assert classify_acquisition_failure(error) == expected


@pytest.mark.parametrize(
    "exception_type,expected",
    [
        (
            F1AuthError,
            AcquisitionFailureKind.AUTHENTICATION,
        ),
        (
            RateLimitExceededError,
            AcquisitionFailureKind.RATE_LIMIT,
        ),
        (
            ErgastInvalidRequestError,
            AcquisitionFailureKind.INVALID_REQUEST,
        ),
        (
            FuzzyMatchError,
            AcquisitionFailureKind.INVALID_REQUEST,
        ),
        (
            NoLapDataError,
            AcquisitionFailureKind.MISSING_DATA,
        ),
        (
            DataNotLoadedError,
            AcquisitionFailureKind.MISSING_DATA,
        ),
        (
            ErgastJsonError,
            AcquisitionFailureKind.INVALID_DATA,
        ),
        (
            FastF1CriticalError,
            AcquisitionFailureKind.PROVIDER,
        ),
    ],
)
def test_provider_exception_classification(
    exception_type,
    expected,
):
    # Classification depends on exception type, not on
    # provider-specific constructor arguments.
    error = BaseException.__new__(exception_type)

    assert classify_acquisition_failure(error) == expected


@pytest.mark.parametrize(
    "status,expected",
    [
        (400, AcquisitionFailureKind.INVALID_REQUEST),
        (401, AcquisitionFailureKind.AUTHENTICATION),
        (403, AcquisitionFailureKind.AUTHENTICATION),
        (404, AcquisitionFailureKind.INVALID_REQUEST),
        (405, AcquisitionFailureKind.INVALID_REQUEST),
        (408, AcquisitionFailureKind.TIMEOUT),
        (409, AcquisitionFailureKind.INVALID_REQUEST),
        (422, AcquisitionFailureKind.INVALID_REQUEST),
        (429, AcquisitionFailureKind.RATE_LIMIT),
        (451, AcquisitionFailureKind.INVALID_REQUEST),
        (500, AcquisitionFailureKind.NETWORK),
        (501, AcquisitionFailureKind.PROVIDER),
        (502, AcquisitionFailureKind.NETWORK),
        (503, AcquisitionFailureKind.NETWORK),
        (504, AcquisitionFailureKind.NETWORK),
        (505, AcquisitionFailureKind.PROVIDER),
        (302, AcquisitionFailureKind.PROVIDER),
    ],
)
def test_http_error_classification(status, expected):
    response = requests.Response()
    response.status_code = status

    error = requests.exceptions.HTTPError(
        "HTTP request failed",
        response=response,
    )

    assert classify_acquisition_failure(error) == expected


def test_http_error_without_response():
    error = requests.exceptions.HTTPError(
        "Missing response",
    )

    assert classify_acquisition_failure(error) == AcquisitionFailureKind.PROVIDER


def test_http_error_with_false_response():
    response = requests.Response()
    response.status_code = 429

    assert not response

    error = requests.exceptions.HTTPError(
        "Rate limited",
        response=response,
    )

    assert classify_acquisition_failure(error) == AcquisitionFailureKind.RATE_LIMIT


@pytest.mark.parametrize(
    "kind",
    list(AcquisitionFailureKind),
)
def test_structured_acquisition_error(kind):
    error = FastF1AcquisitionError(
        "Acquisition failed",
        kind=kind,
        retryable=True,
    )

    assert str(error) == "Acquisition failed"
    assert error.kind == kind
    assert error.retryable is True

    assert classify_acquisition_failure(error) == kind


def test_structured_error_is_not_retryable_by_default():
    error = FastF1AcquisitionError(
        "Acquisition failed",
        kind=AcquisitionFailureKind.UNKNOWN,
    )

    assert error.retryable is False


def test_explicit_exception_cause():
    original = requests.exceptions.Timeout(
        "Request timed out",
    )

    wrapper = RuntimeError("Acquisition failed")
    wrapper.__cause__ = original

    assert classify_acquisition_failure(wrapper) == AcquisitionFailureKind.TIMEOUT


def test_multiple_exception_causes():
    original = requests.exceptions.ConnectionError(
        "Connection lost",
    )

    middle = RuntimeError("Provider failed")
    middle.__cause__ = original

    outer = RuntimeError("Acquisition failed")
    outer.__cause__ = middle

    assert classify_acquisition_failure(outer) == AcquisitionFailureKind.NETWORK


def test_recognized_outer_exception_takes_precedence():
    original = requests.exceptions.Timeout(
        "Request timed out",
    )

    outer = FastF1AuthenticationError(
        "Authentication failed",
    )

    outer.__cause__ = original

    assert classify_acquisition_failure(outer) == AcquisitionFailureKind.AUTHENTICATION


def test_unknown_structured_error_uses_cause():
    original = requests.exceptions.ConnectionError(
        "Connection lost",
    )

    outer = FastF1AcquisitionError(
        "Acquisition failed",
        kind=AcquisitionFailureKind.UNKNOWN,
    )

    outer.__cause__ = original

    assert classify_acquisition_failure(outer) == AcquisitionFailureKind.NETWORK


def test_cyclic_exception_chain():
    first = RuntimeError("First")
    second = RuntimeError("Second")

    first.__cause__ = second
    second.__cause__ = first

    assert classify_acquisition_failure(first) == AcquisitionFailureKind.UNKNOWN


def test_self_referencing_exception():
    error = RuntimeError("Recursive exception")
    error.__cause__ = error

    assert classify_acquisition_failure(error) == AcquisitionFailureKind.UNKNOWN


def test_implicit_context_is_not_classified():
    original = requests.exceptions.Timeout(
        "Request timed out",
    )

    outer = RuntimeError("Unrelated failure")
    outer.__context__ = original

    assert classify_acquisition_failure(outer) == AcquisitionFailureKind.UNKNOWN


@pytest.mark.parametrize(
    "kind",
    list(AcquisitionFailureKind),
)
def test_retry_policy(kind):
    expected = kind in {
        AcquisitionFailureKind.NETWORK,
        AcquisitionFailureKind.TIMEOUT,
    }

    assert is_retryable_failure(kind) is expected


def test_certificate_failure_is_not_retryable():
    error = requests.exceptions.SSLError(
        "Certificate verification failed",
    )

    kind = classify_acquisition_failure(error)

    assert not is_retryable_failure(kind)


def test_rate_limit_is_not_retryable():
    response = requests.Response()
    response.status_code = 429

    error = requests.exceptions.HTTPError(
        "Rate limited",
        response=response,
    )

    kind = classify_acquisition_failure(error)

    assert not is_retryable_failure(kind)


def test_classification_does_not_render_exception():
    error = RuntimeError("Sensitive provider details")

    renderer = Mock(side_effect=AssertionError("Exception details must not be rendered"))

    class SensitiveError(RuntimeError):
        def __str__(self):
            return renderer()

    sensitive = SensitiveError()
    sensitive.__cause__ = error

    assert classify_acquisition_failure(sensitive) == AcquisitionFailureKind.UNKNOWN

    renderer.assert_not_called()
