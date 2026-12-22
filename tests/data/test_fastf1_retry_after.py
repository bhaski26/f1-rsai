from __future__ import annotations

from datetime import UTC, datetime

import pytest
from requests import Response
from requests.exceptions import HTTPError

from f1_rsai.data.fastf1_retry_after import (
    FastF1RetryAfterError,
    extract_retry_after,
    parse_retry_after,
)

NOW = datetime(
    2026,
    12,
    21,
    12,
    0,
    0,
    tzinfo=UTC,
)


def make_http_error(
    status=429,
    retry_after=None,
):
    response = Response()

    response.status_code = status

    if retry_after is not None:
        response.headers["Retry-After"] = retry_after

    return HTTPError(
        "HTTP failure",
        response=response,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0", 0.0),
        ("1", 1.0),
        ("120", 120.0),
        (" 60 ", 60.0),
        ("000120", 120.0),
        ("86400", 86400.0),
    ],
)
def test_delta_seconds(value, expected):
    assert (
        parse_retry_after(
            value,
            now=NOW,
        )
        == expected
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "invalid",
        "-10",
        "1.5",
        "nan",
        "inf",
        120,
        True,
        "١٢٠",
    ],
)
def test_invalid_header(value):
    assert (
        parse_retry_after(
            value,
            now=NOW,
        )
        is None
    )


def test_future_http_date():
    assert (
        parse_retry_after(
            "Mon, 21 Dec 2026 12:05:00 GMT",
            now=NOW,
        )
        == 300.0
    )


def test_expired_http_date():
    assert (
        parse_retry_after(
            "Mon, 21 Dec 2026 11:55:00 GMT",
            now=NOW,
        )
        == 0.0
    )


def test_current_http_date():
    assert (
        parse_retry_after(
            "Mon, 21 Dec 2026 12:00:00 GMT",
            now=NOW,
        )
        == 0.0
    )


@pytest.mark.parametrize(
    "value",
    [
        "86401",
        "999999999999999999999999",
        "Tue, 22 Dec 2026 12:00:01 GMT",
    ],
)
def test_unsupported_delay(value):
    with pytest.raises(FastF1RetryAfterError):
        parse_retry_after(
            value,
            now=NOW,
        )


def test_naive_reference_time():
    with pytest.raises(FastF1RetryAfterError):
        parse_retry_after(
            "120",
            now=NOW.replace(tzinfo=None),
        )


def test_extract_http_error():
    error = make_http_error(retry_after="120")

    assert (
        extract_retry_after(
            error,
            now=NOW,
        )
        == 120.0
    )


def test_extract_wrapped_http_error():
    error = RuntimeError("Wrapped failure")

    error.__cause__ = make_http_error(retry_after="180")

    assert (
        extract_retry_after(
            error,
            now=NOW,
        )
        == 180.0
    )


def test_extract_longest_cooldown():
    first = make_http_error(retry_after="60")

    second = make_http_error(retry_after="300")

    first.__cause__ = second

    assert (
        extract_retry_after(
            first,
            now=NOW,
        )
        == 300.0
    )


def test_non_rate_limit_response_ignored():
    error = make_http_error(
        status=503,
        retry_after="120",
    )

    assert (
        extract_retry_after(
            error,
            now=NOW,
        )
        is None
    )


def test_missing_response_ignored():
    assert (
        extract_retry_after(
            HTTPError("No response"),
            now=NOW,
        )
        is None
    )


def test_missing_header_ignored():
    assert (
        extract_retry_after(
            make_http_error(),
            now=NOW,
        )
        is None
    )


def test_exception_cycle_terminates():
    first = RuntimeError("First")
    second = RuntimeError("Second")

    first.__cause__ = second
    second.__cause__ = first

    assert (
        extract_retry_after(
            first,
            now=NOW,
        )
        is None
    )
