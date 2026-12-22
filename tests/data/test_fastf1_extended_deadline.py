from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from requests import Response
from requests.exceptions import HTTPError

from f1_rsai.data.clients.fastf1 import FastF1ClientError
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_provider_scheduler import (
    FastF1ProviderScheduler,
    FastF1ProviderSchedulerError,
)
from f1_rsai.data.fastf1_retry_after import (
    FastF1RetryAfterError,
    extract_retry_after,
    parse_retry_after,
)
from f1_rsai.data.fastf1_scheduled_access import (
    FastF1ScheduledAccess,
    FastF1ScheduledAccessError,
    requires_batch_stop,
)

NOW = datetime(2026, 12, 21, tzinfo=UTC)


def make_error(value):
    response = Response()
    response.status_code = 429
    response.headers["Retry-After"] = value

    error = FastF1ClientError(
        "Provider rate limited",
        kind=AcquisitionFailureKind.RATE_LIMIT,
    )

    error.__cause__ = HTTPError(
        "HTTP 429",
        response=response,
    )

    return error


def test_extended_delta_preserves_full_deadline():
    with pytest.raises(FastF1RetryAfterError) as captured:
        parse_retry_after("172800", now=NOW)

    assert captured.value.deadline == (NOW + timedelta(days=2))


def test_extended_http_date_preserves_deadline():
    with pytest.raises(FastF1RetryAfterError) as captured:
        parse_retry_after(
            "Thu, 24 Dec 2026 00:00:00 GMT",
            now=NOW,
        )

    assert captured.value.deadline == (NOW + timedelta(days=3))


def test_unrepresentable_delay_fails_conservatively():
    with pytest.raises(FastF1RetryAfterError) as captured:
        parse_retry_after(
            "999999999999999999999999",
            now=NOW,
        )

    assert captured.value.deadline == (datetime.max.replace(tzinfo=UTC))


def test_longest_extended_deadline_is_preserved():
    first = make_error("172800")
    second = make_error("259200")

    first.__cause__.__cause__ = second

    with pytest.raises(FastF1RetryAfterError) as captured:
        extract_retry_after(first, now=NOW)

    assert captured.value.deadline == (NOW + timedelta(days=3))


def test_absolute_deadline_persists_during_operation(
    tmp_path,
):
    scheduler = FastF1ProviderScheduler(tmp_path / "cache")

    expected = datetime.now(UTC) + timedelta(days=3)

    with scheduler.operation(minimum_interval_seconds=0) as reservation:
        reservation.extend_until(expected)

        deadline, active = scheduler.load_state()

        assert deadline == expected
        assert active is not None

    assert scheduler.load_state() == (
        expected,
        None,
    )


def test_absolute_deadline_cannot_be_shortened(
    tmp_path,
):
    scheduler = FastF1ProviderScheduler(tmp_path / "cache")

    expected = datetime.now(UTC) + timedelta(days=3)

    with scheduler.operation(minimum_interval_seconds=0) as reservation:
        reservation.extend_until(expected)

        reservation.extend_until(expected - timedelta(days=1))

        reservation.extend_cooldown(60)

    assert scheduler.load_state() == (
        expected,
        None,
    )


def test_closed_reservation_rejects_deadline(
    tmp_path,
):
    scheduler = FastF1ProviderScheduler(tmp_path / "cache")

    with scheduler.operation(minimum_interval_seconds=0) as reservation:
        pass

    with pytest.raises(FastF1ProviderSchedulerError):
        reservation.extend_until(NOW)


def test_naive_absolute_deadline_rejected(
    tmp_path,
):
    scheduler = FastF1ProviderScheduler(tmp_path / "cache")

    with (
        scheduler.operation(minimum_interval_seconds=0) as reservation,
        pytest.raises(FastF1ProviderSchedulerError),
    ):
        reservation.extend_until(NOW.replace(tzinfo=None))


def test_extended_rate_limit_stops_batch_and_persists(
    tmp_path,
):
    config = FastF1AcquisitionConfig(
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
    )

    access = FastF1ScheduledAccess(
        config,
        minimum_interval_seconds=0,
    )

    before = datetime.now(UTC)

    with pytest.raises(FastF1ScheduledAccessError) as captured:
        access.execute(Mock(side_effect=make_error("259200")))

    assert requires_batch_stop(captured.value)

    assert captured.value.kind is AcquisitionFailureKind.RATE_LIMIT

    second_scheduler = FastF1ProviderScheduler(config.cache_dir)

    deadline, active = second_scheduler.load_state()

    assert active is None
    assert deadline is not None

    assert deadline >= (before + timedelta(days=3))


def test_interruption_preserves_extended_deadline(
    tmp_path,
):
    scheduler = FastF1ProviderScheduler(tmp_path / "cache")

    expected = datetime.now(UTC) + timedelta(days=3)

    with (
        pytest.raises(KeyboardInterrupt),
        scheduler.operation(minimum_interval_seconds=0) as reservation,
    ):
        reservation.extend_until(expected)

        raise KeyboardInterrupt

    assert scheduler.load_state() == (
        expected,
        None,
    )
