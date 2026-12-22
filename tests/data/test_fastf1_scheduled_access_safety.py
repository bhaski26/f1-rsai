from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_provider_scheduler import (
    FastF1ProviderCooldownPending,
)
from f1_rsai.data.fastf1_scheduled_access import (
    FastF1ScheduledAccess,
    FastF1ScheduledAccessError,
    provider_failure_kind,
    requires_batch_stop,
)


@pytest.fixture
def config(tmp_path):
    return FastF1AcquisitionConfig(
        mode=AcquisitionMode.ONLINE,
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
    )


@pytest.mark.parametrize(
    "value",
    [
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "2",
        None,
        86401,
    ],
)
def test_invalid_provider_interval_rejected(
    config,
    value,
):
    with pytest.raises(FastF1ScheduledAccessError) as captured:
        FastF1ScheduledAccess(
            config,
            minimum_interval_seconds=value,
        )

    assert captured.value.kind is AcquisitionFailureKind.CONFIGURATION


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        True,
        "60",
        None,
        86401,
    ],
)
def test_invalid_rate_limit_cooldown_rejected(
    config,
    value,
):
    with pytest.raises(FastF1ScheduledAccessError) as captured:
        FastF1ScheduledAccess(
            config,
            rate_limit_cooldown_seconds=value,
        )

    assert captured.value.kind is AcquisitionFailureKind.CONFIGURATION


def test_zero_minimum_interval_supported(config):
    access = FastF1ScheduledAccess(
        config,
        minimum_interval_seconds=0,
    )

    assert access.minimum_interval_seconds == 0.0


def test_integer_delays_normalized(config):
    access = FastF1ScheduledAccess(
        config,
        minimum_interval_seconds=2,
        rate_limit_cooldown_seconds=60,
    )

    assert type(access.minimum_interval_seconds) is float

    assert type(access.rate_limit_cooldown_seconds) is float


def test_pending_cooldown_classified_as_rate_limit():
    error = FastF1ProviderCooldownPending(datetime.now(UTC) + timedelta(days=2))

    assert provider_failure_kind(error) is AcquisitionFailureKind.RATE_LIMIT


def test_pending_cooldown_requires_batch_stop():
    error = FastF1ProviderCooldownPending(datetime.now(UTC) + timedelta(days=2))

    assert requires_batch_stop(error)


def test_long_cooldown_prevents_provider_access(config):
    access = FastF1ScheduledAccess(
        config,
        minimum_interval_seconds=0,
    )

    deadline = datetime.now(UTC) + timedelta(days=3)

    with access.scheduler.operation(minimum_interval_seconds=0) as reservation:
        reservation.extend_until(deadline)

    operation = Mock()

    with pytest.raises(FastF1ScheduledAccessError) as captured:
        access.execute(operation)

    assert captured.value.kind is AcquisitionFailureKind.RATE_LIMIT

    assert requires_batch_stop(captured.value)

    assert deadline.isoformat() in str(captured.value)

    operation.assert_not_called()

    assert access.scheduler.load_state() == (
        deadline,
        None,
    )


def test_long_cooldown_remains_active_across_instances(config):
    first = FastF1ScheduledAccess(
        config,
        minimum_interval_seconds=0,
    )

    deadline = datetime.now(UTC) + timedelta(days=5)

    with first.scheduler.operation(minimum_interval_seconds=0) as reservation:
        reservation.extend_until(deadline)

    second = FastF1ScheduledAccess(
        config,
        minimum_interval_seconds=0,
    )

    operation = Mock()

    with pytest.raises(FastF1ScheduledAccessError) as captured:
        second.execute(operation)

    assert captured.value.kind is AcquisitionFailureKind.RATE_LIMIT

    operation.assert_not_called()

    assert second.scheduler.load_state() == (
        deadline,
        None,
    )
