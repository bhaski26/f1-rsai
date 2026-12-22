from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from requests import Response
from requests.exceptions import HTTPError

from f1_rsai.data.clients.fastf1 import FastF1ClientError
from f1_rsai.data.fastf1_config import (
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_lifecycle import (
    LifecycleFailureKind,
    collect_lifecycle_failures,
)
from f1_rsai.data.fastf1_provider_scheduler import (
    FastF1ProviderScheduler,
    FastF1ProviderSchedulerLockTimeout,
)
from f1_rsai.data.fastf1_scheduled_access import (
    FastF1ScheduledAccess,
    FastF1ScheduledAccessError,
    provider_failure_kind,
    requires_batch_stop,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def access(tmp_path):
    config = FastF1AcquisitionConfig(
        raw_dir=tmp_path / "raw",
        cache_dir=tmp_path / "cache",
        lock_timeout_seconds=0.1,
    )

    return FastF1ScheduledAccess(
        config,
        minimum_interval_seconds=0,
        rate_limit_cooldown_seconds=60,
    )


def rate_limit_error(retry_after):
    response = Response()

    response.status_code = 429

    response.headers["Retry-After"] = retry_after

    cause = HTTPError(
        "Rate limited",
        response=response,
    )

    error = FastF1ClientError(
        "Provider rate limited",
        kind=AcquisitionFailureKind.RATE_LIMIT,
    )

    error.__cause__ = cause

    return error


def test_handled_network_failure_uses_normal_interval(
    access,
):
    error = FastF1ClientError(
        "Network unavailable",
        kind=AcquisitionFailureKind.NETWORK,
    )

    with pytest.raises(FastF1ClientError):
        access.execute(Mock(side_effect=error))

    deadline, active = access.scheduler.load_state()

    assert active is None
    assert deadline is not None

    assert deadline <= (datetime.now(UTC) + timedelta(seconds=1))


def test_retry_after_extends_shared_cooldown(
    access,
):
    error = rate_limit_error("180")

    with pytest.raises(FastF1ClientError):
        access.execute(Mock(side_effect=error))

    deadline, active = access.scheduler.load_state()

    assert active is None
    assert deadline is not None

    assert deadline >= (datetime.now(UTC) + timedelta(seconds=179))


def test_short_retry_after_preserves_fallback(
    access,
):
    error = rate_limit_error("1")

    with pytest.raises(FastF1ClientError):
        access.execute(Mock(side_effect=error))

    deadline, active = access.scheduler.load_state()

    assert active is None
    assert deadline is not None

    assert deadline >= (datetime.now(UTC) + timedelta(seconds=59))


def test_malformed_retry_after_uses_fallback(
    access,
):
    error = rate_limit_error("invalid")

    with pytest.raises(FastF1ClientError):
        access.execute(Mock(side_effect=error))

    deadline, active = access.scheduler.load_state()

    assert active is None
    assert deadline is not None

    assert deadline >= (datetime.now(UTC) + timedelta(seconds=59))


def test_unsupported_retry_after_stops_batch(
    access,
):
    error = rate_limit_error("999999")

    with pytest.raises(FastF1ScheduledAccessError) as captured:
        access.execute(Mock(side_effect=error))

    assert requires_batch_stop(captured.value)

    assert provider_failure_kind(captured.value) is AcquisitionFailureKind.RATE_LIMIT

    deadline, active = access.scheduler.load_state()

    assert active is None
    assert deadline is not None

    assert deadline >= (datetime.now(UTC) + timedelta(seconds=86399))


def test_scheduler_lock_timeout_classification(
    access,
):
    with access.scheduler.operation(minimum_interval_seconds=0):
        provider = Mock()

        with pytest.raises(FastF1ScheduledAccessError) as captured:
            access.execute(provider)

        provider.assert_not_called()

        assert provider_failure_kind(captured.value) is AcquisitionFailureKind.LOCK_TIMEOUT

        assert isinstance(
            captured.value.__cause__,
            FastF1ProviderSchedulerLockTimeout,
        )

        assert requires_batch_stop(captured.value)


def test_extension_is_persisted_before_finalization(
    access,
):
    with access.scheduler.operation(minimum_interval_seconds=0) as reservation:
        reservation.extend_cooldown(180)

        deadline, active = access.scheduler.load_state()

        assert active is not None
        assert deadline is not None

        assert deadline >= (datetime.now(UTC) + timedelta(seconds=179))


def test_finalization_failure_preserves_primary_error(
    access,
    monkeypatch,
):
    primary = RuntimeError("Original provider failure")

    monkeypatch.setattr(
        access.scheduler,
        "_finish_operation",
        Mock(side_effect=OSError("Finalization failure")),
    )

    with (
        pytest.raises(RuntimeError) as captured,
        access.scheduler.operation(minimum_interval_seconds=0),
    ):
        raise primary

    assert captured.value is primary

    assert LifecycleFailureKind.PROVIDER_STATE_RESTORE in collect_lifecycle_failures(primary)

    _, active = access.scheduler.load_state()

    assert active is not None


def test_successful_operation_finalization_failure(
    access,
    monkeypatch,
):
    monkeypatch.setattr(
        access.scheduler,
        "_finish_operation",
        Mock(side_effect=OSError("Finalization failure")),
    )

    with pytest.raises(OSError) as captured, access.scheduler.operation(minimum_interval_seconds=0):
        pass

    assert LifecycleFailureKind.PROVIDER_STATE_RESTORE in collect_lifecycle_failures(captured.value)


def test_extension_survives_abrupt_process_exit(
    tmp_path,
):
    cache_dir = tmp_path / "cache"

    worker = r"""
import os
import sys

from pathlib import Path

from f1_rsai.data.fastf1_provider_scheduler import (
    FastF1ProviderScheduler,
)

scheduler = FastF1ProviderScheduler(
    Path(sys.argv[1])
)

with scheduler.operation(
    minimum_interval_seconds=0
) as reservation:
    reservation.extend_cooldown(300)

    os._exit(92)
"""

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            worker,
            str(cache_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 92, result.stdout + result.stderr

    scheduler = FastF1ProviderScheduler(cache_dir)

    deadline, active = scheduler.load_state()

    assert active is not None
    assert deadline is not None

    assert deadline >= (datetime.now(UTC) + timedelta(seconds=295))

    scheduler._recover_interruption()

    assert scheduler.load_state() == (
        deadline,
        None,
    )
