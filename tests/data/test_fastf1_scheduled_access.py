from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_batch_contract import (
    BatchFailurePolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_executor import (
    FastF1BatchExecutor,
)
from f1_rsai.data.fastf1_batch_resume import (
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_scheduled_access import (
    FastF1ScheduledAccess,
    FastF1ScheduledAccessError,
    provider_failure_kind,
    requires_batch_stop,
)
from f1_rsai.data.fastf1_season_discovery import (
    FastF1SeasonDiscovery,
)


@pytest.fixture
def config(tmp_path):
    return FastF1AcquisitionConfig(
        raw_dir=tmp_path / "raw",
        cache_dir=tmp_path / "cache",
    )


@pytest.fixture
def access(config):
    return FastF1ScheduledAccess(
        config,
        minimum_interval_seconds=0,
        rate_limit_cooldown_seconds=120,
    )


def test_online_operation_uses_scheduler(access):
    def operation():
        _, active = access.scheduler.load_state()

        assert active is not None

        return "success"

    assert access.execute(operation) == "success"

    cooldown, active = access.scheduler.load_state()

    assert cooldown is not None
    assert active is None


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.CACHE_ONLY,
        AcquisitionMode.SNAPSHOT_ONLY,
    ],
)
def test_offline_operation_does_not_create_scheduler(
    tmp_path,
    mode,
):
    config = FastF1AcquisitionConfig(
        mode=mode,
        raw_dir=tmp_path / "raw",
        cache_dir=tmp_path / "cache",
    )

    access = FastF1ScheduledAccess(config)

    assert access.execute(lambda: 42) == 42

    assert not access.scheduler.directory.exists()


def test_rate_limit_persists_shared_cooldown(access):
    error = FastF1ClientError(
        "Rate limited",
        kind=AcquisitionFailureKind.RATE_LIMIT,
    )

    with pytest.raises(FastF1ClientError) as captured:
        access.execute(Mock(side_effect=error))

    assert captured.value is error

    deadline, active = access.scheduler.load_state()

    assert active is None
    assert deadline is not None

    assert deadline >= (datetime.now(UTC) + timedelta(seconds=119))


def test_provider_exception_identity_preserved(access):
    error = FastF1ClientError(
        "Network unavailable",
        kind=AcquisitionFailureKind.NETWORK,
    )

    with pytest.raises(FastF1ClientError) as captured:
        access.execute(Mock(side_effect=error))

    assert captured.value is error


def test_scheduler_failure_is_not_provider_failure(
    access,
    monkeypatch,
):
    operation = Mock()

    monkeypatch.setattr(
        access.scheduler,
        "initialize",
        Mock(side_effect=OSError("Database unavailable")),
    )

    with pytest.raises(FastF1ScheduledAccessError):
        access.execute(operation)

    operation.assert_not_called()


def test_scheduler_failure_requires_stop():
    error = FastF1ScheduledAccessError("Scheduling unavailable")

    assert requires_batch_stop(error)

    assert provider_failure_kind(error) is AcquisitionFailureKind.STORAGE


@pytest.mark.parametrize(
    "kind",
    [
        AcquisitionFailureKind.AUTHENTICATION,
        AcquisitionFailureKind.CONFIGURATION,
    ],
)
def test_fatal_provider_failure_requires_stop(kind):
    error = FastF1ClientError(
        "Fatal provider failure",
        kind=kind,
    )

    assert requires_batch_stop(error)


@pytest.mark.parametrize(
    "kind",
    [
        AcquisitionFailureKind.NETWORK,
        AcquisitionFailureKind.TIMEOUT,
        AcquisitionFailureKind.RATE_LIMIT,
        AcquisitionFailureKind.MISSING_DATA,
    ],
)
def test_recoverable_failure_does_not_force_stop(kind):
    error = FastF1ClientError(
        "Provider failure",
        kind=kind,
    )

    assert not requires_batch_stop(error)


def test_executor_reuses_configured_client(config):
    executor = FastF1BatchExecutor(FastF1BatchConfig(acquisition=config))

    assert executor.ingestor.client is executor.client


def test_batch_fetch_uses_scheduled_access(
    config,
    monkeypatch,
):
    executor = FastF1BatchExecutor(FastF1BatchConfig(acquisition=config))

    request = FastF1SessionRequest(2024, 4)

    expected = Mock()

    provider = Mock(return_value=expected)

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        provider,
    )

    observed = []

    def scheduled(operation):
        observed.append(True)
        return operation()

    monkeypatch.setattr(
        executor.scheduled_access,
        "execute",
        scheduled,
    )

    assert executor._fetch_race(request) is expected

    assert observed == [True]

    provider.assert_called_once_with(request)


@pytest.mark.parametrize(
    "resumable",
    [False, True],
)
def test_authentication_failure_stops_continue_batch(
    config,
    tmp_path,
    monkeypatch,
    resumable,
):
    batch_config = FastF1BatchConfig(
        acquisition=config,
        failure_policy=BatchFailurePolicy.CONTINUE,
        minimum_interval_seconds=0,
    )

    if resumable:
        executor = FastF1ResumableBatchExecutor(
            batch_config,
            checkpoint_dir=tmp_path / "checkpoints",
        )
    else:
        executor = FastF1BatchExecutor(batch_config)

    request = FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2024, 5),
        )
    )

    provider = Mock(
        side_effect=FastF1ClientError(
            "Authentication failed",
            kind=AcquisitionFailureKind.AUTHENTICATION,
        )
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        provider,
    )

    result = executor.execute(request)

    assert result.failed_count == 1
    assert result.skipped_count == 1

    provider.assert_called_once()


def test_discovery_and_batch_share_scheduler(config):
    discovery = FastF1SeasonDiscovery(config)

    executor = FastF1BatchExecutor(FastF1BatchConfig(acquisition=config))

    assert (
        discovery.scheduled_access.scheduler.database_path
        == executor.scheduled_access.scheduler.database_path
    )

    assert (
        discovery.scheduled_access.scheduler.lock_path
        == executor.scheduled_access.scheduler.lock_path
    )


def test_discovery_uses_scheduled_access(
    config,
    monkeypatch,
):
    discovery = FastF1SeasonDiscovery(config)

    expected = Mock()

    provider = Mock(return_value=expected)

    monkeypatch.setattr(
        discovery,
        "_discover_once",
        provider,
    )

    observed = []

    def scheduled(operation):
        observed.append(True)
        return operation()

    monkeypatch.setattr(
        discovery.scheduled_access,
        "execute",
        scheduled,
    )

    cutoff = datetime(2025, 1, 1, tzinfo=UTC)

    assert (
        discovery.discover(
            2024,
            cutoff=cutoff,
        )
        is expected
    )

    assert observed == [True]

    provider.assert_called_once_with(
        2024,
        cutoff,
    )


def test_different_batch_identities_share_scheduler(
    config,
    tmp_path,
):
    first = FastF1ResumableBatchExecutor(
        FastF1BatchConfig(
            acquisition=config,
            minimum_interval_seconds=1,
        ),
        checkpoint_dir=tmp_path / "checkpoints",
    )

    second = FastF1ResumableBatchExecutor(
        FastF1BatchConfig(
            acquisition=config,
            minimum_interval_seconds=5,
        ),
        checkpoint_dir=tmp_path / "checkpoints",
    )

    request = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    assert (
        first.checkpoint_for(request).database_path != second.checkpoint_for(request).database_path
    )

    assert (
        first.scheduled_access.scheduler.database_path
        == second.scheduled_access.scheduler.database_path
    )
