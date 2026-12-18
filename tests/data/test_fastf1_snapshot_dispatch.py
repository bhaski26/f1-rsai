from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    SnapshotSelection,
    SnapshotSelectionMode,
)


@pytest.fixture
def client(tmp_path):
    config = FastF1AcquisitionConfig(
        mode=AcquisitionMode.SNAPSHOT_ONLY,
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
    )

    return FastF1Client(config=config)


@pytest.fixture
def race_request():
    return FastF1SessionRequest(2024, 4)


@pytest.fixture
def dispatch(monkeypatch):
    mocked = Mock()

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_snapshot_dispatch.acquire_snapshot",
        mocked,
    )

    return mocked


@pytest.fixture(autouse=True)
def forbid_provider(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("Unexpected provider access."))

    operations = (
        "fastf1.get_session",
        "fastf1.set_auth_method",
        "fastf1.Cache.configure",
        "requests.sessions.Session.request",
        "socket.socket.connect",
        "socket.socket.connect_ex",
        "socket.getaddrinfo",
    )

    for operation in operations:
        monkeypatch.setattr(
            operation,
            forbidden,
        )

    yield

    forbidden.assert_not_called()


def test_snapshot_only_dispatch(
    client,
    race_request,
    dispatch,
):
    result = client.fetch_race(race_request)

    assert result is dispatch.return_value

    dispatch.assert_called_once_with(
        race_request,
        client.config.raw_dir,
        None,
    )


@pytest.mark.parametrize(
    "mode",
    [
        SnapshotSelectionMode.EXACT,
        SnapshotSelectionMode.AS_OF,
    ],
)
def test_snapshot_selection_forwarded(
    client,
    race_request,
    dispatch,
    mode,
):
    selection = SnapshotSelection(
        mode=mode,
        timestamp=datetime(2026, 12, 15, tzinfo=UTC),
    )

    client.fetch_race(
        race_request,
        selection=selection,
    )

    dispatch.assert_called_once_with(
        race_request,
        client.config.raw_dir,
        selection,
    )


def test_snapshot_failure_is_not_retried(
    client,
    race_request,
    dispatch,
):
    original = RuntimeError("Snapshot integrity validation failed.")

    dispatch.side_effect = original

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(race_request)

    error = exc_info.value

    assert error.kind is AcquisitionFailureKind.UNKNOWN
    assert not error.retryable
    assert error.attempts == 1
    assert error.__cause__ is original

    dispatch.assert_called_once()


@pytest.mark.parametrize(
    "error_type",
    [KeyboardInterrupt, SystemExit],
)
def test_interrupt_propagates(
    client,
    race_request,
    dispatch,
    error_type,
):
    dispatch.side_effect = error_type()

    with pytest.raises(error_type):
        client.fetch_race(race_request)


def test_missing_snapshot_fails_closed(
    client,
    race_request,
):
    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(race_request)

    assert not exc_info.value.retryable

    assert not client.config.cache_dir.exists()
    assert not client.config.raw_dir.exists()


def test_invalid_request_never_dispatched(
    client,
    dispatch,
):
    with pytest.raises(FastF1ClientError):
        client.fetch_race(None)

    dispatch.assert_not_called()


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.ONLINE,
        AcquisitionMode.CACHE_ONLY,
    ],
)
def test_selection_rejected_outside_snapshot_mode(
    tmp_path,
    race_request,
    dispatch,
    mode,
):
    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            mode=mode,
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(
            race_request,
            selection=SnapshotSelection(),
        )

    assert exc_info.value.kind is AcquisitionFailureKind.CONFIGURATION

    assert exc_info.value.attempts == 0

    dispatch.assert_not_called()
