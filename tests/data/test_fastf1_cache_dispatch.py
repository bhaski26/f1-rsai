from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_cache_subprocess import (
    FastF1CacheSubprocessError,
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
)


@pytest.fixture
def client(tmp_path):
    config = FastF1AcquisitionConfig(
        mode=AcquisitionMode.CACHE_ONLY,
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
        "f1_rsai.data.fastf1_cache_dispatch.acquire_cached_session",
        mocked,
    )

    return mocked


@pytest.fixture(autouse=True)
def forbid_parent_provider(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("Parent provider access prohibited."))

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


def test_cache_only_dispatch(
    client,
    race_request,
    dispatch,
):
    result = client.fetch_race(race_request)

    assert result is dispatch.return_value

    dispatch.assert_called_once_with(
        race_request,
        client.config,
    )


@pytest.mark.parametrize(
    "kind",
    list(AcquisitionFailureKind),
)
def test_structured_failure_preserved(
    client,
    race_request,
    dispatch,
    kind,
):
    original = FastF1CacheSubprocessError(
        "Worker acquisition failed.",
        kind=kind,
    )

    dispatch.side_effect = original

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(race_request)

    error = exc_info.value

    assert error.kind is kind
    assert not error.retryable
    assert error.attempts == 1
    assert error.__cause__ is original

    dispatch.assert_called_once()


def test_unexpected_failure_not_retried(
    client,
    race_request,
    dispatch,
):
    original = RuntimeError("Unexpected failure.")

    dispatch.side_effect = original

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(race_request)

    assert not exc_info.value.retryable
    assert exc_info.value.attempts == 1
    assert exc_info.value.__cause__ is original

    dispatch.assert_called_once()


@pytest.mark.parametrize(
    "error_type",
    [
        KeyboardInterrupt,
        SystemExit,
    ],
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

    dispatch.assert_called_once()


def test_invalid_request_rejected(
    client,
    dispatch,
):
    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(None)

    assert exc_info.value.kind is AcquisitionFailureKind.INVALID_REQUEST

    assert exc_info.value.attempts == 0

    dispatch.assert_not_called()


def test_snapshot_selection_rejected(
    client,
    race_request,
    dispatch,
):
    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(
            race_request,
            selection=SnapshotSelection(),
        )

    assert exc_info.value.kind is AcquisitionFailureKind.CONFIGURATION

    assert exc_info.value.attempts == 0

    dispatch.assert_not_called()


def test_missing_cache_fails_closed(
    client,
    race_request,
):
    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.MISSING_DATA

    assert not exc_info.value.retryable

    assert not client.config.cache_dir.exists()
    assert not client.config.raw_dir.exists()


def test_parent_acquisition_never_used(
    client,
    race_request,
    dispatch,
    monkeypatch,
):
    forbidden = Mock(side_effect=AssertionError("Parent acquisition prohibited."))

    monkeypatch.setattr(
        client,
        "_acquire_once",
        forbidden,
    )

    client.fetch_race(race_request)

    forbidden.assert_not_called()
    dispatch.assert_called_once()
