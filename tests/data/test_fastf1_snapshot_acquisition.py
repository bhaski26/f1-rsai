from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pandas as pd
import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_snapshot_acquisition import (
    FastF1SnapshotAcquisition,
    FastF1SnapshotAcquisitionError,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    SNAPSHOT_TIMESTAMP_FORMAT,
    SnapshotSelection,
    SnapshotSelectionMode,
)

RETRIEVED_AT = datetime(2026, 12, 15, 10, 30, tzinfo=UTC)


@pytest.fixture
def request_data():
    return FastF1SessionRequest(2024, 4)


@pytest.fixture
def session_data(request_data):
    return FastF1SessionData(
        request=request_data,
        event_name="Japanese Grand Prix",
        session_name="Race",
        session_date=pd.Timestamp("2024-04-07"),
        retrieved_at=RETRIEVED_AT,
        provider_version="3.10.0",
        laps=pd.DataFrame({"LapNumber": [1, 2]}),
        weather=pd.DataFrame({"AirTemp": [20.0]}),
        race_control_messages=pd.DataFrame({"Message": ["Race started"]}),
        results=pd.DataFrame({"DriverNumber": ["1"]}),
    )


@pytest.fixture
def loader(session_data):
    return Mock(return_value=session_data)


@pytest.fixture
def acquisition(tmp_path, loader):
    return FastF1SnapshotAcquisition(
        tmp_path / "raw",
        loader=loader,
    )


def publish(
    acquisition,
    timestamp=RETRIEVED_AT,
):
    directory = acquisition.catalog.race_directory(2024, 4) / (
        "retrieved_" + timestamp.strftime(SNAPSHOT_TIMESTAMP_FORMAT)
    )

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    (directory / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    return directory


def test_latest_acquisition(
    acquisition,
    request_data,
    session_data,
    loader,
):
    directory = publish(acquisition)

    result = acquisition.acquire(request_data)

    assert result.data is session_data
    assert result.reference.directory == directory

    loader.assert_called_once_with(directory)


def test_exact_acquisition(
    acquisition,
    request_data,
    loader,
):
    directory = publish(acquisition)

    publish(
        acquisition,
        RETRIEVED_AT + timedelta(hours=1),
    )

    result = acquisition.acquire(
        request_data,
        SnapshotSelection(
            mode=SnapshotSelectionMode.EXACT,
            timestamp=RETRIEVED_AT,
        ),
    )

    assert result.reference.directory == directory

    loader.assert_called_once_with(directory)


def test_historical_cutoff_acquisition(
    acquisition,
    request_data,
    loader,
):
    directory = publish(acquisition)

    publish(
        acquisition,
        RETRIEVED_AT + timedelta(hours=1),
    )

    result = acquisition.acquire(
        request_data,
        SnapshotSelection(
            mode=SnapshotSelectionMode.AS_OF,
            timestamp=(RETRIEVED_AT + timedelta(minutes=30)),
        ),
    )

    assert result.reference.directory == directory

    loader.assert_called_once_with(directory)


def test_missing_snapshot_never_calls_loader(
    acquisition,
    request_data,
    loader,
):
    with pytest.raises(FastF1SnapshotAcquisitionError):
        acquisition.acquire(request_data)

    loader.assert_not_called()


def test_missing_exact_snapshot_never_calls_loader(
    acquisition,
    request_data,
    loader,
):
    publish(acquisition)

    with pytest.raises(FastF1SnapshotAcquisitionError):
        acquisition.acquire(
            request_data,
            SnapshotSelection(
                mode=SnapshotSelectionMode.EXACT,
                timestamp=(RETRIEVED_AT + timedelta(microseconds=1)),
            ),
        )

    loader.assert_not_called()


@pytest.mark.parametrize(
    "invalid_request",
    [None, True, "2024_4_race", 123],
)
def test_invalid_request(
    acquisition,
    loader,
    invalid_request,
):
    with pytest.raises(FastF1SnapshotAcquisitionError):
        acquisition.acquire(invalid_request)

    loader.assert_not_called()


def test_invalid_loader(tmp_path):
    with pytest.raises(FastF1SnapshotAcquisitionError):
        FastF1SnapshotAcquisition(
            tmp_path / "raw",
            loader=None,
        )


@pytest.mark.parametrize(
    "invalid_data",
    [None, {}, "invalid", 123],
)
def test_invalid_loader_result(
    acquisition,
    request_data,
    loader,
    invalid_data,
):
    publish(acquisition)

    loader.return_value = invalid_data

    with pytest.raises(FastF1SnapshotAcquisitionError):
        acquisition.acquire(request_data)


@pytest.mark.parametrize(
    "wrong_request",
    [
        FastF1SessionRequest(2024, 5),
        FastF1SessionRequest(2025, 4),
    ],
)
def test_race_identity_mismatch(
    acquisition,
    request_data,
    session_data,
    loader,
    wrong_request,
):
    publish(acquisition)

    loader.return_value = replace(
        session_data,
        request=wrong_request,
    )

    with pytest.raises(
        FastF1SnapshotAcquisitionError,
        match="race identity",
    ):
        acquisition.acquire(request_data)


@pytest.mark.parametrize(
    "offset",
    [-1, 1, 1000000],
)
def test_retrieval_timestamp_mismatch(
    acquisition,
    request_data,
    session_data,
    loader,
    offset,
):
    publish(acquisition)

    loader.return_value = replace(
        session_data,
        retrieved_at=(RETRIEVED_AT + timedelta(microseconds=offset)),
    )

    with pytest.raises(
        FastF1SnapshotAcquisitionError,
        match="retrieval timestamp",
    ):
        acquisition.acquire(request_data)


def test_session_type_mismatch(
    acquisition,
    request_data,
    session_data,
    loader,
):
    publish(acquisition)

    loader.return_value = replace(
        session_data,
        session_name="Qualifying",
    )

    with pytest.raises(FastF1SnapshotAcquisitionError):
        acquisition.acquire(request_data)


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        OSError,
    ],
)
def test_loader_failure_preserves_cause(
    acquisition,
    request_data,
    loader,
    error_type,
):
    publish(acquisition)

    original = error_type("Snapshot validation failed")

    loader.side_effect = original

    with pytest.raises(FastF1SnapshotAcquisitionError) as exc_info:
        acquisition.acquire(request_data)

    assert exc_info.value.__cause__ is original

    loader.assert_called_once()


@pytest.mark.parametrize(
    "error_type",
    [KeyboardInterrupt, SystemExit],
)
def test_interrupt_is_not_wrapped(
    acquisition,
    request_data,
    loader,
    error_type,
):
    publish(acquisition)

    original = error_type()

    loader.side_effect = original

    with pytest.raises(error_type) as exc_info:
        acquisition.acquire(request_data)

    assert exc_info.value is original


def test_corrupt_latest_never_falls_back(
    acquisition,
    request_data,
    loader,
):
    publish(
        acquisition,
        RETRIEVED_AT - timedelta(hours=1),
    )

    latest = publish(acquisition)

    loader.side_effect = RuntimeError("Checksum mismatch")

    with pytest.raises(FastF1SnapshotAcquisitionError):
        acquisition.acquire(request_data)

    loader.assert_called_once_with(latest)


def test_no_provider_or_network_calls(
    acquisition,
    request_data,
    monkeypatch,
):
    publish(acquisition)

    forbidden = Mock(side_effect=AssertionError("Offline acquisition attempted provider access."))

    monkeypatch.setattr(
        "fastf1.get_session",
        forbidden,
    )

    monkeypatch.setattr(
        "fastf1.set_auth_method",
        forbidden,
    )

    monkeypatch.setattr(
        "fastf1.Cache.configure",
        forbidden,
    )

    monkeypatch.setattr(
        "requests.sessions.Session.request",
        forbidden,
    )

    monkeypatch.setattr(
        "socket.socket.connect",
        forbidden,
    )

    acquisition.acquire(request_data)

    forbidden.assert_not_called()


def test_repeated_exact_acquisition(
    acquisition,
    request_data,
):
    publish(acquisition)

    selection = SnapshotSelection(
        mode=SnapshotSelectionMode.EXACT,
        timestamp=RETRIEVED_AT,
    )

    first = acquisition.acquire(
        request_data,
        selection,
    )

    second = acquisition.acquire(
        request_data,
        selection,
    )

    assert first.reference == second.reference

    pd.testing.assert_frame_equal(
        first.data.laps,
        second.data.laps,
    )


def test_acquisition_does_not_modify_manifest(
    acquisition,
    request_data,
):
    directory = publish(acquisition)

    manifest = directory / "manifest.json"

    before = manifest.read_bytes()
    modified = manifest.stat().st_mtime_ns

    acquisition.acquire(request_data)

    assert manifest.read_bytes() == before
    assert manifest.stat().st_mtime_ns == modified
