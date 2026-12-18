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
)

RETRIEVED_AT = datetime(2026, 12, 15, 13, 24, 39, tzinfo=UTC)


@pytest.fixture
def replay(tmp_path):
    request = FastF1SessionRequest(2024, 4)

    data = FastF1SessionData(
        request=request,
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

    loader = Mock(return_value=data)

    acquisition = FastF1SnapshotAcquisition(
        tmp_path / "raw",
        loader=loader,
    )

    directory = acquisition.catalog.race_directory(2024, 4) / (
        "retrieved_" + RETRIEVED_AT.strftime(SNAPSHOT_TIMESTAMP_FORMAT)
    )

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    reference = acquisition.catalog.select(2024, 4)

    return acquisition, reference, loader, data


def test_exact_reference_replay(replay):
    acquisition, reference, loader, data = replay

    result = acquisition.acquire_exact(reference)

    assert result.reference == reference
    assert result.data is data

    loader.assert_called_once_with(reference.directory)


def test_repeated_reference_replay(replay):
    acquisition, reference, loader, _ = replay

    first = acquisition.acquire_exact(reference)
    second = acquisition.acquire_exact(reference)

    assert first.reference == second.reference

    pd.testing.assert_frame_equal(
        first.data.laps,
        second.data.laps,
    )

    assert loader.call_count == 2


@pytest.mark.parametrize(
    "value",
    [None, True, "invalid", 123],
)
def test_invalid_reference(replay, value):
    acquisition, _, loader, _ = replay

    with pytest.raises(FastF1SnapshotAcquisitionError):
        acquisition.acquire_exact(value)

    loader.assert_not_called()


def test_foreign_reference_rejected(replay):
    acquisition, reference, loader, _ = replay

    foreign = replace(
        reference,
        directory=reference.directory.parent / "foreign",
    )

    with pytest.raises(FastF1SnapshotAcquisitionError):
        acquisition.acquire_exact(foreign)

    loader.assert_not_called()


def test_newer_snapshot_does_not_change_replay(replay):
    acquisition, reference, loader, _ = replay

    newer_time = RETRIEVED_AT + timedelta(days=1)

    newer = reference.directory.parent / (
        "retrieved_" + newer_time.strftime(SNAPSHOT_TIMESTAMP_FORMAT)
    )

    newer.mkdir()

    (newer / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    result = acquisition.acquire_exact(reference)

    assert result.reference == reference

    loader.assert_called_once_with(reference.directory)


def test_replay_preserves_retrieval_timestamp(replay):
    acquisition, reference, _, _ = replay

    result = acquisition.acquire_exact(reference)

    assert result.data.retrieved_at == RETRIEVED_AT


def test_replay_preserves_provider_version(replay):
    acquisition, reference, _, _ = replay

    result = acquisition.acquire_exact(reference)

    assert result.data.provider_version == "3.10.0"
