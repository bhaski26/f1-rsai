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
    classify_acquisition_failure,
    is_retryable_failure,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    SnapshotSelection,
    SnapshotSelectionMode,
)
from f1_rsai.data.fastf1_snapshot_errors import (
    FastF1SnapshotAcquisitionError,
    FastF1SnapshotIdentityError,
    FastF1SnapshotMissingError,
    FastF1SnapshotRequestError,
    FastF1SnapshotSelectionError,
    FastF1SnapshotStorageError,
)

ERROR_CASES = [
    (
        FastF1SnapshotMissingError,
        AcquisitionFailureKind.MISSING_DATA,
    ),
    (
        FastF1SnapshotSelectionError,
        AcquisitionFailureKind.CONFIGURATION,
    ),
    (
        FastF1SnapshotRequestError,
        AcquisitionFailureKind.INVALID_REQUEST,
    ),
    (
        FastF1SnapshotIdentityError,
        AcquisitionFailureKind.INVALID_DATA,
    ),
    (
        FastF1SnapshotStorageError,
        AcquisitionFailureKind.STORAGE,
    ),
]


@pytest.fixture
def client(tmp_path):
    return FastF1Client(
        config=FastF1AcquisitionConfig(
            mode=AcquisitionMode.SNAPSHOT_ONLY,
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )


@pytest.fixture
def race_request():
    return FastF1SessionRequest(2024, 4)


@pytest.mark.parametrize(
    "error_type,expected_kind",
    ERROR_CASES,
)
def test_direct_classification(
    error_type,
    expected_kind,
):
    error = error_type("Snapshot failure")

    assert classify_acquisition_failure(error) is expected_kind

    assert not is_retryable_failure(expected_kind)


@pytest.mark.parametrize(
    "error_type,expected_kind",
    ERROR_CASES,
)
def test_wrapped_classification(
    error_type,
    expected_kind,
):
    original = error_type("Snapshot failure")

    wrapper = FastF1SnapshotAcquisitionError("Acquisition failed")

    wrapper.__cause__ = original

    assert classify_acquisition_failure(wrapper) is expected_kind


@pytest.mark.parametrize(
    "error_type,expected_kind",
    ERROR_CASES,
)
def test_unified_classification(
    client,
    race_request,
    monkeypatch,
    error_type,
    expected_kind,
):
    original = error_type("Snapshot failure")

    dispatch = Mock(side_effect=original)

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_snapshot_dispatch.acquire_snapshot",
        dispatch,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(race_request)

    error = exc_info.value

    assert error.kind is expected_kind
    assert error.attempts == 1
    assert not error.retryable
    assert error.__cause__ is original

    dispatch.assert_called_once()


@pytest.mark.parametrize(
    "selection",
    [
        None,
        SnapshotSelection(),
        SnapshotSelection(
            mode=SnapshotSelectionMode.EXACT,
            timestamp=datetime(
                2026,
                4,
                1,
                tzinfo=UTC,
            ),
        ),
        SnapshotSelection(
            mode=SnapshotSelectionMode.AS_OF,
            timestamp=datetime(
                2026,
                4,
                1,
                tzinfo=UTC,
            ),
        ),
    ],
)
def test_real_missing_snapshot(
    client,
    race_request,
    selection,
):
    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(
            race_request,
            selection=selection,
        )

    assert exc_info.value.kind is AcquisitionFailureKind.MISSING_DATA

    assert exc_info.value.attempts == 1
    assert not exc_info.value.retryable

    assert not client.config.raw_dir.exists()
    assert not client.config.cache_dir.exists()


def test_invalid_selection_policy(
    client,
    race_request,
):
    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(
            race_request,
            selection={},
        )

    assert exc_info.value.kind is AcquisitionFailureKind.CONFIGURATION

    assert not exc_info.value.retryable


def test_invalid_storage_structure(
    client,
    race_request,
):
    race_directory = client.config.raw_dir / "2024_4_race"

    race_directory.parent.mkdir(parents=True)

    race_directory.write_text(
        "invalid",
        encoding="utf-8",
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.STORAGE

    assert not exc_info.value.retryable


def test_unknown_failure_not_retried(
    client,
    race_request,
    monkeypatch,
):
    dispatch = Mock(side_effect=RuntimeError("Unexpected internal failure"))

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_snapshot_dispatch.acquire_snapshot",
        dispatch,
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.UNKNOWN

    assert not exc_info.value.retryable
    assert exc_info.value.attempts == 1

    dispatch.assert_called_once()
