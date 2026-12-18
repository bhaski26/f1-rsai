from pathlib import Path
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
)
from f1_rsai.data.ingestion.fastf1_reader import (
    FastF1SnapshotReader,
    FastF1SnapshotReadError,
)
from f1_rsai.data.validation.fastf1_raw import (
    FastF1RawStorageError,
    FastF1RawValidationError,
    FastF1RawValidator,
)


def test_storage_error_preserves_compatibility():
    assert issubclass(
        FastF1RawStorageError,
        FastF1RawValidationError,
    )


@pytest.mark.parametrize(
    "error,kind",
    [
        (
            FastF1RawValidationError("Invalid checksum"),
            AcquisitionFailureKind.INVALID_DATA,
        ),
        (
            FastF1RawStorageError("Permission denied"),
            AcquisitionFailureKind.STORAGE,
        ),
    ],
)
def test_direct_classification(error, kind):
    assert classify_acquisition_failure(error) is kind


@pytest.mark.parametrize(
    "error,kind",
    [
        (
            FastF1RawValidationError("Invalid manifest"),
            AcquisitionFailureKind.INVALID_DATA,
        ),
        (
            FastF1RawStorageError("Unable to read file"),
            AcquisitionFailureKind.STORAGE,
        ),
    ],
)
def test_reader_preserves_classification(
    monkeypatch,
    tmp_path,
    error,
    kind,
):
    reader = FastF1SnapshotReader()

    monkeypatch.setattr(
        reader.validator,
        "validate_and_load",
        Mock(side_effect=error),
    )

    with pytest.raises(FastF1SnapshotReadError) as exc_info:
        reader.read(tmp_path)

    assert exc_info.value.__cause__ is error

    assert classify_acquisition_failure(exc_info.value) is kind


@pytest.mark.parametrize(
    "content",
    [
        b"{",
        b"[]",
        b"null",
        b"\xff",
        b'{"season":2024,"season":2025}',
        b'{"value":NaN}',
    ],
)
def test_invalid_manifest_content(
    tmp_path,
    content,
):
    path = tmp_path / "manifest.json"

    path.write_bytes(content)

    with pytest.raises(FastF1RawValidationError) as exc_info:
        FastF1RawValidator._read_manifest(path)

    assert not isinstance(
        exc_info.value,
        FastF1RawStorageError,
    )

    assert classify_acquisition_failure(exc_info.value) is AcquisitionFailureKind.INVALID_DATA


def test_manifest_read_permission_failure(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        Path,
        "read_text",
        Mock(side_effect=PermissionError("Denied")),
    )

    with pytest.raises(FastF1RawStorageError) as exc_info:
        FastF1RawValidator._read_manifest(tmp_path / "manifest.json")

    assert classify_acquisition_failure(exc_info.value) is AcquisitionFailureKind.STORAGE


def test_missing_manifest_read_failure(tmp_path):
    with pytest.raises(FastF1RawStorageError):
        FastF1RawValidator._read_manifest(tmp_path / "missing.json")


def test_real_corrupt_snapshot_reader(tmp_path):
    snapshot = tmp_path / "2024_4_race" / "retrieved_20261215T074806000729Z"

    snapshot.mkdir(parents=True)

    (snapshot / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    reader = FastF1SnapshotReader()

    with pytest.raises(FastF1SnapshotReadError) as exc_info:
        reader.read(snapshot)

    assert classify_acquisition_failure(exc_info.value) is AcquisitionFailureKind.INVALID_DATA


def test_unified_corrupt_snapshot_classification(
    tmp_path,
):
    raw_dir = tmp_path / "raw"

    snapshot = raw_dir / "2024_4_race" / "retrieved_20261215T074806000729Z"

    snapshot.mkdir(parents=True)

    manifest = snapshot / "manifest.json"

    manifest.write_text(
        "{}",
        encoding="utf-8",
    )

    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            mode=AcquisitionMode.SNAPSHOT_ONLY,
            cache_dir=tmp_path / "cache",
            raw_dir=raw_dir,
        )
    )

    with pytest.raises(FastF1ClientError) as exc_info:
        client.fetch_race(FastF1SessionRequest(2024, 4))

    error = exc_info.value

    assert error.kind is AcquisitionFailureKind.INVALID_DATA
    assert error.retryable is False
    assert error.attempts == 1

    assert manifest.read_text(encoding="utf-8") == "{}"
    assert not (tmp_path / "cache").exists()
