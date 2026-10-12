import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from f1_rsai.data.canonical import (
    CanonicalLapRecord,
    QualityFlag,
)
from f1_rsai.data.persistence.parquet import (
    CanonicalDatasetError,
    read_canonical_laps,
    write_canonical_laps,
)


@pytest.fixture
def sample_records() -> list[CanonicalLapRecord]:
    """Provide representative canonical lap records."""

    retrieved_at = datetime(
        2026,
        9,
        22,
        6,
        1,
        21,
        tzinfo=UTC,
    )

    return [
        CanonicalLapRecord(
            season=2024,
            round=4,
            driver_id="driver_a",
            lap_number=1,
            lap_time_seconds=92.456,
            position=1,
            source="jolpica",
            source_record_id="2024:4:driver_a:1",
            retrieved_at=retrieved_at,
            quality_flag=QualityFlag.VALID,
        ),
        CanonicalLapRecord(
            season=2024,
            round=4,
            driver_id="driver_b",
            lap_number=1,
            lap_time_seconds=None,
            position=None,
            source="jolpica",
            source_record_id="2024:4:driver_b:1",
            retrieved_at=retrieved_at,
            quality_flag=QualityFlag.MISSING,
        ),
    ]


def test_write_and_read_round_trip(
    tmp_path: Path,
    sample_records: list[CanonicalLapRecord],
) -> None:
    destination = tmp_path / "dataset"

    manifest = write_canonical_laps(
        sample_records,
        destination,
        source_acquisition="retrieved_test",
    )

    loaded = read_canonical_laps(destination)

    assert len(loaded) == 2
    assert loaded == sample_records
    assert manifest["record_count"] == 2
    assert (destination / "laps.parquet").is_file()
    assert (destination / "manifest.json").is_file()


def test_missing_values_are_preserved(
    tmp_path: Path,
    sample_records: list[CanonicalLapRecord],
) -> None:
    destination = tmp_path / "dataset"

    write_canonical_laps(
        sample_records,
        destination,
        source_acquisition="retrieved_test",
    )

    loaded = read_canonical_laps(destination)

    missing_record = next(record for record in loaded if record.driver_id == "driver_b")

    assert missing_record.lap_time_seconds is None
    assert missing_record.position is None
    assert missing_record.quality_flag == QualityFlag.MISSING


def test_duplicate_logical_keys_are_rejected(
    tmp_path: Path,
    sample_records: list[CanonicalLapRecord],
) -> None:
    duplicate_records = [
        sample_records[0],
        sample_records[0],
    ]

    with pytest.raises(
        CanonicalDatasetError,
        match="Duplicate canonical lap key",
    ):
        write_canonical_laps(
            duplicate_records,
            tmp_path / "dataset",
            source_acquisition="retrieved_test",
        )


def test_empty_dataset_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        CanonicalDatasetError,
        match="empty canonical dataset",
    ):
        write_canonical_laps(
            [],
            tmp_path / "dataset",
            source_acquisition="retrieved_test",
        )


def test_existing_destination_is_not_overwritten(
    tmp_path: Path,
    sample_records: list[CanonicalLapRecord],
) -> None:
    destination = tmp_path / "dataset"
    destination.mkdir()

    marker = destination / "keep.txt"
    marker.write_text(
        "Do not overwrite",
        encoding="utf-8",
    )

    with pytest.raises(
        CanonicalDatasetError,
        match="already exists",
    ):
        write_canonical_laps(
            sample_records,
            destination,
            source_acquisition="retrieved_test",
        )

    assert marker.read_text(encoding="utf-8") == "Do not overwrite"


def test_checksum_mismatch_is_rejected(
    tmp_path: Path,
    sample_records: list[CanonicalLapRecord],
) -> None:
    destination = tmp_path / "dataset"

    write_canonical_laps(
        sample_records,
        destination,
        source_acquisition="retrieved_test",
    )

    parquet_path = destination / "laps.parquet"
    parquet_path.write_bytes(parquet_path.read_bytes() + b"tampered")

    with pytest.raises(
        CanonicalDatasetError,
        match="checksum",
    ):
        read_canonical_laps(destination)


def test_manifest_record_count_is_validated(
    tmp_path: Path,
    sample_records: list[CanonicalLapRecord],
) -> None:
    destination = tmp_path / "dataset"

    write_canonical_laps(
        sample_records,
        destination,
        source_acquisition="retrieved_test",
    )

    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["record_count"] = 999

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(
        CanonicalDatasetError,
        match="record_count",
    ):
        read_canonical_laps(destination)


def test_missing_manifest_is_rejected(
    tmp_path: Path,
    sample_records: list[CanonicalLapRecord],
) -> None:
    destination = tmp_path / "dataset"

    write_canonical_laps(
        sample_records,
        destination,
        source_acquisition="retrieved_test",
    )

    (destination / "manifest.json").unlink()

    with pytest.raises(
        CanonicalDatasetError,
        match="Missing dataset manifest",
    ):
        read_canonical_laps(destination)


def test_missing_parquet_file_is_rejected(
    tmp_path: Path,
    sample_records: list[CanonicalLapRecord],
) -> None:
    destination = tmp_path / "dataset"

    write_canonical_laps(
        sample_records,
        destination,
        source_acquisition="retrieved_test",
    )

    (destination / "laps.parquet").unlink()

    with pytest.raises(
        CanonicalDatasetError,
        match="Missing Parquet dataset",
    ):
        read_canonical_laps(destination)
