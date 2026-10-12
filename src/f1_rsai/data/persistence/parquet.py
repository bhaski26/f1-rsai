from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from f1_rsai.data.canonical import CanonicalLapRecord

SCHEMA_VERSION = "1.0.0"
DATA_FILE_NAME = "laps.parquet"
MANIFEST_FILE_NAME = "manifest.json"

CANONICAL_COLUMNS = [
    "season",
    "round",
    "driver_id",
    "lap_number",
    "lap_time_seconds",
    "position",
    "source",
    "source_record_id",
    "retrieved_at",
    "quality_flag",
]

PARQUET_SCHEMA = pa.schema(
    [
        pa.field("season", pa.int64(), nullable=False),
        pa.field("round", pa.int64(), nullable=False),
        pa.field("driver_id", pa.string(), nullable=False),
        pa.field("lap_number", pa.int64(), nullable=False),
        pa.field("lap_time_seconds", pa.float64(), nullable=True),
        pa.field("position", pa.int64(), nullable=True),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_record_id", pa.string(), nullable=False),
        pa.field("retrieved_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("quality_flag", pa.string(), nullable=False),
    ]
)


class CanonicalDatasetError(ValueError):
    """Raised when a canonical dataset is invalid or inconsistent."""


def _logical_key(record: CanonicalLapRecord) -> tuple[int, int, str, int]:
    """Return the logical key identifying one driver's lap."""

    return (
        record.season,
        record.round,
        record.driver_id,
        record.lap_number,
    )


def _validate_records(
    records: list[CanonicalLapRecord],
) -> None:
    """Validate records before they are persisted."""

    if not records:
        raise CanonicalDatasetError("Cannot persist an empty canonical dataset.")

    seen_keys: set[tuple[int, int, str, int]] = set()

    for record in records:
        key = _logical_key(record)

        if key in seen_keys:
            raise CanonicalDatasetError(f"Duplicate canonical lap key: {key}")

        seen_keys.add(key)


def _sha256_file(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _records_to_table(
    records: list[CanonicalLapRecord],
) -> pa.Table:
    """Convert canonical records into a typed Arrow table."""

    rows: list[dict[str, Any]] = []

    for record in records:
        row = record.model_dump(mode="json")

        # Arrow uses a native UTC timestamp rather than a string.
        row["retrieved_at"] = record.retrieved_at.astimezone(UTC)

        # Persist enum values, not Python enum representations.
        row["quality_flag"] = record.quality_flag.value

        rows.append({column: row[column] for column in CANONICAL_COLUMNS})

    table = pa.Table.from_pylist(
        rows,
        schema=PARQUET_SCHEMA,
    )

    return table


def write_canonical_laps(
    records: list[CanonicalLapRecord],
    output_dir: str | Path,
    *,
    source_acquisition: str,
    canonicalization_version: str = "0.1.0",
) -> dict[str, Any]:
    """Persist canonical laps and generate a dataset manifest.

    The output directory must not already exist. This avoids
    accidentally overwriting a previous dataset version.
    """

    _validate_records(records)

    if not source_acquisition.strip():
        raise CanonicalDatasetError("source_acquisition must not be empty.")

    if not canonicalization_version.strip():
        raise CanonicalDatasetError("canonicalization_version must not be empty.")

    destination = Path(output_dir)

    if destination.exists():
        raise CanonicalDatasetError(f"Output directory already exists: {destination}")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Build artifacts in a temporary sibling directory so an
    # incomplete write does not appear as a completed dataset.
    temporary_dir = destination.parent / (f".{destination.name}.tmp")

    if temporary_dir.exists():
        raise CanonicalDatasetError(
            f"Temporary output directory already exists: " f"{temporary_dir}"
        )

    temporary_dir.mkdir()

    try:
        parquet_path = temporary_dir / DATA_FILE_NAME

        table = _records_to_table(records)

        pq.write_table(
            table,
            parquet_path,
            compression="zstd",
        )

        manifest: dict[str, Any] = {
            "dataset_name": destination.name,
            "schema_version": SCHEMA_VERSION,
            "canonicalization_version": canonicalization_version,
            "source": "jolpica",
            "source_acquisition": source_acquisition,
            "created_at": datetime.now(UTC).isoformat(),
            "record_count": table.num_rows,
            "columns": CANONICAL_COLUMNS,
            "data_file": DATA_FILE_NAME,
            "data_file_sha256": _sha256_file(parquet_path),
        }

        manifest_path = temporary_dir / MANIFEST_FILE_NAME

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        # Refuse to overwrite an existing dataset.
        if destination.exists():
            raise CanonicalDatasetError(f"Output directory already exists: {destination}")

        temporary_dir.rename(destination)

        return manifest

    except Exception:
        # Remove only the temporary directory created by this call.
        if temporary_dir.exists():
            import shutil

            shutil.rmtree(temporary_dir)

        raise


def read_canonical_laps(
    dataset_dir: str | Path,
) -> list[CanonicalLapRecord]:
    """Load a canonical dataset after verifying its manifest.

    Checks the manifest, checksum, Parquet schema, record count,
    and logical-key uniqueness before returning records.
    """

    directory = Path(dataset_dir)
    manifest_path = directory / MANIFEST_FILE_NAME
    parquet_path = directory / DATA_FILE_NAME

    if not manifest_path.is_file():
        raise CanonicalDatasetError(f"Missing dataset manifest: {manifest_path}")

    if not parquet_path.is_file():
        raise CanonicalDatasetError(f"Missing Parquet dataset: {parquet_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CanonicalDatasetError("Dataset manifest is not valid JSON.") from exc

    if not isinstance(manifest, dict):
        raise CanonicalDatasetError("Dataset manifest must contain a JSON object.")

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise CanonicalDatasetError("Unsupported canonical dataset schema version.")

    if manifest.get("data_file") != DATA_FILE_NAME:
        raise CanonicalDatasetError("Manifest data_file does not match the expected file.")

    expected_checksum = manifest.get("data_file_sha256")

    if not isinstance(expected_checksum, str):
        raise CanonicalDatasetError("Manifest is missing a valid data-file checksum.")

    actual_checksum = _sha256_file(parquet_path)

    if actual_checksum != expected_checksum:
        raise CanonicalDatasetError("Parquet SHA-256 checksum does not match the manifest.")

    try:
        table = pq.read_table(parquet_path)
    except (pa.ArrowException, OSError) as exc:
        raise CanonicalDatasetError("Unable to read the Parquet dataset.") from exc

    if not table.schema.equals(
        PARQUET_SCHEMA,
        check_metadata=False,
    ):
        raise CanonicalDatasetError("Parquet schema does not match the canonical schema.")

    if manifest.get("columns") != CANONICAL_COLUMNS:
        raise CanonicalDatasetError("Manifest columns do not match the canonical schema.")

    if manifest.get("record_count") != table.num_rows:
        raise CanonicalDatasetError("Manifest record_count does not match the dataset.")

    records: list[CanonicalLapRecord] = []

    for row in table.to_pylist():
        try:
            records.append(CanonicalLapRecord.model_validate(row))
        except Exception as exc:
            raise CanonicalDatasetError(
                "Parquet contains an invalid canonical lap record."
            ) from exc

    _validate_records(records)

    return records
