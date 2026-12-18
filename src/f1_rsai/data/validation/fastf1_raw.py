from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from f1_rsai.data.fastf1_contract import (
    FastF1ContractError,
    validate_fastf1_table,
)
from f1_rsai.data.fastf1_storage import (
    FASTF1_RAW_SCHEMA_VERSION,
    FASTF1_TABLE_FILES,
    build_race_key,
    build_snapshot_name,
)


class FastF1RawValidationError(ValueError):
    """Raised when a historical snapshot fails validation."""


class FastF1RawStorageError(FastF1RawValidationError):
    """Raised when snapshot storage cannot be accessed."""


@dataclass(frozen=True, slots=True)
class ValidatedFastF1Snapshot:
    """Validated manifest, provider tables and integrity report."""

    manifest: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    report: dict[str, Any]


def reject_duplicate_json_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    """Reject duplicate keys in JSON metadata."""

    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise FastF1RawValidationError(f"Duplicate JSON key: {key}")

        result[key] = value

    return result


def reject_invalid_json_constant(value: str) -> Any:
    """Reject non-standard JSON numeric constants."""

    raise FastF1RawValidationError(f"Invalid JSON constant: {value}")


class FastF1RawValidator:
    """Validate and load persisted FastF1 snapshots."""

    @staticmethod
    def _require(
        condition: bool,
        message: str,
    ) -> None:
        if not condition:
            raise FastF1RawValidationError(message)

    @staticmethod
    def _read_manifest(
        path: Path,
    ) -> dict[str, Any]:
        try:
            manifest = json.loads(
                path.read_text(encoding="utf-8"),
                object_pairs_hook=reject_duplicate_json_keys,
                parse_constant=reject_invalid_json_constant,
            )

        except FastF1RawValidationError:
            raise

        except OSError as exc:
            raise FastF1RawStorageError("Unable to read snapshot manifest.") from exc

        except ValueError as exc:
            raise FastF1RawValidationError("Unable to read snapshot manifest.") from exc

        if not isinstance(manifest, dict):
            raise FastF1RawValidationError("Manifest must be a JSON object.")

        return manifest

    def _validate_manifest(
        self,
        manifest: dict[str, Any],
    ) -> None:
        required_fields = {
            "source",
            "schema_version",
            "provider_version",
            "season",
            "round",
            "event_name",
            "session_name",
            "session_date",
            "retrieved_at",
            "created_at",
            "request",
            "storage",
            "tables",
        }

        missing = required_fields.difference(manifest)

        self._require(
            not missing,
            f"Missing manifest fields: {sorted(missing)}",
        )

        self._require(
            manifest["source"] == "fastf1",
            "Invalid snapshot source.",
        )

        self._require(
            manifest["schema_version"] == FASTF1_RAW_SCHEMA_VERSION,
            "Unsupported snapshot schema version.",
        )

        self._require(
            type(manifest["season"]) is int
            and 2018 <= manifest["season"] <= datetime.now(UTC).year,
            "Invalid season.",
        )

        self._require(
            type(manifest["round"]) is int and manifest["round"] >= 1,
            "Invalid race round.",
        )

        for field in (
            "event_name",
            "provider_version",
        ):
            self._require(
                isinstance(manifest[field], str) and bool(manifest[field].strip()),
                f"Invalid manifest field: {field}",
            )

        self._require(
            manifest["session_name"] == "Race",
            "Invalid session name.",
        )

        expected_request = {
            "season": manifest["season"],
            "round": manifest["round"],
            "session": "R",
            "laps": True,
            "telemetry": False,
            "weather": True,
            "messages": True,
        }

        self._require(
            isinstance(manifest["request"], dict),
            "Invalid acquisition request metadata.",
        )

        self._require(
            manifest["request"] == expected_request,
            "Acquisition request metadata mismatch.",
        )

        for key, expected_value in expected_request.items():
            self._require(
                type(manifest["request"][key]) is type(expected_value),
                f"Invalid request metadata type: {key}",
            )

        storage = manifest["storage"]

        self._require(
            isinstance(storage, dict),
            "Invalid storage metadata.",
        )

        self._require(
            storage.get("format") == "parquet",
            "Unsupported storage format.",
        )

        self._require(
            storage.get("compression") == "zstd",
            "Unsupported storage compression.",
        )

        self._require(
            storage.get("index_preserved") is False,
            "Unexpected index preservation policy.",
        )

        for field in (
            "pandas_version",
            "pyarrow_version",
        ):
            self._require(
                isinstance(storage.get(field), str) and bool(storage[field].strip()),
                f"Invalid storage version: {field}",
            )

        try:
            session_date = datetime.fromisoformat(manifest["session_date"])

            retrieved_at = datetime.fromisoformat(manifest["retrieved_at"])

            created_at = datetime.fromisoformat(manifest["created_at"])

        except (TypeError, ValueError) as exc:
            raise FastF1RawValidationError("Invalid manifest timestamps.") from exc

        self._require(
            session_date.year == manifest["season"],
            "Session date does not match season.",
        )

        self._require(
            retrieved_at.utcoffset() is not None,
            "Retrieval timestamp must be timezone-aware.",
        )

        self._require(
            created_at.utcoffset() is not None,
            "Creation timestamp must be timezone-aware.",
        )

        self._require(
            created_at >= retrieved_at,
            "Creation timestamp precedes retrieval.",
        )

        self._require(
            isinstance(manifest["tables"], dict),
            "Invalid table metadata.",
        )

        self._require(
            set(manifest["tables"]) == set(FASTF1_TABLE_FILES),
            "Unexpected snapshot table inventory.",
        )

    def _validate_parquet_storage(
        self,
        payload: bytes,
        name: str,
    ) -> None:
        """Verify physical Parquet compression and index metadata."""

        try:
            parquet_metadata = pq.read_metadata(BytesIO(payload))

        except Exception as exc:
            raise FastF1RawValidationError(f"Unable to read Parquet table: {name}") from exc

        for row_group_index in range(parquet_metadata.num_row_groups):
            row_group = parquet_metadata.row_group(row_group_index)

            for column_index in range(row_group.num_columns):
                column = row_group.column(column_index)

                self._require(
                    column.compression == "ZSTD",
                    f"Parquet compression mismatch: {name}",
                )

        file_metadata = parquet_metadata.metadata or {}

        pandas_metadata = file_metadata.get(b"pandas")

        self._require(
            isinstance(pandas_metadata, bytes),
            f"Missing pandas storage metadata: {name}",
        )

        try:
            decoded_metadata = json.loads(
                bytes(pandas_metadata or b""),
                object_pairs_hook=reject_duplicate_json_keys,
                parse_constant=reject_invalid_json_constant,
            )

        except (TypeError, ValueError) as exc:
            raise FastF1RawValidationError(f"Invalid pandas storage metadata: {name}") from exc

        self._require(
            isinstance(decoded_metadata, dict),
            f"Invalid pandas storage metadata: {name}",
        )

        self._require(
            decoded_metadata.get("index_columns") == [],
            f"Unexpected persisted index: {name}",
        )

    def _validate_table(
        self,
        acquisition_dir: Path,
        name: str,
        metadata: dict[str, Any],
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        self._require(
            isinstance(metadata, dict),
            f"Invalid table metadata: {name}",
        )

        required_fields = {
            "file",
            "row_count",
            "column_count",
            "columns",
            "pandas_dtypes",
            "missing_values",
            "size_bytes",
            "sha256",
        }

        self._require(
            required_fields.issubset(metadata),
            f"Missing table metadata: {name}",
        )

        expected_file = FASTF1_TABLE_FILES[name]

        self._require(
            metadata["file"] == expected_file,
            f"Unexpected table filename: {name}",
        )

        path = acquisition_dir / expected_file

        self._require(
            path.is_file() and not path.is_symlink(),
            f"Missing or unsafe table file: {name}",
        )

        try:
            payload = path.read_bytes()

        except OSError as exc:
            raise FastF1RawStorageError(f"Unable to read table file: {name}") from exc

        self._require(
            type(metadata["size_bytes"]) is int
            and metadata["size_bytes"] > 0
            and len(payload) == metadata["size_bytes"],
            f"File size mismatch: {name}",
        )

        actual_checksum = hashlib.sha256(payload).hexdigest()

        self._require(
            actual_checksum == metadata["sha256"],
            f"Checksum mismatch: {name}",
        )

        self._validate_parquet_storage(
            payload,
            name,
        )

        try:
            table = pd.read_parquet(
                BytesIO(payload),
                engine="pyarrow",
            )

        except Exception as exc:
            raise FastF1RawValidationError(f"Unable to read Parquet table: {name}") from exc

        self._require(
            type(metadata["row_count"]) is int
            and metadata["row_count"] > 0
            and len(table) == metadata["row_count"],
            f"Row count mismatch: {name}",
        )

        self._require(
            type(metadata["column_count"]) is int
            and metadata["column_count"] > 0
            and len(table.columns) == metadata["column_count"],
            f"Column count mismatch: {name}",
        )

        self._require(
            table.columns.is_unique,
            f"Duplicate columns: {name}",
        )

        self._require(
            list(table.columns) == metadata["columns"],
            f"Column names or ordering mismatch: {name}",
        )

        self._require(
            isinstance(table.index, pd.RangeIndex)
            and table.index.equals(pd.RangeIndex(len(table))),
            f"Unexpected DataFrame index: {name}",
        )

        missing_metadata = metadata["missing_values"]

        self._require(
            isinstance(missing_metadata, dict),
            f"Invalid missing-value metadata: {name}",
        )

        self._require(
            all(
                type(count) is int and 0 <= count <= len(table)
                for count in missing_metadata.values()
            ),
            f"Invalid missing-value count: {name}",
        )

        actual_missing_values = {
            str(column): int(count) for column, count in table.isna().sum().items()
        }

        self._require(
            actual_missing_values == missing_metadata,
            f"Missing-value counts mismatch: {name}",
        )

        actual_dtypes = {str(column): str(dtype) for column, dtype in table.dtypes.items()}

        self._require(
            actual_dtypes == metadata["pandas_dtypes"],
            f"Data type mismatch: {name}",
        )

        try:
            validate_fastf1_table(
                name,
                table,
            )

        except FastF1ContractError as exc:
            raise FastF1RawValidationError(
                f"Provider table contract violation: {name}: {exc}"
            ) from exc

        report = {
            "file": expected_file,
            "row_count": len(table),
            "column_count": len(table.columns),
            "size_bytes": len(payload),
            "checksum_verified": True,
            "missing_values_verified": True,
            "dtypes_verified": True,
            "provider_contract_verified": True,
            "compression_verified": True,
            "index_policy_verified": True,
        }

        return table, report

    def _validate_directory_identity(
        self,
        acquisition_dir: Path,
        manifest: dict[str, Any],
    ) -> None:
        expected_parent = build_race_key(
            manifest["season"],
            manifest["round"],
        )

        retrieved_at = datetime.fromisoformat(manifest["retrieved_at"])

        expected_name = build_snapshot_name(retrieved_at)

        self._require(
            acquisition_dir.parent.name == expected_parent,
            "Snapshot race directory identity mismatch.",
        )

        self._require(
            acquisition_dir.name == expected_name,
            "Snapshot acquisition directory identity mismatch.",
        )

    def validate_and_load(
        self,
        acquisition_dir: Path | str,
        *,
        check_directory_identity: bool = True,
    ) -> ValidatedFastF1Snapshot:
        """Validate and decode each snapshot table exactly once."""

        acquisition_dir = Path(acquisition_dir)

        self._require(
            acquisition_dir.is_dir(),
            "Snapshot directory does not exist.",
        )

        self._require(
            not acquisition_dir.is_symlink(),
            "Unsafe snapshot directory.",
        )

        manifest_path = acquisition_dir / "manifest.json"

        self._require(
            manifest_path.is_file() and not manifest_path.is_symlink(),
            "Missing or unsafe snapshot manifest.",
        )

        manifest = self._read_manifest(manifest_path)

        self._validate_manifest(manifest)

        if check_directory_identity:
            self._validate_directory_identity(
                acquisition_dir,
                manifest,
            )

        expected_files = {
            "manifest.json",
            *FASTF1_TABLE_FILES.values(),
        }

        try:
            actual_files = {path.name for path in acquisition_dir.iterdir()}

        except OSError as exc:
            raise FastF1RawStorageError("Unable to inspect snapshot directory.") from exc

        self._require(
            actual_files == expected_files,
            "Unexpected snapshot file inventory.",
        )

        tables: dict[str, pd.DataFrame] = {}
        validated_tables: dict[str, dict[str, Any]] = {}

        for name in FASTF1_TABLE_FILES:
            table, table_report = self._validate_table(
                acquisition_dir,
                name,
                manifest["tables"][name],
            )

            tables[name] = table
            validated_tables[name] = table_report

        report = {
            "valid": True,
            "source": manifest["source"],
            "schema_version": manifest["schema_version"],
            "season": manifest["season"],
            "round": manifest["round"],
            "event_name": manifest["event_name"],
            "table_count": len(validated_tables),
            "total_records": sum(table["row_count"] for table in validated_tables.values()),
            "total_table_bytes": sum(table["size_bytes"] for table in validated_tables.values()),
            "tables": validated_tables,
        }

        return ValidatedFastF1Snapshot(
            manifest=manifest,
            tables=tables,
            report=report,
        )

    def validate(
        self,
        acquisition_dir: Path | str,
        *,
        check_directory_identity: bool = True,
    ) -> dict[str, Any]:
        """Validate a snapshot and return its integrity report."""

        return self.validate_and_load(
            acquisition_dir,
            check_directory_identity=check_directory_identity,
        ).report
