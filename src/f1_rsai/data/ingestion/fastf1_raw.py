from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow
import pyarrow.parquet as pq
from filelock import Timeout

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_contract import (
    FastF1ContractError,
    validate_fastf1_table,
)
from f1_rsai.data.fastf1_publication_binding import (
    FastF1PublicationBinding,
)
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
)
from f1_rsai.data.fastf1_storage import (
    FASTF1_RAW_SCHEMA_VERSION,
    FASTF1_TABLE_FILES,
    build_race_key,
    build_snapshot_name,
    calculate_sha256,
    create_race_lock,
)
from f1_rsai.data.validation.fastf1_raw import (
    FastF1RawValidator,
)

__all__ = [
    "FASTF1_RAW_SCHEMA_VERSION",
    "FASTF1_TABLE_FILES",
    "FastF1RawIngestionError",
    "FastF1RawIngestor",
    "calculate_sha256",
]


PublicationCallback = Callable[[Path], None]

PublicationBindingCallback = Callable[
    [FastF1PublicationBinding],
    None,
]

IdentityPublicationCallback = Callable[
    [Path, FastF1PublicationIdentity],
    None,
]


class FastF1RawIngestionError(RuntimeError):
    """Raised when historical snapshot persistence fails."""


class FastF1RawIngestor:
    """Acquire and persist versioned FastF1 session snapshots."""

    def __init__(
        self,
        client: FastF1Client | None = None,
        raw_dir: Path | str = "data/raw/fastf1",
    ) -> None:
        self.client = client if client is not None else FastF1Client()

        self.raw_dir = Path(raw_dir).resolve()

    @staticmethod
    def _get_tables(
        data: FastF1SessionData,
    ) -> dict[str, pd.DataFrame]:
        return {
            "laps": data.laps,
            "weather": data.weather,
            "race_control_messages": data.race_control_messages,
            "results": data.results,
        }

    @staticmethod
    def _write_table(
        table: pd.DataFrame,
        output_path: Path,
    ) -> dict[str, Any]:
        if not isinstance(table, pd.DataFrame):
            raise FastF1RawIngestionError("Snapshot table must be a pandas DataFrame.")

        if table.empty:
            raise FastF1RawIngestionError(f"Cannot persist empty table: {output_path.name}")

        if not table.columns.is_unique:
            raise FastF1RawIngestionError(f"Duplicate columns: {output_path.name}")

        if not all(isinstance(column, str) for column in table.columns):
            raise FastF1RawIngestionError("All snapshot column names must be strings.")

        try:
            validate_fastf1_table(
                output_path.stem,
                table,
            )

        except FastF1ContractError as exc:
            raise FastF1RawIngestionError(f"Provider table contract violation: {exc}") from exc

        table.to_parquet(
            output_path,
            engine="pyarrow",
            compression="zstd",
            index=False,
        )

        parquet_metadata = pq.read_metadata(output_path)

        if parquet_metadata.num_rows != len(table):
            raise FastF1RawIngestionError(f"Persisted row count mismatch: " f"{output_path.name}")

        return {
            "file": output_path.name,
            "row_count": len(table),
            "column_count": len(table.columns),
            "columns": list(table.columns),
            "pandas_dtypes": {str(column): str(dtype) for column, dtype in table.dtypes.items()},
            "missing_values": {
                str(column): int(count) for column, count in table.isna().sum().items()
            },
            "size_bytes": output_path.stat().st_size,
            "sha256": calculate_sha256(output_path),
        }

    @staticmethod
    def _build_manifest(
        data: FastF1SessionData,
        table_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "source": "fastf1",
            "schema_version": FASTF1_RAW_SCHEMA_VERSION,
            "provider_version": data.provider_version,
            "season": data.request.season,
            "round": data.request.round,
            "event_name": data.event_name,
            "session_name": data.session_name,
            "session_date": data.session_date.isoformat(),
            "retrieved_at": (data.retrieved_at.astimezone(UTC).isoformat()),
            "created_at": datetime.now(UTC).isoformat(),
            "request": {
                "season": data.request.season,
                "round": data.request.round,
                "session": "R",
                "laps": True,
                "telemetry": False,
                "weather": True,
                "messages": True,
            },
            "storage": {
                "format": "parquet",
                "compression": "zstd",
                "pandas_version": pd.__version__,
                "pyarrow_version": pyarrow.__version__,
                "index_preserved": False,
            },
            "tables": table_metadata,
        }

    def fetch_and_save(
        self,
        request: FastF1SessionRequest,
    ) -> Path:
        """Fetch a race and persist its provider-level snapshot."""

        return self.save(self.client.fetch_race(request))

    def save(
        self,
        data: FastF1SessionData,
        *,
        before_publication: PublicationCallback | None = None,
        bind_publication: PublicationBindingCallback | None = None,
        before_identity_publication: IdentityPublicationCallback | None = None,
    ) -> Path:
        """Persist a snapshot under an interprocess race lock."""

        if before_publication is not None and not callable(before_publication):
            raise FastF1RawIngestionError("Publication callback must be callable.")

        if before_identity_publication is not None and not callable(before_identity_publication):
            raise FastF1RawIngestionError("Identity publication callback must be callable.")

        if bind_publication is not None and not callable(bind_publication):
            raise FastF1RawIngestionError("Publication binding callback must be callable.")

        if data.retrieved_at.utcoffset() is None:
            raise FastF1RawIngestionError("Retrieval timestamp must be timezone-aware.")

        race_key = build_race_key(
            data.request.season,
            data.request.round,
        )

        snapshot_name = build_snapshot_name(data.retrieved_at)

        race_dir = self.raw_dir / race_key
        acquisition_dir = race_dir / snapshot_name

        try:
            race_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            if race_dir.is_symlink() or not race_dir.is_dir():
                raise FastF1RawIngestionError(f"Unsafe race directory: {race_dir}")

            with create_race_lock(race_dir):
                return self._save_locked(
                    data,
                    race_dir,
                    acquisition_dir,
                    before_publication=before_publication,
                    bind_publication=bind_publication,
                    before_identity_publication=before_identity_publication,
                )

        except Timeout as exc:
            raise FastF1RawIngestionError(
                f"Snapshot lock acquisition timed out: " f"{race_key}"
            ) from exc

        except FastF1RawIngestionError:
            raise

        except Exception as exc:
            raise FastF1RawIngestionError(
                f"Failed to persist FastF1 snapshot: " f"{race_key}"
            ) from exc

    def _save_locked(
        self,
        data: FastF1SessionData,
        race_dir: Path,
        acquisition_dir: Path,
        *,
        before_publication: PublicationCallback | None = None,
        bind_publication: PublicationBindingCallback | None = None,
        before_identity_publication: IdentityPublicationCallback | None = None,
    ) -> Path:
        """Validate and publish while holding the race lock."""

        if acquisition_dir.exists() or acquisition_dir.is_symlink():
            raise FastF1RawIngestionError(f"Snapshot already exists: {acquisition_dir}")

        temporary_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{acquisition_dir.name}_",
                dir=race_dir,
            )
        )

        try:
            original_tables = self._get_tables(data)

            table_metadata: dict[str, Any] = {}

            for name, table in original_tables.items():
                output_path = temporary_dir / FASTF1_TABLE_FILES[name]

                table_metadata[name] = self._write_table(
                    table,
                    output_path,
                )

            manifest = self._build_manifest(
                data,
                table_metadata,
            )

            manifest_path = temporary_dir / "manifest.json"

            manifest_path.write_text(
                json.dumps(
                    manifest,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )

            validated = FastF1RawValidator().validate_and_load(
                temporary_dir,
                check_directory_identity=False,
            )

            for name, original_table in original_tables.items():
                try:
                    pd.testing.assert_frame_equal(
                        validated.tables[name],
                        original_table.reset_index(drop=True),
                        check_dtype=True,
                        check_exact=True,
                    )

                except AssertionError as exc:
                    raise FastF1RawIngestionError(
                        f"Exact DataFrame round-trip failed: " f"{FASTF1_TABLE_FILES[name]}"
                    ) from exc

            if acquisition_dir.exists() or acquisition_dir.is_symlink():
                raise FastF1RawIngestionError(f"Snapshot already exists: {acquisition_dir}")

            # The destination has been checked while holding
            # the race lock. Persist publication intent before
            # making the validated snapshot visible.
            identity = FastF1PublicationIdentity.from_directory(temporary_dir)

            binding = None

            if bind_publication is not None:
                binding = FastF1PublicationBinding.capture(
                    temporary_dir,
                    acquisition_dir,
                )

                bind_publication(binding)

            if before_publication is not None:
                before_publication(acquisition_dir)

            if binding is not None:
                binding.verify_staging()

            if before_identity_publication is not None:
                before_identity_publication(
                    acquisition_dir,
                    identity,
                )

            identity.verify(temporary_dir)

            if acquisition_dir.exists() or acquisition_dir.is_symlink():
                raise FastF1RawIngestionError(
                    f"Publication destination changed: " f"{acquisition_dir}"
                )

            temporary_dir.rename(acquisition_dir)

            return acquisition_dir

        except BaseException as exc:
            try:
                if temporary_dir.exists():
                    shutil.rmtree(temporary_dir)

            except OSError as cleanup_error:
                exc.add_note(
                    f"Snapshot staging cleanup failed: " f"{temporary_dir}: {cleanup_error}"
                )

            raise
