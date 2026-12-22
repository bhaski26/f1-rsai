from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_identity import (
    batch_execution_fingerprint,
    batch_identity_payload,
    canonical_json,
)
from f1_rsai.data.fastf1_batch_intent import (
    AcquisitionIntentStage,
    FastF1AcquisitionIntent,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_checkpoint_provenance import (
    PROVENANCE_TABLE_SQL,
    FastF1CheckpointProvenanceStore,
)
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
)
from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
    normalize_directory_path,
)

CHECKPOINT_SCHEMA_VERSION = 4
REQUEST_IDENTITY_VERSION = 2
DEFAULT_CHECKPOINT_LOCK_TIMEOUT = 60.0

OUTCOME_COLUMNS = """
    season,
    round_number,
    status,
    snapshot_directory,
    failure_kind,
    elapsed_seconds,
    updated_at
"""

TABLE_DEFINITIONS = {
    "snapshot_provenance": PROVENANCE_TABLE_SQL,
    "metadata": """
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """,
    "outcomes": """
        CREATE TABLE outcomes (
            season INTEGER NOT NULL,
            round_number INTEGER NOT NULL,
            status TEXT NOT NULL,
            snapshot_directory TEXT,
            failure_kind TEXT,
            elapsed_seconds REAL NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (season, round_number)
        )
    """,
    "history": """
        CREATE TABLE history (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            season INTEGER NOT NULL,
            round_number INTEGER NOT NULL,
            status TEXT NOT NULL,
            snapshot_directory TEXT,
            failure_kind TEXT,
            elapsed_seconds REAL NOT NULL,
            updated_at TEXT NOT NULL
        )
    """,
    "runtime_state": """
        CREATE TABLE runtime_state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """,
    "acquisition_intents": """
        CREATE TABLE acquisition_intents (
            slot INTEGER PRIMARY KEY CHECK (slot = 1),
            payload TEXT NOT NULL
        )
    """,
}


class FastF1BatchCheckpointError(RuntimeError):
    """Raised when persistent batch state is invalid."""


def batch_request_fingerprint(
    request: FastF1BatchRequest,
) -> str:
    """Calculate a stable request-only identity."""

    if not isinstance(request, FastF1BatchRequest):
        raise FastF1BatchCheckpointError("Invalid batch request.")

    payload = {
        "version": REQUEST_IDENTITY_VERSION,
        "races": [
            {
                "season": race.season,
                "round": race.round,
            }
            for race in request.races
        ],
    }

    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str):
        raise FastF1BatchCheckpointError("Invalid persisted timestamp.")

    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise FastF1BatchCheckpointError("Invalid persisted timestamp.") from exc

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise FastF1BatchCheckpointError("Persisted timestamp must be timezone-aware.")

    return timestamp.astimezone(UTC)


def _normalize_sql(value: str) -> str:
    return " ".join(value.split()).lower()


class FastF1BatchCheckpoint:
    """Transactional storage for resumable batch execution."""

    def __init__(
        self,
        directory: Path | str,
        request: FastF1BatchRequest,
        *,
        config: FastF1BatchConfig | None = None,
    ) -> None:
        if not isinstance(request, FastF1BatchRequest):
            raise FastF1BatchCheckpointError("Invalid batch request.")

        if config is not None and not isinstance(
            config,
            FastF1BatchConfig,
        ):
            raise FastF1BatchCheckpointError("Invalid batch configuration.")

        self.request = request
        self.config = config

        self.provenance_store = FastF1CheckpointProvenanceStore(
            request,
            raw_dir=(Path(config.acquisition.raw_dir) if config is not None else None),
        )

        self.request_fingerprint = batch_request_fingerprint(request)

        self.fingerprint = (
            batch_execution_fingerprint(request, config)
            if config is not None
            else self.request_fingerprint
        )

        self.directory = normalize_directory_path(directory)

        self.database_path = self.directory / f"{self.fingerprint}.sqlite3"

        self.lock_path = self.directory / f"{self.fingerprint}.lock"

        identity = (
            batch_identity_payload(request, config)
            if config is not None
            else {
                "races": [
                    {
                        "season": race.season,
                        "round": race.round,
                    }
                    for race in request.races
                ]
            }
        )

        self._metadata = {
            "schema_version": str(CHECKPOINT_SCHEMA_VERSION),
            "request_fingerprint": self.request_fingerprint,
            "execution_fingerprint": self.fingerprint,
            "identity": canonical_json(identity),
        }

    def _validate_paths(self) -> None:
        ensure_safe_ancestry(self.directory)

        if self.directory.exists() and not self.directory.is_dir():
            raise FastF1BatchCheckpointError("Checkpoint directory is not a directory.")

        paths = (
            self.database_path,
            self.lock_path,
            Path(f"{self.database_path}-journal"),
            Path(f"{self.database_path}-wal"),
            Path(f"{self.database_path}-shm"),
        )

        for path in paths:
            ensure_safe_ancestry(path)

            if path.exists():
                ensure_regular_file(path)

    def _prepare_directory(self) -> None:
        self._validate_paths()

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._validate_paths()

    @contextmanager
    def execution_lock(self) -> Iterator[None]:
        """Serialize execution of this persistent batch."""

        self._prepare_directory()

        lock = FileLock(
            str(self.lock_path),
            timeout=DEFAULT_CHECKPOINT_LOCK_TIMEOUT,
        )

        with lock:
            self._validate_paths()
            yield

    @contextmanager
    def _connection(
        self,
        *,
        create: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        self._prepare_directory()

        mode = "rwc" if create else "rw"
        uri = f"{self.database_path.as_uri()}?mode={mode}"

        with closing(
            sqlite3.connect(
                uri,
                uri=True,
                timeout=30.0,
            )
        ) as connection:
            connection.row_factory = sqlite3.Row

            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA trusted_schema = OFF")
            connection.execute("PRAGMA synchronous = FULL")

            with connection:
                connection.execute("BEGIN IMMEDIATE")
                yield connection

    @staticmethod
    def _validate_schema(
        connection: sqlite3.Connection,
        *,
        legacy: bool = False,
        version_three: bool = False,
    ) -> None:
        rows = connection.execute("""
            SELECT type, name, sql
            FROM sqlite_master
            WHERE name NOT LIKE 'sqlite_%'
            """).fetchall()

        actual = {}

        for row in rows:
            if row["type"] != "table":
                raise FastF1BatchCheckpointError("Unexpected checkpoint database object.")

            if not isinstance(row["sql"], str):
                raise FastF1BatchCheckpointError("Invalid checkpoint schema.")

            actual[row["name"]] = _normalize_sql(row["sql"])

        expected = {
            name: _normalize_sql(sql)
            for name, sql in TABLE_DEFINITIONS.items()
            if (
                not legacy
                or name
                not in (
                    "acquisition_intents",
                    "snapshot_provenance",
                )
            )
            and (not version_three or name != "snapshot_provenance")
        }

        if actual != expected:
            raise FastF1BatchCheckpointError("Checkpoint database schema mismatch.")

    def _validate_metadata(
        self,
        connection: sqlite3.Connection,
        *,
        legacy: bool = False,
        version_three: bool = False,
    ) -> None:
        existing = dict(connection.execute("SELECT key, value FROM metadata").fetchall())

        expected = dict(self._metadata)

        if legacy:
            expected["schema_version"] = "2"

        elif version_three:
            expected["schema_version"] = "3"

        if existing != expected:
            raise FastF1BatchCheckpointError("Checkpoint metadata does not match request.")

    def _validate_database(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        self._validate_schema(connection)
        self._validate_metadata(connection)

    def _migrate_v2(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        """Upgrade an exact version-2 checkpoint atomically."""

        self._validate_schema(
            connection,
            legacy=True,
        )

        self._validate_metadata(
            connection,
            legacy=True,
        )

        for table in ("outcomes", "history"):
            rows = connection.execute(f"SELECT {OUTCOME_COLUMNS} FROM {table}").fetchall()

            for row in rows:
                self._validate_row(row)

        self._read_cooldown(connection)

        connection.execute(TABLE_DEFINITIONS["acquisition_intents"])
        connection.execute(TABLE_DEFINITIONS["snapshot_provenance"])

        connection.execute(
            """
            UPDATE metadata
            SET value = ?
            WHERE key = 'schema_version'
            """,
            (str(CHECKPOINT_SCHEMA_VERSION),),
        )

    def _migrate_v3(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        """Upgrade an exact version-3 checkpoint atomically."""

        self._validate_schema(
            connection,
            version_three=True,
        )

        self._validate_metadata(
            connection,
            version_three=True,
        )

        for table in ("outcomes", "history"):
            rows = connection.execute(f"SELECT {OUTCOME_COLUMNS} FROM {table}").fetchall()

            for row in rows:
                self._validate_row(row)

        self._read_cooldown(connection)
        self._read_intent(connection)

        connection.execute(TABLE_DEFINITIONS["snapshot_provenance"])

        connection.execute(
            """
            UPDATE metadata
            SET value = ?
            WHERE key = 'schema_version'
            """,
            (str(CHECKPOINT_SCHEMA_VERSION),),
        )

    def initialize(self) -> None:
        """Create, migrate, or validate checkpoint storage."""

        with self._connection(create=True) as connection:
            existing = connection.execute("""
                SELECT name
                FROM sqlite_master
                WHERE name NOT LIKE 'sqlite_%'
                """).fetchall()

            if not existing:
                for sql in TABLE_DEFINITIONS.values():
                    connection.execute(sql)

                connection.executemany(
                    """
                    INSERT INTO metadata (key, value)
                    VALUES (?, ?)
                    """,
                    self._metadata.items(),
                )

            elif "metadata" in {row["name"] for row in existing}:
                version = connection.execute("""
                    SELECT value
                    FROM metadata
                    WHERE key = 'schema_version'
                    """).fetchone()

                if version is not None and version[0] == "2":
                    self._migrate_v2(connection)

                elif version is not None and version[0] == "3":
                    self._migrate_v3(connection)

            self._validate_database(connection)

            integrity = connection.execute("PRAGMA quick_check").fetchall()

            if [row[0] for row in integrity] != ["ok"]:
                raise FastF1BatchCheckpointError("Checkpoint database integrity check failed.")

    def _read_intent(
        self,
        connection: sqlite3.Connection,
    ) -> FastF1AcquisitionIntent | None:
        rows = connection.execute("""
            SELECT slot, payload
            FROM acquisition_intents
            """).fetchall()

        if not rows:
            return None

        if len(rows) != 1 or rows[0]["slot"] != 1:
            raise FastF1BatchCheckpointError("Invalid persisted acquisition intent inventory.")

        raw = rows[0]["payload"]

        if not isinstance(raw, str):
            raise FastF1BatchCheckpointError("Invalid persisted acquisition intent.")

        try:
            intent = FastF1AcquisitionIntent.from_payload(json.loads(raw))

            if canonical_json(intent.to_payload()) != raw:
                raise ValueError("Noncanonical acquisition intent.")

        except (TypeError, ValueError) as exc:
            raise FastF1BatchCheckpointError("Invalid persisted acquisition intent.") from exc

        if intent.request not in self.request.races:
            raise FastF1BatchCheckpointError("Acquisition intent does not belong to this batch.")

        previous = connection.execute(
            """
            SELECT status
            FROM outcomes
            WHERE season = ? AND round_number = ?
            """,
            (
                intent.request.season,
                intent.request.round,
            ),
        ).fetchone()

        if previous is not None and previous["status"] in (
            BatchRaceStatus.ACQUIRED.value,
            BatchRaceStatus.REUSED.value,
        ):
            raise FastF1BatchCheckpointError(
                "Successful race has an unresolved acquisition intent."
            )

        return intent

    def load_intent(self) -> FastF1AcquisitionIntent | None:
        """Load the single unfinished acquisition."""

        with self._connection() as connection:
            self._validate_database(connection)

            return self._read_intent(connection)

    def begin_intent(
        self,
        request: FastF1SessionRequest,
    ) -> FastF1AcquisitionIntent:
        """Persist an intent before accessing the provider."""

        if request not in self.request.races:
            raise FastF1BatchCheckpointError("Acquisition request does not belong to this batch.")

        intent = FastF1AcquisitionIntent.begin(request)

        with self._connection() as connection:
            self._validate_database(connection)

            if self._read_intent(connection) is not None:
                raise FastF1BatchCheckpointError("An acquisition intent is already active.")

            connection.execute(
                """
                INSERT INTO acquisition_intents (slot, payload)
                VALUES (1, ?)
                """,
                (canonical_json(intent.to_payload()),),
            )

            # Reject intents for already completed races.
            self._read_intent(connection)

        return intent

    def prepare_publication(
        self,
        intent: FastF1AcquisitionIntent,
        retrieved_at: datetime,
        *,
        manifest_sha256: str | None = None,
    ) -> FastF1AcquisitionIntent:
        """Persist the exact expected snapshot before publication."""

        prepared = intent.prepare_publication(
            retrieved_at,
            manifest_sha256=manifest_sha256,
        )

        with self._connection() as connection:
            self._validate_database(connection)

            if self._read_intent(connection) != intent:
                raise FastF1BatchCheckpointError("Acquisition intent changed unexpectedly.")

            connection.execute(
                """
                UPDATE acquisition_intents
                SET payload = ?
                WHERE slot = 1
                """,
                (canonical_json(prepared.to_payload()),),
            )

        return prepared

    @staticmethod
    def _validate_resolution(
        intent: FastF1AcquisitionIntent,
        outcome: FastF1BatchRaceResult,
    ) -> None:
        if intent.request != outcome.request:
            raise FastF1BatchCheckpointError("Outcome does not match acquisition intent.")

        if outcome.status is BatchRaceStatus.ACQUIRED:
            reference = outcome.reference

            if (
                intent.stage is not AcquisitionIntentStage.PUBLICATION_PENDING
                or reference is None
                or reference.retrieved_at != intent.expected_retrieved_at
                or reference.snapshot_name != intent.expected_snapshot_name
            ):
                raise FastF1BatchCheckpointError("Outcome does not match expected publication.")

            if intent.manifest_sha256 is not None:
                identity = FastF1PublicationIdentity(intent.manifest_sha256)

                try:
                    identity.verify(reference.directory)

                except (OSError, ValueError) as exc:
                    raise FastF1BatchCheckpointError(
                        "Outcome publication identity mismatch."
                    ) from exc

        elif outcome.status is not BatchRaceStatus.FAILED:
            raise FastF1BatchCheckpointError("Invalid acquisition intent resolution.")

    def record(
        self,
        outcome: FastF1BatchRaceResult,
        *,
        cooldown_until: datetime | None = None,
        resolve_intent: FastF1AcquisitionIntent | None = None,
        provenance: FastF1SnapshotProvenance | None = None,
    ) -> None:
        """Atomically persist outcome, history, cooldown and resolution."""

        if not isinstance(outcome, FastF1BatchRaceResult):
            raise FastF1BatchCheckpointError("Invalid race outcome.")

        if outcome.request not in self.request.races:
            raise FastF1BatchCheckpointError("Outcome does not belong to this batch.")

        if cooldown_until is not None:
            if not isinstance(cooldown_until, datetime):
                raise FastF1BatchCheckpointError("Invalid cooldown timestamp.")

            cooldown_until = _parse_timestamp(cooldown_until.isoformat())

        if provenance is not None:
            if not isinstance(
                provenance,
                FastF1SnapshotProvenance,
            ):
                raise FastF1BatchCheckpointError("Invalid outcome provenance.")

            if (
                outcome.reference is None
                or provenance.reference != outcome.reference
                or provenance.request != outcome.request
            ):
                raise FastF1BatchCheckpointError("Outcome provenance does not match snapshot.")

        directory = str(outcome.reference.directory) if outcome.reference is not None else None

        failure = outcome.failure_kind.value if outcome.failure_kind is not None else None

        values = (
            outcome.request.season,
            outcome.request.round,
            outcome.status.value,
            directory,
            failure,
            outcome.elapsed_seconds,
            datetime.now(UTC).isoformat(),
        )

        with self._connection() as connection:
            self._validate_database(connection)

            active = self._read_intent(connection)

            if active != resolve_intent:
                raise FastF1BatchCheckpointError(
                    "Outcome cannot bypass an active acquisition intent."
                )

            if active is not None:
                self._validate_resolution(
                    active,
                    outcome,
                )

            if (
                active is not None
                and active.manifest_sha256 is not None
                and outcome.reference is not None
            ):
                expected_provenance = FastF1SnapshotProvenance(
                    request=outcome.request,
                    retrieved_at=outcome.reference.retrieved_at,
                    directory=outcome.reference.directory,
                    manifest_sha256=active.manifest_sha256,
                )

                if provenance is not None and provenance != expected_provenance:
                    raise FastF1BatchCheckpointError(
                        "Outcome provenance differs from acquisition intent."
                    )

                provenance = expected_provenance

            if provenance is not None:
                self.provenance_store.record(
                    connection,
                    provenance,
                )

            connection.execute(
                """
                INSERT INTO outcomes (
                    season,
                    round_number,
                    status,
                    snapshot_directory,
                    failure_kind,
                    elapsed_seconds,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(season, round_number)
                DO UPDATE SET
                    status = excluded.status,
                    snapshot_directory = excluded.snapshot_directory,
                    failure_kind = excluded.failure_kind,
                    elapsed_seconds = excluded.elapsed_seconds,
                    updated_at = excluded.updated_at
                """,
                values,
            )

            connection.execute(
                """
                INSERT INTO history (
                    season,
                    round_number,
                    status,
                    snapshot_directory,
                    failure_kind,
                    elapsed_seconds,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )

            if cooldown_until is not None:
                existing = self._read_cooldown(connection)

                if existing is None or cooldown_until > existing:
                    connection.execute(
                        """
                        INSERT INTO runtime_state (key, value)
                        VALUES ('cooldown_until', ?)
                        ON CONFLICT(key)
                        DO UPDATE SET value = excluded.value
                        """,
                        (cooldown_until.isoformat(),),
                    )

            if active is not None:
                connection.execute("DELETE FROM acquisition_intents WHERE slot = 1")

            row = connection.execute(
                f"""
                SELECT {OUTCOME_COLUMNS}
                FROM outcomes
                WHERE season = ? AND round_number = ?
                """,
                (
                    outcome.request.season,
                    outcome.request.round,
                ),
            ).fetchone()

            if row is None:
                raise FastF1BatchCheckpointError("Persisted outcome is unavailable.")

            self._validate_row(row)

    @staticmethod
    def _read_cooldown(
        connection: sqlite3.Connection,
    ) -> datetime | None:
        rows = connection.execute("SELECT key, value FROM runtime_state").fetchall()

        if not rows:
            return None

        if len(rows) != 1 or rows[0]["key"] != "cooldown_until":
            raise FastF1BatchCheckpointError("Unexpected checkpoint runtime state.")

        return _parse_timestamp(rows[0]["value"])

    def load_cooldown(self) -> datetime | None:
        """Return the persisted acquisition cooldown."""

        with self._connection() as connection:
            self._validate_database(connection)

            return self._read_cooldown(connection)

    def _validate_row(
        self,
        row: sqlite3.Row,
    ) -> dict[str, object]:
        try:
            request = FastF1SessionRequest(
                season=row["season"],
                round=row["round_number"],
            )

            status = BatchRaceStatus(row["status"])

            failure = (
                AcquisitionFailureKind(row["failure_kind"])
                if row["failure_kind"] is not None
                else None
            )

        except (TypeError, ValueError) as exc:
            raise FastF1BatchCheckpointError("Invalid persisted race outcome.") from exc

        if request not in self.request.races:
            raise FastF1BatchCheckpointError("Checkpoint contains an unexpected race.")

        elapsed = row["elapsed_seconds"]

        if type(elapsed) not in (int, float) or elapsed < 0 or not math.isfinite(elapsed):
            raise FastF1BatchCheckpointError("Invalid persisted elapsed time.")

        _parse_timestamp(row["updated_at"])

        directory = row["snapshot_directory"]

        if status in (
            BatchRaceStatus.ACQUIRED,
            BatchRaceStatus.REUSED,
        ):
            if not isinstance(directory, str) or not directory:
                raise FastF1BatchCheckpointError("Successful checkpoint has no snapshot.")

            if failure is not None:
                raise FastF1BatchCheckpointError("Successful checkpoint contains a failure.")

            path = Path(directory)

            if not path.is_absolute():
                raise FastF1BatchCheckpointError("Snapshot path must be absolute.")

            if self.config is not None:
                expected_parent = (
                    Path(self.config.acquisition.raw_dir) / f"{request.season}_{request.round}_race"
                )

                if path.parent != expected_parent:
                    raise FastF1BatchCheckpointError("Snapshot path does not match race identity.")

        else:
            if directory is not None:
                raise FastF1BatchCheckpointError("Unsuccessful checkpoint contains a snapshot.")

            if status is BatchRaceStatus.FAILED and failure is None:
                raise FastF1BatchCheckpointError("Failed checkpoint has no failure category.")

            if (
                status is BatchRaceStatus.MISSING
                and failure is not AcquisitionFailureKind.MISSING_DATA
            ):
                raise FastF1BatchCheckpointError("Missing checkpoint has invalid failure category.")

            if status is BatchRaceStatus.SKIPPED and failure is not None:
                raise FastF1BatchCheckpointError("Skipped checkpoint contains a failure.")

        return dict(row)

    def load(self) -> tuple[dict[str, object], ...]:
        """Load validated latest outcomes."""

        with self._connection() as connection:
            self._validate_database(connection)

            rows = connection.execute(f"""
                SELECT {OUTCOME_COLUMNS}
                FROM outcomes
                ORDER BY season, round_number
                """).fetchall()

        return tuple(self._validate_row(row) for row in rows)

    def load_provenance(
        self,
        directory: Path,
    ) -> FastF1SnapshotProvenance | None:
        """Load the immutable identity of an exact snapshot."""

        with self._connection() as connection:
            self._validate_database(connection)

            return self.provenance_store.load(
                connection,
                directory,
            )

    def load_all_provenance(
        self,
    ) -> tuple[FastF1SnapshotProvenance, ...]:
        """Load all recorded snapshot identities."""

        with self._connection() as connection:
            self._validate_database(connection)

            return self.provenance_store.load_all(connection)

    def load_history(self) -> tuple[dict[str, object], ...]:
        """Load ordered acquisition history."""

        with self._connection() as connection:
            self._validate_database(connection)

            rows = connection.execute(f"""
                SELECT sequence, {OUTCOME_COLUMNS}
                FROM history
                ORDER BY sequence
                """).fetchall()

        return tuple(self._validate_row(row) for row in rows)
