from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from f1_rsai.data.fastf1_cache_cleanup import (
    CacheCleanupPlan,
    CacheFileKind,
    FastF1CleanupError,
    validate_cleanup_candidate,
)
from f1_rsai.data.fastf1_lifecycle import (
    LifecycleFailureKind,
    protected_cleanup,
)
from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
)

MAX_SQLITE_TIMEOUT_SECONDS = 60.0

SQLITE_SIDECAR_SUFFIXES = (
    "-wal",
    "-shm",
    "-journal",
)

SQLITE_ROLLBACK_FAILURE_NOTE = "SQLite transaction rollback also failed."

SQLITE_CLOSE_FAILURE_NOTE = "SQLite connection closure also failed."


@dataclass(frozen=True, slots=True)
class CacheExecutionResult:
    """Result of a completed cleanup execution."""

    removed_paths: tuple[Path, ...]
    removed_bytes: int
    http_database_cleared: bool
    http_records_removed: int


def _validate_timeout(timeout: float) -> None:
    """Reject unsupported SQLite busy timeout values."""

    if type(timeout) not in (int, float):
        raise FastF1CleanupError("SQLite timeout must be numeric.")

    try:
        finite = math.isfinite(timeout)

    except OverflowError as exc:
        raise FastF1CleanupError("SQLite timeout exceeds the supported numeric range.") from exc

    if not finite or timeout <= 0 or timeout > MAX_SQLITE_TIMEOUT_SECONDS:
        raise FastF1CleanupError("SQLite timeout is outside the supported range.")


def _validate_database_files(database: Path) -> None:
    """Validate the database and existing SQLite sidecars."""

    ensure_safe_ancestry(database)
    ensure_regular_file(database)

    for suffix in SQLITE_SIDECAR_SUFFIXES:
        sidecar = database.with_name(database.name + suffix)

        ensure_safe_ancestry(sidecar)

        try:
            sidecar.lstat()

        except FileNotFoundError:
            continue

        ensure_regular_file(sidecar)


def _validate_http_schema(
    connection: sqlite3.Connection,
) -> None:
    """Validate supported requests-cache database layouts."""

    objects = connection.execute("SELECT type, name, tbl_name FROM sqlite_master").fetchall()

    tables = {
        name for kind, name, _ in objects if kind == "table" and not name.startswith("sqlite_")
    }

    if tables != {"responses", "redirects"}:
        raise FastF1CleanupError("Unrecognized HTTP cache database schema.")

    for kind, name, table in objects:
        if kind == "trigger":
            raise FastF1CleanupError("Unexpected HTTP cache database triggers.")

        if kind not in {"table", "index"}:
            raise FastF1CleanupError("Unexpected HTTP cache database object.")

        if kind == "index" and table not in tables:
            raise FastF1CleanupError("Unexpected HTTP cache database index.")

        if kind == "table" and name not in tables:
            raise FastF1CleanupError("Unexpected HTTP cache database table.")

    for table in ("responses", "redirects"):
        metadata = connection.execute(f"PRAGMA table_xinfo({table})").fetchall()

        columns = {
            row[1]: (
                str(row[2]).upper(),
                row[5],
                row[6],
            )
            for row in metadata
        }

        if set(columns) not in (
            {"key", "value"},
            {"key", "value", "expires"},
        ):
            raise FastF1CleanupError("Unrecognized HTTP cache table schema.")

        if columns["key"] != ("TEXT", 1, 0):
            raise FastF1CleanupError("Invalid HTTP cache primary key.")

        value_type, value_pk, value_hidden = columns["value"]

        allowed_value_types = {"BLOB", "TEXT"} if table == "redirects" else {"BLOB"}

        if value_type not in allowed_value_types or value_pk != 0 or value_hidden != 0:
            raise FastF1CleanupError("Invalid HTTP cache value column.")

        if "expires" in columns and columns["expires"] != ("INTEGER", 0, 0):
            raise FastF1CleanupError("Invalid HTTP cache expiration column.")

        foreign_keys = connection.execute(f"PRAGMA foreign_key_list({table})").fetchall()

        if foreign_keys:
            raise FastF1CleanupError("Unexpected HTTP cache foreign keys.")


def clear_http_database(
    database: Path,
    *,
    timeout: float,
) -> int:
    """Clear a recognized requests-cache SQLite database.

    Preserve the database and its schema. SQLite manages
    its transaction journal and associated sidecar files.
    """

    _validate_timeout(timeout)
    _validate_database_files(database)

    uri = database.as_uri() + "?mode=rw"

    connection = sqlite3.connect(
        uri,
        uri=True,
        timeout=timeout,
        isolation_level=None,
    )

    def rollback() -> None:
        if connection.in_transaction:
            connection.rollback()

    with protected_cleanup(
        connection.close,
        kind=LifecycleFailureKind.SQLITE_CONNECTION_CLOSE,
        note=SQLITE_CLOSE_FAILURE_NOTE,
    ):
        try:
            connection.execute("PRAGMA trusted_schema = OFF")
            connection.execute("BEGIN EXCLUSIVE")

            _validate_http_schema(connection)

            before = connection.total_changes

            connection.execute("DELETE FROM redirects")
            connection.execute("DELETE FROM responses")

            removed = connection.total_changes - before

            connection.commit()

        except BaseException:
            with protected_cleanup(
                rollback,
                kind=LifecycleFailureKind.SQLITE_ROLLBACK,
                note=SQLITE_ROLLBACK_FAILURE_NOTE,
            ):
                raise

    return removed


def execute_cleanup_plan(
    plan: CacheCleanupPlan,
    *,
    timeout: float,
) -> CacheExecutionResult:
    """Execute a validated cleanup plan.

    The caller must hold the provider locks and verify
    directory ownership before calling this function.

    Cleanup is repeatable but is not atomic across files.
    """

    _validate_timeout(timeout)

    ensure_safe_ancestry(plan.directory)

    for candidate in plan.candidates:
        validate_cleanup_candidate(
            plan.directory,
            candidate,
        )

    databases = [
        candidate for candidate in plan.candidates if candidate.kind == CacheFileKind.HTTP_DATABASE
    ]

    sidecars = [
        candidate for candidate in plan.candidates if candidate.kind == CacheFileKind.HTTP_SIDECAR
    ]

    if len(databases) > 1:
        raise FastF1CleanupError("Multiple HTTP cache databases detected.")

    if sidecars and not databases:
        raise FastF1CleanupError("HTTP cache sidecars exist without a database.")

    if not plan.deep and (databases or sidecars):
        raise FastF1CleanupError("HTTP cache cleanup requires deep mode.")

    database_cleared = False
    records_removed = 0

    if databases:
        database = validate_cleanup_candidate(
            plan.directory,
            databases[0],
        )

        records_removed = clear_http_database(
            database,
            timeout=timeout,
        )

        database_cleared = True

    removed_paths: list[Path] = []
    removed_bytes = 0

    for candidate in plan.candidates:
        if candidate.kind != CacheFileKind.STAGE_TWO:
            continue

        path = validate_cleanup_candidate(
            plan.directory,
            candidate,
        )

        path.unlink()

        removed_paths.append(candidate.relative_path)

        removed_bytes += candidate.size_bytes

    return CacheExecutionResult(
        removed_paths=tuple(removed_paths),
        removed_bytes=removed_bytes,
        http_database_cleared=database_cleared,
        http_records_removed=records_removed,
    )
