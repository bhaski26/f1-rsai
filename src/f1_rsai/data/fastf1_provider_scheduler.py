from __future__ import annotations

import math
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import sleep

from filelock import FileLock, Timeout

from f1_rsai.data.fastf1_lifecycle import (
    LifecycleFailureKind,
    protected_cleanup,
)
from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
    normalize_directory_path,
)

SCHEDULER_SCHEMA_VERSION = 1

MAX_SCHEDULER_DELAY_SECONDS = 86400.0
MAX_SCHEDULER_LOCK_TIMEOUT_SECONDS = 86400.0

DEFAULT_INTERRUPTION_COOLDOWN_SECONDS = 60.0

MAX_AUTOMATIC_COOLDOWN_WAIT_SECONDS = 3600.0

TABLE_DEFINITIONS = {
    "metadata": """
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """,
    "provider_state": """
        CREATE TABLE provider_state (
            slot INTEGER PRIMARY KEY CHECK (slot = 1),
            cooldown_until TEXT,
            active_since TEXT
        )
    """,
}


class FastF1ProviderSchedulerError(RuntimeError):
    """Raised when provider scheduling cannot proceed safely."""


class FastF1ProviderSchedulerLockTimeout(FastF1ProviderSchedulerError):
    """Raised when the shared scheduler lock cannot be acquired."""


class FastF1ProviderCooldownPending(FastF1ProviderSchedulerError):
    """Raised when acquisition requires a later restart."""

    def __init__(self, deadline: datetime) -> None:
        self.deadline = deadline

        super().__init__("Provider cooldown remains active until " f"{deadline.isoformat()}.")


def _normalize_sql(value: str) -> str:
    return " ".join(value.split()).lower()


def _validate_delay(
    value: float,
    *,
    name: str,
    allow_zero: bool = True,
) -> float:
    if type(value) not in (int, float):
        raise FastF1ProviderSchedulerError(f"{name} must be numeric.")

    if not math.isfinite(value) or value < 0 or value > MAX_SCHEDULER_DELAY_SECONDS:
        raise FastF1ProviderSchedulerError(f"{name} is outside the supported range.")

    if not allow_zero and value == 0:
        raise FastF1ProviderSchedulerError(f"{name} must be positive.")

    return float(value)


def _normalize_timestamp(
    value: datetime,
) -> datetime:
    if not isinstance(value, datetime):
        raise FastF1ProviderSchedulerError("Scheduler timestamp must be a datetime.")

    if value.tzinfo is None or value.utcoffset() is None:
        raise FastF1ProviderSchedulerError("Scheduler timestamp must be timezone-aware.")

    return value.astimezone(UTC)


def _parse_timestamp(
    value: object,
) -> datetime | None:
    if value is None:
        return None

    if not isinstance(value, str):
        raise FastF1ProviderSchedulerError("Invalid persisted scheduler timestamp.")

    try:
        return _normalize_timestamp(datetime.fromisoformat(value))

    except ValueError as exc:
        raise FastF1ProviderSchedulerError("Invalid persisted scheduler timestamp.") from exc


class FastF1ProviderScheduler:
    """Persistent scheduling shared by cooperating cache users."""

    def __init__(
        self,
        cache_dir: Path | str,
        *,
        lock_timeout_seconds: float = 60.0,
        interruption_cooldown_seconds: float = (DEFAULT_INTERRUPTION_COOLDOWN_SECONDS),
    ) -> None:
        self.cache_dir = normalize_directory_path(cache_dir)

        self.lock_timeout_seconds = _validate_delay(
            lock_timeout_seconds,
            name="Lock timeout",
            allow_zero=False,
        )

        self.interruption_cooldown_seconds = _validate_delay(
            interruption_cooldown_seconds,
            name="Interruption cooldown",
            allow_zero=False,
        )

        self.directory = self.cache_dir.parent / f".{self.cache_dir.name}.scheduler"

        self.database_path = self.directory / "provider.sqlite3"

        self.lock_path = self.directory / "provider.lock"

        self._metadata = {
            "schema_version": str(SCHEDULER_SCHEMA_VERSION),
            "provider": "fastf1",
            "cache_directory": str(self.cache_dir),
        }

    def _validate_paths(self) -> None:
        ensure_safe_ancestry(self.cache_dir)
        ensure_safe_ancestry(self.directory)

        if self.directory.exists() and not self.directory.is_dir():
            raise FastF1ProviderSchedulerError("Scheduler directory is invalid.")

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
    def _connection(
        self,
        *,
        create: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        self._prepare_directory()

        mode = "rwc" if create else "rw"

        uri = f"{self.database_path.as_uri()}" f"?mode={mode}"

        connection = sqlite3.connect(
            uri,
            uri=True,
            timeout=30.0,
        )

        with protected_cleanup(
            connection.close,
            kind=LifecycleFailureKind.SQLITE_CONNECTION_CLOSE,
            note="Scheduler database connection close failed.",
        ):
            connection.row_factory = sqlite3.Row

            connection.execute("PRAGMA trusted_schema = OFF")

            connection.execute("PRAGMA synchronous = FULL")

            connection.execute("BEGIN IMMEDIATE")

            try:
                yield connection

                connection.commit()

            except BaseException:
                with protected_cleanup(
                    connection.rollback,
                    kind=LifecycleFailureKind.SQLITE_ROLLBACK,
                    note="Scheduler transaction rollback failed.",
                ):
                    raise

    def _validate_database(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        rows = connection.execute("""
            SELECT type, name, sql
            FROM sqlite_master
            WHERE name NOT LIKE 'sqlite_%'
            """).fetchall()

        actual = {}

        for row in rows:
            if row["type"] != "table" or not isinstance(row["sql"], str):
                raise FastF1ProviderSchedulerError("Unexpected scheduler database object.")

            actual[row["name"]] = _normalize_sql(row["sql"])

        expected = {name: _normalize_sql(sql) for name, sql in TABLE_DEFINITIONS.items()}

        if actual != expected:
            raise FastF1ProviderSchedulerError("Scheduler database schema mismatch.")

        metadata = dict(connection.execute("SELECT key, value FROM metadata").fetchall())

        if metadata != self._metadata:
            raise FastF1ProviderSchedulerError("Scheduler database identity mismatch.")

    @staticmethod
    def _read_state(
        connection: sqlite3.Connection,
    ) -> tuple[datetime | None, datetime | None]:
        rows = connection.execute("""
            SELECT slot, cooldown_until, active_since
            FROM provider_state
            """).fetchall()

        if len(rows) != 1 or rows[0]["slot"] != 1:
            raise FastF1ProviderSchedulerError("Invalid provider state inventory.")

        return (
            _parse_timestamp(rows[0]["cooldown_until"]),
            _parse_timestamp(rows[0]["active_since"]),
        )

    @staticmethod
    def _write_state(
        connection: sqlite3.Connection,
        *,
        cooldown_until: datetime | None,
        active_since: datetime | None,
    ) -> None:
        connection.execute(
            """
            UPDATE provider_state
            SET cooldown_until = ?,
                active_since = ?
            WHERE slot = 1
            """,
            (
                (cooldown_until.isoformat() if cooldown_until is not None else None),
                (active_since.isoformat() if active_since is not None else None),
            ),
        )

    def initialize(self) -> None:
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

                connection.execute("""
                    INSERT INTO provider_state (
                        slot,
                        cooldown_until,
                        active_since
                    )
                    VALUES (1, NULL, NULL)
                    """)

            self._validate_database(connection)
            self._read_state(connection)

            integrity = connection.execute("PRAGMA quick_check").fetchall()

            if [row[0] for row in integrity] != ["ok"]:
                raise FastF1ProviderSchedulerError("Scheduler database integrity check failed.")

    def load_state(
        self,
    ) -> tuple[datetime | None, datetime | None]:
        with self._connection() as connection:
            self._validate_database(connection)

            return self._read_state(connection)

    @staticmethod
    def _later_deadline(
        first: datetime | None,
        second: datetime,
    ) -> datetime:
        if first is None:
            return second

        return max(first, second)

    def _recover_interruption(self) -> None:
        with self._connection() as connection:
            self._validate_database(connection)

            cooldown, active = self._read_state(connection)

            if active is None:
                return

            deadline = datetime.now(UTC) + timedelta(seconds=self.interruption_cooldown_seconds)

            self._write_state(
                connection,
                cooldown_until=self._later_deadline(
                    cooldown,
                    deadline,
                ),
                active_since=None,
            )

    def _wait_for_cooldown(self) -> None:
        while True:
            deadline, active = self.load_state()

            if active is not None:
                raise FastF1ProviderSchedulerError("Provider operation is unexpectedly active.")

            if deadline is None:
                return

            remaining = (deadline - datetime.now(UTC)).total_seconds()

            if remaining <= 0:
                return

            if remaining > MAX_AUTOMATIC_COOLDOWN_WAIT_SECONDS:
                raise FastF1ProviderCooldownPending(deadline)

            sleep(min(remaining, 60.0))

    def _begin_operation(self) -> datetime:
        started = datetime.now(UTC)

        with self._connection() as connection:
            self._validate_database(connection)

            cooldown, active = self._read_state(connection)

            if active is not None:
                raise FastF1ProviderSchedulerError("Provider operation is already active.")

            if cooldown is not None and cooldown > started:
                raise FastF1ProviderSchedulerError("Provider cooldown has not expired.")

            self._write_state(
                connection,
                cooldown_until=cooldown,
                active_since=started,
            )

        return started

    def _persist_extension(
        self,
        started: datetime,
        delay_seconds: float,
    ) -> None:
        deadline = datetime.now(UTC) + timedelta(seconds=delay_seconds)

        with self._connection() as connection:
            self._validate_database(connection)

            cooldown, active = self._read_state(connection)

            if active != started:
                raise FastF1ProviderSchedulerError("Active provider operation identity mismatch.")

            self._write_state(
                connection,
                cooldown_until=self._later_deadline(
                    cooldown,
                    deadline,
                ),
                active_since=active,
            )

    def _persist_deadline(
        self,
        started: datetime,
        deadline: datetime,
    ) -> None:
        deadline = _normalize_timestamp(deadline)

        with self._connection() as connection:
            self._validate_database(connection)

            cooldown, active = self._read_state(connection)

            if active != started:
                raise FastF1ProviderSchedulerError("Active provider operation identity mismatch.")

            self._write_state(
                connection,
                cooldown_until=self._later_deadline(
                    cooldown,
                    deadline,
                ),
                active_since=active,
            )

    def _finish_operation(
        self,
        started: datetime,
        delay_seconds: float,
    ) -> None:
        delay = _validate_delay(
            delay_seconds,
            name="Operation cooldown",
        )

        deadline = datetime.now(UTC) + timedelta(seconds=delay)

        with self._connection() as connection:
            self._validate_database(connection)

            cooldown, active = self._read_state(connection)

            if active != started:
                raise FastF1ProviderSchedulerError("Active provider operation identity mismatch.")

            self._write_state(
                connection,
                cooldown_until=self._later_deadline(
                    cooldown,
                    deadline,
                ),
                active_since=None,
            )

    @contextmanager
    def operation(
        self,
        *,
        minimum_interval_seconds: float,
    ) -> Iterator[FastF1ProviderOperation]:
        interval = _validate_delay(
            minimum_interval_seconds,
            name="Minimum acquisition interval",
        )

        self._prepare_directory()

        lock = FileLock(
            str(self.lock_path),
            timeout=self.lock_timeout_seconds,
        )

        try:
            lock.acquire()

        except Timeout as exc:
            raise FastF1ProviderSchedulerLockTimeout(
                "Shared provider scheduler lock timed out."
            ) from exc

        with protected_cleanup(
            lock.release,
            kind=LifecycleFailureKind.FILE_LOCK_RELEASE,
            note="Shared provider scheduler lock release failed.",
        ):
            self._validate_paths()
            self.initialize()

            self._recover_interruption()
            self._wait_for_cooldown()

            started = self._begin_operation()

            operation = FastF1ProviderOperation(
                minimum_interval_seconds=interval,
                persist_extension=lambda delay: (
                    self._persist_extension(
                        started,
                        delay,
                    )
                ),
            )

            operation._persist_absolute_deadline = lambda deadline: self._persist_deadline(
                started,
                deadline,
            )

            def finalize() -> None:
                operation._close()

                delay = operation.cooldown_seconds

                if not operation.completed:
                    delay = max(
                        delay,
                        self.interruption_cooldown_seconds,
                    )

                self._finish_operation(
                    started,
                    delay,
                )

            with protected_cleanup(
                finalize,
                kind=LifecycleFailureKind.PROVIDER_STATE_RESTORE,
                note="Provider scheduler finalization failed.",
            ):
                yield operation

                operation.mark_completed()


class FastF1ProviderOperation:
    """Mutable cooldown reservation for an active operation."""

    def __init__(
        self,
        *,
        minimum_interval_seconds: float,
        persist_extension: Callable[[float], None] | None = None,
    ) -> None:
        self._cooldown_seconds = _validate_delay(
            minimum_interval_seconds,
            name="Minimum acquisition interval",
        )

        self._persist_extension = persist_extension

        self._closed = False
        self._completed = False

        self._persist_absolute_deadline: Callable[[datetime], None] | None = None

    @property
    def cooldown_seconds(self) -> float:
        return self._cooldown_seconds

    @property
    def completed(self) -> bool:
        return self._completed

    def mark_completed(self) -> None:
        if self._closed:
            raise FastF1ProviderSchedulerError("Provider operation is already closed.")

        self._completed = True

    def extend_cooldown(
        self,
        delay_seconds: float,
    ) -> None:
        if self._closed:
            raise FastF1ProviderSchedulerError("Provider operation is already closed.")

        delay = _validate_delay(
            delay_seconds,
            name="Extended provider cooldown",
        )

        updated = max(
            self._cooldown_seconds,
            delay,
        )

        if self._persist_extension is not None:
            self._persist_extension(updated)

        self._cooldown_seconds = updated

    def extend_until(self, deadline: datetime) -> None:
        """Persist an absolute provider cooldown deadline."""

        if self._closed:
            raise FastF1ProviderSchedulerError("Provider operation is already closed.")

        deadline = _normalize_timestamp(deadline)

        if self._persist_absolute_deadline is None:
            raise FastF1ProviderSchedulerError("Operation has no persistent deadline handler.")

        self._persist_absolute_deadline(deadline)

    def _close(self) -> None:
        self._closed = True
