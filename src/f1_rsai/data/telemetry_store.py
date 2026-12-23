"""Transactional, content-addressed telemetry archives and session heads."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from f1_rsai.data.canonical_race import SessionIdentity
from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
    normalize_directory_path,
)
from f1_rsai.data.telemetry_contract import TelemetryModel
from f1_rsai.data.telemetry_replay import (
    HistoricalReplayMetadata,
    HistoricalTelemetryReplay,
)
from f1_rsai.data.telemetry_stream import (
    TelemetryJournal,
    reject_json_constant,
    unique_json_object,
)

STORE_APPLICATION_ID = 0x46315253

STORE_VERSION = 1

MAX_ARCHIVE_BYTES = 64 * 1024 * 1024

DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


class TelemetryStoreError(RuntimeError):
    """Durability, identity or integrity failure."""


class TelemetryArchiveNotFound(TelemetryStoreError):
    """Requested immutable archive is missing."""


class TelemetryHeadConflict(TelemetryStoreError):
    """Session head changed or proposed history is not an extension."""


class TelemetryArchive(TelemetryModel):
    schema_version: Literal[1] = 1

    journal: TelemetryJournal

    replay_metadata: HistoricalReplayMetadata | None = None

    @model_validator(mode="after")
    def validate_archive(self) -> TelemetryArchive:
        if self.replay_metadata is not None:
            HistoricalTelemetryReplay(
                journal=self.journal,
                metadata=self.replay_metadata,
            )

        return self

    @classmethod
    def from_replay(
        cls,
        replay: HistoricalTelemetryReplay,
    ) -> TelemetryArchive:
        return cls(
            journal=replay.journal,
            replay_metadata=replay.metadata,
        )

    def fingerprint(self) -> str:
        return hashlib.sha256(encode_archive(self)).hexdigest()


def validate_digest(value: str) -> None:
    if not isinstance(value, str) or DIGEST_PATTERN.fullmatch(value) is None:
        raise TelemetryStoreError("Invalid telemetry archive fingerprint.")


def encode_archive(
    archive: TelemetryArchive,
) -> bytes:
    encoded = json.dumps(
        archive.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    if not encoded or len(encoded) > MAX_ARCHIVE_BYTES:
        raise TelemetryStoreError("Telemetry archive exceeds byte budget.")

    return encoded


def decode_archive(
    encoded: bytes,
) -> TelemetryArchive:
    if not isinstance(encoded, bytes) or not encoded or len(encoded) > MAX_ARCHIVE_BYTES:
        raise TelemetryStoreError("Invalid telemetry archive bytes.")

    try:
        payload = json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=unique_json_object,
            parse_constant=reject_json_constant,
        )

        archive = TelemetryArchive.model_validate(payload)

        if encode_archive(archive) != encoded:
            raise TelemetryStoreError("Telemetry archive encoding is not canonical.")

        return archive

    except (
        ValueError,
        UnicodeError,
        RecursionError,
        OverflowError,
    ) as exc:
        raise TelemetryStoreError("Unable to decode telemetry archive.") from exc


class TelemetryArchiveStore:
    """Immutable snapshots with an atomic, compare-and-swap session head.

    SQLite transactions serialize cooperating writers. Paths are checked using
    the project filesystem guards; a hostile filesystem is not assumed safe.
    """

    def __init__(
        self,
        directory: Path | str,
    ) -> None:
        self.directory = normalize_directory_path(directory)

        self.path = self.directory / "telemetry.sqlite3"

        try:
            self.directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            with (
                closing(self._connect(check_identity=False)) as connection,
                connection,
            ):
                connection.execute("BEGIN IMMEDIATE")

                application_id, version = self._identity(connection)

                if application_id == 0 and version == 0:
                    objects = connection.execute(
                        "SELECT name FROM sqlite_master " "WHERE name NOT LIKE 'sqlite_%'"
                    ).fetchall()

                    if objects:
                        raise TelemetryStoreError("Refusing to initialize an unrelated database.")

                    connection.execute(
                        "CREATE TABLE archives ("
                        "fingerprint TEXT PRIMARY KEY, "
                        "payload BLOB NOT NULL)"
                    )

                    connection.execute(
                        "CREATE TABLE heads ("
                        "session_key TEXT PRIMARY KEY, "
                        "fingerprint TEXT NOT NULL "
                        "REFERENCES archives(fingerprint))"
                    )

                    connection.execute(f"PRAGMA application_id = {STORE_APPLICATION_ID}")

                    connection.execute(f"PRAGMA user_version = {STORE_VERSION}")

                elif (
                    application_id,
                    version,
                ) != (
                    STORE_APPLICATION_ID,
                    STORE_VERSION,
                ):
                    raise TelemetryStoreError("Unsupported telemetry database identity.")

        except (
            OSError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            raise TelemetryStoreError("Unable to initialize telemetry archive store.") from exc

    def _identity(
        self,
        connection: sqlite3.Connection,
    ) -> tuple[int, int]:
        application_id = connection.execute("PRAGMA application_id").fetchone()

        version = connection.execute("PRAGMA user_version").fetchone()

        if application_id is None or version is None:
            raise TelemetryStoreError("Missing telemetry database identity.")

        return (
            int(application_id[0]),
            int(version[0]),
        )

    def _connect(
        self,
        *,
        check_identity: bool = True,
    ) -> sqlite3.Connection:
        for path in (
            self.path,
            Path(str(self.path) + "-journal"),
            Path(str(self.path) + "-wal"),
            Path(str(self.path) + "-shm"),
        ):
            ensure_safe_ancestry(path)

            if path.exists():
                ensure_regular_file(path)

        if check_identity and not self.path.exists():
            raise TelemetryStoreError("Telemetry database is missing.")

        connection = sqlite3.connect(
            self.path,
            timeout=10.0,
        )

        try:
            connection.execute("PRAGMA foreign_keys = ON")

            connection.execute("PRAGMA synchronous = FULL")

            if check_identity and self._identity(connection) != (
                STORE_APPLICATION_ID,
                STORE_VERSION,
            ):
                raise TelemetryStoreError("Telemetry database identity changed.")

            return connection

        except BaseException:
            connection.close()
            raise

    def _load(
        self,
        connection: sqlite3.Connection,
        fingerprint: str,
    ) -> TelemetryArchive:
        validate_digest(fingerprint)

        size_row = connection.execute(
            "SELECT length(payload) FROM archives " "WHERE fingerprint = ?",
            (fingerprint,),
        ).fetchone()

        if size_row is None:
            raise TelemetryArchiveNotFound("Telemetry archive not found.")

        if type(size_row[0]) is not int or not 0 < size_row[0] <= MAX_ARCHIVE_BYTES:
            raise TelemetryStoreError("Stored telemetry archive size is invalid.")

        row = connection.execute(
            "SELECT payload FROM archives " "WHERE fingerprint = ?",
            (fingerprint,),
        ).fetchone()

        if row is None:
            raise TelemetryStoreError("Stored telemetry archive payload is missing.")

        encoded: object = row[0]

        if not isinstance(encoded, bytes):
            raise TelemetryStoreError("Stored telemetry archive payload is invalid.")

        if hashlib.sha256(encoded).hexdigest() != fingerprint:
            raise TelemetryStoreError("Stored telemetry archive fingerprint mismatch.")

        return decode_archive(encoded)

    def _save(
        self,
        connection: sqlite3.Connection,
        archive: TelemetryArchive,
    ) -> str:
        # Revalidate copied Pydantic objects and canonical encoding.

        archive = TelemetryArchive.model_validate(archive)

        encoded = encode_archive(archive)

        fingerprint = hashlib.sha256(encoded).hexdigest()

        existing = connection.execute(
            "SELECT 1 FROM archives WHERE fingerprint = ?",
            (fingerprint,),
        ).fetchone()

        if existing is not None:
            if self._load(connection, fingerprint) != archive:
                raise TelemetryStoreError("Stored telemetry archive differs from input.")

        else:
            connection.execute(
                "INSERT INTO archives(fingerprint, payload) " "VALUES (?, ?)",
                (fingerprint, encoded),
            )

        return fingerprint

    def _head_digest(
        self,
        connection: sqlite3.Connection,
        session: SessionIdentity,
    ) -> str | None:
        row = connection.execute(
            "SELECT fingerprint FROM heads " "WHERE session_key = ?",
            (session.session_key,),
        ).fetchone()

        if row is None:
            return None

        value: object = row[0]

        if not isinstance(value, str):
            raise TelemetryStoreError("Invalid stored session head.")

        validate_digest(value)

        return value

    def save(
        self,
        archive: TelemetryArchive,
    ) -> str:
        """Persist an immutable archive without advancing a session head."""

        try:
            with (
                closing(self._connect()) as connection,
                connection,
            ):
                connection.execute("BEGIN IMMEDIATE")

                return self._save(
                    connection,
                    archive,
                )

        except (
            OSError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            raise TelemetryStoreError("Unable to save telemetry archive.") from exc

    def load(
        self,
        fingerprint: str,
    ) -> TelemetryArchive:
        try:
            with (
                closing(self._connect()) as connection,
                connection,
            ):
                connection.execute("BEGIN")

                return self._load(
                    connection,
                    fingerprint,
                )

        except (
            OSError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            raise TelemetryStoreError("Unable to load telemetry archive.") from exc

    def head(
        self,
        session: SessionIdentity,
    ) -> TelemetryArchive | None:
        try:
            with (
                closing(self._connect()) as connection,
                connection,
            ):
                connection.execute("BEGIN")

                fingerprint = self._head_digest(
                    connection,
                    session,
                )

                if fingerprint is None:
                    return None

                archive = self._load(
                    connection,
                    fingerprint,
                )

                if archive.journal.session != session:
                    raise TelemetryStoreError("Session head points to another session.")

                return archive

        except (
            OSError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            raise TelemetryStoreError("Unable to load telemetry session head.") from exc

    def publish(
        self,
        archive: TelemetryArchive,
        *,
        expected_head: str | None,
    ) -> str:
        """Atomically save an extension and advance its session head.

        Pass None for a new session. For an existing session, pass the digest of
        the exact archive previously read. No record can be removed or rewritten.
        """

        if expected_head is not None:
            validate_digest(expected_head)

        try:
            archive = TelemetryArchive.model_validate(archive)

            session = archive.journal.session

            with (
                closing(self._connect()) as connection,
                connection,
            ):
                connection.execute("BEGIN IMMEDIATE")

                current = self._head_digest(
                    connection,
                    session,
                )

                if current != expected_head:
                    raise TelemetryHeadConflict("Telemetry session head changed.")

                if current is not None:
                    previous = self._load(
                        connection,
                        current,
                    )

                    old = previous.journal

                    new = archive.journal

                    if old.session != new.session:
                        raise TelemetryStoreError("Session head points to another session.")

                    if (
                        new.maximum_records != old.maximum_records
                        or new.records[: len(old.records)] != old.records
                    ):
                        raise TelemetryHeadConflict("Telemetry publication rewrites history.")

                    if new.records == old.records and archive != previous:
                        raise TelemetryHeadConflict("Telemetry publication rewrites provenance.")

                fingerprint = self._save(
                    connection,
                    archive,
                )

                connection.execute(
                    "INSERT INTO heads(session_key, fingerprint) "
                    "VALUES (?, ?) "
                    "ON CONFLICT(session_key) DO UPDATE "
                    "SET fingerprint = excluded.fingerprint",
                    (
                        session.session_key,
                        fingerprint,
                    ),
                )

                return fingerprint

        except (
            OSError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            raise TelemetryStoreError("Unable to publish telemetry session head.") from exc
