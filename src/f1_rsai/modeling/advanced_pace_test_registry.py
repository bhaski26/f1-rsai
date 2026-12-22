from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from f1_rsai.modeling.advanced_pace_artifact_contract import (
    AdvancedPaceArtifactConflict,
    AdvancedPaceArtifactError,
    artifact_sha256,
    canonical_artifact_json,
    validate_digest,
)


class AdvancedPaceTestRunStatus(StrEnum):
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class AdvancedPaceTestRunIdentity:
    source_dataset_fingerprint: str

    test_partition_fingerprint: str

    def __post_init__(self) -> None:
        validate_digest(self.source_dataset_fingerprint)

        validate_digest(self.test_partition_fingerprint)

    @property
    def fingerprint(self) -> str:
        return artifact_sha256(
            canonical_artifact_json(
                {
                    "version": 1,
                    "source_dataset_fingerprint": (self.source_dataset_fingerprint),
                    "test_partition_fingerprint": (self.test_partition_fingerprint),
                }
            )
        )


@dataclass(frozen=True, slots=True)
class AdvancedPaceTestRun:
    identity_fingerprint: str

    protocol_fingerprint: str

    status: AdvancedPaceTestRunStatus

    started_at: str

    finished_at: str | None

    experiment_fingerprint: str | None


class AdvancedPaceTestRegistry:
    def __init__(
        self,
        path: Path | str,
    ) -> None:
        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with closing(self._connect()) as connection, connection:
            connection.execute("""
                    CREATE TABLE IF NOT EXISTS test_runs (
                        identity_fingerprint TEXT PRIMARY KEY,
                        protocol_fingerprint TEXT NOT NULL,
                        status TEXT NOT NULL CHECK (
                            status IN (
                                'started',
                                'completed',
                                'failed'
                            )
                        ),
                        started_at TEXT NOT NULL,
                        finished_at TEXT,
                        experiment_fingerprint TEXT
                    )
                    """)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(
            self.path,
            timeout=60,
        )

    def get(
        self,
        identity: AdvancedPaceTestRunIdentity,
    ) -> AdvancedPaceTestRun | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT
                    identity_fingerprint,
                    protocol_fingerprint,
                    status,
                    started_at,
                    finished_at,
                    experiment_fingerprint
                FROM test_runs
                WHERE identity_fingerprint = ?
                """,
                (identity.fingerprint,),
            ).fetchone()

        if row is None:
            return None

        return AdvancedPaceTestRun(
            identity_fingerprint=str(row[0]),
            protocol_fingerprint=str(row[1]),
            status=AdvancedPaceTestRunStatus(row[2]),
            started_at=str(row[3]),
            finished_at=row[4],
            experiment_fingerprint=row[5],
        )

    def begin(
        self,
        identity: AdvancedPaceTestRunIdentity,
        *,
        protocol_fingerprint: str,
    ) -> AdvancedPaceTestRun:
        validate_digest(protocol_fingerprint)

        started_at = datetime.now(UTC).isoformat()

        try:
            with closing(self._connect()) as connection, connection:
                connection.execute(
                    """
                        INSERT INTO test_runs (
                            identity_fingerprint,
                            protocol_fingerprint,
                            status,
                            started_at
                        )
                        VALUES (?, ?, 'started', ?)
                        """,
                    (
                        identity.fingerprint,
                        protocol_fingerprint,
                        started_at,
                    ),
                )

        except sqlite3.IntegrityError as exc:
            raise AdvancedPaceArtifactConflict(
                "Final test identity has already been registered."
            ) from exc

        result = self.get(identity)

        if result is None:
            raise AdvancedPaceArtifactError("Test registration was not persisted.")

        return result

    def _finish(
        self,
        identity: AdvancedPaceTestRunIdentity,
        *,
        status: AdvancedPaceTestRunStatus,
        experiment_fingerprint: str | None,
    ) -> AdvancedPaceTestRun:
        if status not in (
            AdvancedPaceTestRunStatus.COMPLETED,
            AdvancedPaceTestRunStatus.FAILED,
        ):
            raise AdvancedPaceArtifactError("Invalid terminal test status.")

        finished_at = datetime.now(UTC).isoformat()

        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                """
                    UPDATE test_runs
                    SET
                        status = ?,
                        finished_at = ?,
                        experiment_fingerprint = ?
                    WHERE identity_fingerprint = ?
                    AND status = 'started'
                    """,
                (
                    status.value,
                    finished_at,
                    experiment_fingerprint,
                    identity.fingerprint,
                ),
            )

            if cursor.rowcount != 1:
                raise AdvancedPaceArtifactConflict("Test run is missing or already finalized.")

        result = self.get(identity)

        if result is None:
            raise AdvancedPaceArtifactError("Finalized test run was not persisted.")

        return result

    def complete(
        self,
        identity: AdvancedPaceTestRunIdentity,
        *,
        experiment_fingerprint: str,
    ) -> AdvancedPaceTestRun:
        validate_digest(experiment_fingerprint)

        return self._finish(
            identity,
            status=(AdvancedPaceTestRunStatus.COMPLETED),
            experiment_fingerprint=(experiment_fingerprint),
        )

    def fail(
        self,
        identity: AdvancedPaceTestRunIdentity,
    ) -> AdvancedPaceTestRun:
        return self._finish(
            identity,
            status=AdvancedPaceTestRunStatus.FAILED,
            experiment_fingerprint=None,
        )
