from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1BatchProvenanceError,
    FastF1SnapshotProvenance,
    canonical_provenance_json,
)

PROVENANCE_TABLE_SQL = """
    CREATE TABLE snapshot_provenance (
        snapshot_directory TEXT PRIMARY KEY NOT NULL,
        payload TEXT NOT NULL
    )
"""


class FastF1CheckpointProvenanceError(RuntimeError):
    """Raised when persisted snapshot provenance is invalid."""


class FastF1CheckpointProvenanceStore:
    """Store immutable snapshot identities inside checkpoint transactions."""

    def __init__(
        self,
        request: FastF1BatchRequest,
        *,
        raw_dir: Path | None = None,
    ) -> None:
        self.request = request
        self.raw_dir = raw_dir

    def _validate(
        self,
        provenance: FastF1SnapshotProvenance,
    ) -> None:
        if not isinstance(
            provenance,
            FastF1SnapshotProvenance,
        ):
            raise FastF1CheckpointProvenanceError("Invalid checkpoint provenance.")

        if provenance.request not in self.request.races:
            raise FastF1CheckpointProvenanceError("Provenance race does not belong to this batch.")

        if self.raw_dir is not None:
            expected_parent = self.raw_dir / (
                f"{provenance.request.season}_" f"{provenance.request.round}_race"
            )

            if provenance.directory.parent != expected_parent:
                raise FastF1CheckpointProvenanceError(
                    "Provenance directory does not belong to this batch."
                )

    def _decode(
        self,
        directory: object,
        payload: object,
    ) -> FastF1SnapshotProvenance:
        if not isinstance(directory, str) or not isinstance(payload, str):
            raise FastF1CheckpointProvenanceError("Invalid persisted provenance values.")

        try:
            decoded = json.loads(payload)

            provenance = FastF1SnapshotProvenance.from_payload(decoded)

            if canonical_provenance_json(provenance.to_payload()) != payload:
                raise FastF1CheckpointProvenanceError("Noncanonical persisted provenance.")

        except (
            TypeError,
            ValueError,
        ) as exc:
            raise FastF1CheckpointProvenanceError("Invalid persisted provenance payload.") from exc

        if str(provenance.directory) != directory:
            raise FastF1CheckpointProvenanceError("Persisted provenance directory mismatch.")

        self._validate(provenance)

        return provenance

    def load(
        self,
        connection: sqlite3.Connection,
        directory: Path,
    ) -> FastF1SnapshotProvenance | None:
        """Load one previously recorded snapshot identity."""

        row = connection.execute(
            """
            SELECT snapshot_directory, payload
            FROM snapshot_provenance
            WHERE snapshot_directory = ?
            """,
            (str(directory),),
        ).fetchone()

        if row is None:
            return None

        return self._decode(
            row[0],
            row[1],
        )

    def load_all(
        self,
        connection: sqlite3.Connection,
    ) -> tuple[FastF1SnapshotProvenance, ...]:
        """Load every persisted snapshot identity."""

        rows = connection.execute("""
            SELECT snapshot_directory, payload
            FROM snapshot_provenance
            ORDER BY snapshot_directory
            """).fetchall()

        return tuple(self._decode(row[0], row[1]) for row in rows)

    def record(
        self,
        connection: sqlite3.Connection,
        provenance: FastF1SnapshotProvenance,
    ) -> None:
        """Insert an immutable identity or verify an existing identity."""

        self._validate(provenance)

        existing = self.load(
            connection,
            provenance.directory,
        )

        if existing is not None and existing != provenance:
            raise FastF1CheckpointProvenanceError(
                "Recorded snapshot provenance cannot be replaced."
            )

        try:
            provenance.verify()

        except FastF1BatchProvenanceError as exc:
            raise FastF1CheckpointProvenanceError(
                "Snapshot provenance verification failed."
            ) from exc

        if existing is not None:
            return

        connection.execute(
            """
            INSERT INTO snapshot_provenance (
                snapshot_directory,
                payload
            )
            VALUES (?, ?)
            """,
            (
                str(provenance.directory),
                canonical_provenance_json(provenance.to_payload()),
            ),
        )
