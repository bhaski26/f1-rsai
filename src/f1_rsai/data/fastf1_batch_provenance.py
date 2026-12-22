from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
    FastF1PublicationIdentityError,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)

PROVENANCE_SCHEMA_VERSION = 1


class FastF1BatchProvenanceError(ValueError):
    """Raised when snapshot provenance is invalid."""


def canonical_provenance_json(
    payload: dict[str, object],
) -> str:
    """Serialize provenance using a deterministic representation."""

    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )

    except (TypeError, ValueError) as exc:
        raise FastF1BatchProvenanceError("Provenance cannot be serialized.") from exc


def provenance_fingerprint(
    payload: dict[str, object],
) -> str:
    """Calculate a deterministic SHA-256 provenance fingerprint."""

    encoded = canonical_provenance_json(payload).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class FastF1SnapshotProvenance:
    """Immutable identity of a validated historical snapshot."""

    request: FastF1SessionRequest
    retrieved_at: datetime
    directory: Path
    manifest_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(
            self.request,
            FastF1SessionRequest,
        ):
            raise FastF1BatchProvenanceError("Invalid provenance race request.")

        if (
            not isinstance(self.retrieved_at, datetime)
            or self.retrieved_at.tzinfo is None
            or self.retrieved_at.utcoffset() is None
        ):
            raise FastF1BatchProvenanceError("Provenance timestamp must be timezone-aware.")

        normalized = self.retrieved_at.astimezone(UTC)

        object.__setattr__(
            self,
            "retrieved_at",
            normalized,
        )

        if not isinstance(self.directory, Path) or not self.directory.is_absolute():
            raise FastF1BatchProvenanceError("Provenance directory must be an absolute path.")

        expected_race = f"{self.request.season}_" f"{self.request.round}_race"

        expected_snapshot = "retrieved_" + normalized.strftime("%Y%m%dT%H%M%S%fZ")

        if self.directory.parent.name != expected_race:
            raise FastF1BatchProvenanceError("Provenance race directory mismatch.")

        if self.directory.name != expected_snapshot:
            raise FastF1BatchProvenanceError("Provenance snapshot directory mismatch.")

        try:
            FastF1PublicationIdentity(self.manifest_sha256)

        except FastF1PublicationIdentityError as exc:
            raise FastF1BatchProvenanceError("Invalid provenance manifest digest.") from exc

    @property
    def identity(self) -> FastF1PublicationIdentity:
        """Return the recorded publication identity."""

        return FastF1PublicationIdentity(self.manifest_sha256)

    @property
    def reference(self) -> FastF1SnapshotReference:
        """Reconstruct the exact snapshot reference."""

        return FastF1SnapshotReference(
            season=self.request.season,
            round_number=self.request.round,
            retrieved_at=self.retrieved_at,
            directory=self.directory,
        )

    @classmethod
    def capture(
        cls,
        reference: FastF1SnapshotReference,
    ) -> FastF1SnapshotProvenance:
        """Capture the manifest identity of an existing snapshot."""

        if not isinstance(
            reference,
            FastF1SnapshotReference,
        ):
            raise FastF1BatchProvenanceError("Invalid snapshot reference.")

        identity = FastF1PublicationIdentity.from_directory(reference.directory)

        return cls(
            request=FastF1SessionRequest(
                season=reference.season,
                round=reference.round_number,
            ),
            retrieved_at=reference.retrieved_at,
            directory=reference.directory,
            manifest_sha256=identity.manifest_sha256,
        )

    def verify(self) -> None:
        """Verify the snapshot against its recorded manifest identity."""

        try:
            self.identity.verify(self.directory)

        except (
            OSError,
            FastF1PublicationIdentityError,
        ) as exc:
            raise FastF1BatchProvenanceError(
                "Recorded snapshot provenance verification failed."
            ) from exc

    def to_payload(self) -> dict[str, object]:
        """Serialize the exact snapshot identity."""

        return {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "season": self.request.season,
            "round_number": self.request.round,
            "retrieved_at": self.retrieved_at.isoformat(),
            "directory": str(self.directory),
            "manifest_sha256": self.manifest_sha256,
        }

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, object],
    ) -> FastF1SnapshotProvenance:
        """Restore and validate serialized provenance."""

        expected_keys = {
            "schema_version",
            "season",
            "round_number",
            "retrieved_at",
            "directory",
            "manifest_sha256",
        }

        if not isinstance(payload, dict):
            raise FastF1BatchProvenanceError("Invalid provenance payload.")

        if set(payload) != expected_keys:
            raise FastF1BatchProvenanceError("Invalid provenance payload fields.")

        version = payload["schema_version"]
        season = payload["season"]
        round_number = payload["round_number"]
        retrieved_at = payload["retrieved_at"]
        directory = payload["directory"]
        digest = payload["manifest_sha256"]

        if type(version) is not int or version != PROVENANCE_SCHEMA_VERSION:
            raise FastF1BatchProvenanceError("Unsupported provenance schema version.")

        if (
            type(season) is not int
            or type(round_number) is not int
            or not isinstance(retrieved_at, str)
            or not isinstance(directory, str)
            or not isinstance(digest, str)
        ):
            raise FastF1BatchProvenanceError("Invalid provenance payload value types.")

        try:
            result = cls(
                request=FastF1SessionRequest(
                    season=season,
                    round=round_number,
                ),
                retrieved_at=datetime.fromisoformat(retrieved_at),
                directory=Path(directory),
                manifest_sha256=digest,
            )

        except ValueError as exc:
            raise FastF1BatchProvenanceError("Invalid serialized snapshot provenance.") from exc

        if result.to_payload() != payload:
            raise FastF1BatchProvenanceError("Noncanonical snapshot provenance payload.")

        return result

    @property
    def fingerprint(self) -> str:
        """Return the deterministic provenance fingerprint."""

        return provenance_fingerprint(self.to_payload())
