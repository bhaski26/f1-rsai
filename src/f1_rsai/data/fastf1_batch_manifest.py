from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
    provenance_fingerprint,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchResult,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
)
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
    FastF1PublicationIdentityError,
)

BATCH_MANIFEST_SCHEMA_VERSION = 1

SUCCESSFUL_STATUSES = frozenset(
    {
        BatchRaceStatus.ACQUIRED,
        BatchRaceStatus.REUSED,
    }
)


class FastF1BatchManifestError(ValueError):
    """Raised when batch manifest information is invalid."""


@dataclass(frozen=True, slots=True)
class FastF1BatchManifestEntry:
    """Final outcome and snapshot provenance for one race."""

    request: FastF1SessionRequest
    status: BatchRaceStatus
    provenance: FastF1SnapshotProvenance | None = None
    failure_kind: AcquisitionFailureKind | None = None

    def __post_init__(self) -> None:
        if not isinstance(
            self.request,
            FastF1SessionRequest,
        ):
            raise FastF1BatchManifestError("Invalid manifest race request.")

        if not isinstance(
            self.status,
            BatchRaceStatus,
        ):
            raise FastF1BatchManifestError("Invalid manifest race status.")

        if self.failure_kind is not None and not isinstance(
            self.failure_kind,
            AcquisitionFailureKind,
        ):
            raise FastF1BatchManifestError("Invalid manifest failure classification.")

        if self.status in SUCCESSFUL_STATUSES:
            if not isinstance(
                self.provenance,
                FastF1SnapshotProvenance,
            ):
                raise FastF1BatchManifestError("Successful outcome requires snapshot provenance.")

            if self.provenance.request != self.request:
                raise FastF1BatchManifestError("Manifest provenance race mismatch.")

            if self.failure_kind is not None:
                raise FastF1BatchManifestError("Successful outcome cannot contain a failure.")

        elif self.provenance is not None:
            raise FastF1BatchManifestError("Unsuccessful outcome cannot contain provenance.")

        if self.status is BatchRaceStatus.FAILED and self.failure_kind is None:
            raise FastF1BatchManifestError("Failed outcome requires a failure classification.")

        if (
            self.status is BatchRaceStatus.MISSING
            and self.failure_kind is not AcquisitionFailureKind.MISSING_DATA
        ):
            raise FastF1BatchManifestError("Missing outcome requires missing-data classification.")

        if self.status is BatchRaceStatus.SKIPPED and self.failure_kind is not None:
            raise FastF1BatchManifestError("Skipped outcome cannot contain a failure.")

    @property
    def successful(self) -> bool:
        return self.status in SUCCESSFUL_STATUSES

    def to_payload(self) -> dict[str, object]:
        return {
            "season": self.request.season,
            "round_number": self.request.round,
            "status": self.status.value,
            "failure_kind": (self.failure_kind.value if self.failure_kind is not None else None),
            "provenance": (self.provenance.to_payload() if self.provenance is not None else None),
        }


@dataclass(frozen=True, slots=True)
class FastF1BatchManifest:
    """Immutable description of a completed batch execution."""

    request: FastF1BatchRequest
    execution_fingerprint: str
    created_at: datetime
    entries: tuple[FastF1BatchManifestEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(
            self.request,
            FastF1BatchRequest,
        ):
            raise FastF1BatchManifestError("Invalid manifest batch request.")

        try:
            FastF1PublicationIdentity(self.execution_fingerprint)

        except FastF1PublicationIdentityError as exc:
            raise FastF1BatchManifestError("Invalid execution fingerprint.") from exc

        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise FastF1BatchManifestError("Manifest creation timestamp must be timezone-aware.")

        object.__setattr__(
            self,
            "created_at",
            self.created_at.astimezone(UTC),
        )

        if not isinstance(self.entries, tuple):
            raise FastF1BatchManifestError("Manifest entries must be an immutable tuple.")

        if not all(isinstance(entry, FastF1BatchManifestEntry) for entry in self.entries):
            raise FastF1BatchManifestError("Invalid batch manifest entry.")

        identities = tuple(entry.request for entry in self.entries)

        if identities != self.request.races:
            raise FastF1BatchManifestError("Manifest entries do not match the batch request.")

    @classmethod
    def from_result(
        cls,
        result: FastF1BatchResult,
        *,
        execution_fingerprint: str,
        created_at: datetime | None = None,
    ) -> FastF1BatchManifest:
        """Capture a batch result and its current snapshot identities."""

        if not isinstance(
            result,
            FastF1BatchResult,
        ):
            raise FastF1BatchManifestError("Invalid batch result.")

        entries = tuple(
            FastF1BatchManifestEntry(
                request=outcome.request,
                status=outcome.status,
                provenance=(
                    FastF1SnapshotProvenance.capture(outcome.reference)
                    if outcome.reference is not None
                    else None
                ),
                failure_kind=outcome.failure_kind,
            )
            for outcome in result.outcomes
        )

        return cls(
            request=result.request,
            execution_fingerprint=execution_fingerprint,
            created_at=(created_at if created_at is not None else datetime.now(UTC)),
            entries=entries,
        )

    def count(
        self,
        status: BatchRaceStatus,
    ) -> int:
        return sum(entry.status is status for entry in self.entries)

    @property
    def total_races(self) -> int:
        return len(self.entries)

    @property
    def successful_count(self) -> int:
        return sum(entry.successful for entry in self.entries)

    @property
    def coverage_fraction(self) -> float:
        return self.successful_count / self.total_races

    @property
    def complete_success(self) -> bool:
        return self.successful_count == self.total_races

    def verify_publications(self) -> None:
        """Verify every recorded successful snapshot identity."""

        for entry in self.entries:
            if entry.provenance is not None:
                entry.provenance.verify()

    def coverage_payload(self) -> dict[str, object]:
        """Return the complete acquisition coverage summary."""

        return {
            "total": self.total_races,
            "successful": self.successful_count,
            "acquired": self.count(BatchRaceStatus.ACQUIRED),
            "reused": self.count(BatchRaceStatus.REUSED),
            "missing": self.count(BatchRaceStatus.MISSING),
            "failed": self.count(BatchRaceStatus.FAILED),
            "skipped": self.count(BatchRaceStatus.SKIPPED),
            "coverage_fraction": self.coverage_fraction,
            "complete_success": self.complete_success,
        }

    def dataset_payload(self) -> dict[str, object]:
        """Return content identity independently of execution timing."""

        return {
            "schema_version": BATCH_MANIFEST_SCHEMA_VERSION,
            "requested_races": [
                {
                    "season": race.season,
                    "round_number": race.round,
                }
                for race in self.request.races
            ],
            "snapshots": [
                entry.provenance.to_payload()
                for entry in self.entries
                if entry.provenance is not None
            ],
        }

    @property
    def dataset_fingerprint(self) -> str:
        """Identify the exact requested dataset and available snapshots."""

        return provenance_fingerprint(self.dataset_payload())

    def to_payload(self) -> dict[str, object]:
        """Serialize the complete execution manifest."""

        return {
            "schema_version": BATCH_MANIFEST_SCHEMA_VERSION,
            "execution_fingerprint": self.execution_fingerprint,
            "dataset_fingerprint": self.dataset_fingerprint,
            "created_at": self.created_at.isoformat(),
            "coverage": self.coverage_payload(),
            "entries": [entry.to_payload() for entry in self.entries],
        }

    @property
    def fingerprint(self) -> str:
        """Identify the complete execution manifest."""

        return provenance_fingerprint(self.to_payload())
