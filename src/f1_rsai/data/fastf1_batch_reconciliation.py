from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.data.fastf1_batch_intent import (
    AcquisitionIntentStage,
    FastF1AcquisitionIntent,
)
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentityError,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
    FastF1SnapshotReference,
)


class FastF1BatchReconciliationError(RuntimeError):
    """Raised when publication recovery cannot proceed safely."""


class ReconciliationStatus(StrEnum):
    """Result of examining an unfinished acquisition."""

    NOT_PUBLISHED = "not_published"
    RECOVERED = "recovered"


@dataclass(frozen=True, slots=True)
class FastF1ReconciliationResult:
    """Validated publication reconciliation result."""

    status: ReconciliationStatus
    reference: FastF1SnapshotReference | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, ReconciliationStatus):
            raise FastF1BatchReconciliationError("Invalid reconciliation status.")

        if self.status is ReconciliationStatus.RECOVERED:
            if not isinstance(
                self.reference,
                FastF1SnapshotReference,
            ):
                raise FastF1BatchReconciliationError(
                    "Recovered publication requires a snapshot reference."
                )

        elif self.reference is not None:
            raise FastF1BatchReconciliationError(
                "Unpublished acquisition cannot contain a snapshot reference."
            )


class FastF1BatchReconciler:
    """Recover exact publications from durable acquisition intents."""

    def __init__(
        self,
        catalog: FastF1SnapshotCatalog,
        offline: FastF1OfflineClient,
        *,
        require_publication_identity: bool = False,
    ) -> None:
        if type(require_publication_identity) is not bool:
            raise FastF1BatchReconciliationError(
                "Publication identity requirement must be boolean."
            )

        self.catalog = catalog
        self.offline = offline
        self.require_publication_identity = require_publication_identity

    def _verify_publication_identity(
        self,
        intent: FastF1AcquisitionIntent,
        reference: FastF1SnapshotReference,
        *,
        after_replay: bool = False,
    ) -> None:
        """Verify the durable manifest identity."""

        identity = intent.publication_identity

        if identity is None:
            if self.require_publication_identity:
                raise FastF1BatchReconciliationError(
                    "Expected publication manifest digest is missing."
                )

            return

        try:
            identity.verify(reference.directory)

        except (
            OSError,
            FastF1PublicationIdentityError,
        ) as exc:
            if after_replay:
                raise FastF1BatchReconciliationError(
                    "Publication manifest changed during replay."
                ) from exc

            raise FastF1BatchReconciliationError(
                "Publication manifest identity verification failed: "
                "identity mismatch or unreadable manifest."
            ) from exc

    def reconcile(
        self,
        intent: FastF1AcquisitionIntent,
    ) -> FastF1ReconciliationResult:
        """Determine whether an unfinished acquisition published."""

        if not isinstance(intent, FastF1AcquisitionIntent):
            raise FastF1BatchReconciliationError("Invalid acquisition intent.")

        if intent.stage is AcquisitionIntentStage.STARTED:
            return FastF1ReconciliationResult(
                status=ReconciliationStatus.NOT_PUBLISHED,
            )

        expected_timestamp = intent.expected_retrieved_at

        if expected_timestamp is None:
            raise FastF1BatchReconciliationError("Publication timestamp is unavailable.")

        references = self.catalog.discover(
            intent.request.season,
            intent.request.round,
        )

        matches = tuple(
            reference for reference in references if reference.retrieved_at == expected_timestamp
        )

        if not matches:
            return FastF1ReconciliationResult(
                status=ReconciliationStatus.NOT_PUBLISHED,
            )

        if len(matches) != 1:
            raise FastF1BatchReconciliationError("Expected publication is ambiguous.")

        reference = matches[0]

        if (
            reference.season != intent.request.season
            or reference.round_number != intent.request.round
        ):
            raise FastF1BatchReconciliationError("Publication race identity mismatch.")

        if reference.snapshot_name != intent.expected_snapshot_name:
            raise FastF1BatchReconciliationError("Publication directory identity mismatch.")

        self._verify_publication_identity(
            intent,
            reference,
        )

        result = self.offline.replay(reference)

        if result.data.request != intent.request:
            raise FastF1BatchReconciliationError("Recovered publication race identity mismatch.")

        self._verify_publication_identity(
            intent,
            reference,
            after_replay=True,
        )

        return FastF1ReconciliationResult(
            status=ReconciliationStatus.RECOVERED,
            reference=reference,
        )
