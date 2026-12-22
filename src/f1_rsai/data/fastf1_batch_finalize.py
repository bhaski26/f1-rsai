from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from f1_rsai.data.fastf1_batch_checkpoint import (
    FastF1BatchCheckpoint,
)
from f1_rsai.data.fastf1_batch_manifest import (
    SUCCESSFUL_STATUSES,
    FastF1BatchManifest,
    FastF1BatchManifestEntry,
)
from f1_rsai.data.fastf1_batch_manifest_store import (
    FastF1BatchManifestStore,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchResult,
)


class FastF1BatchFinalizationError(RuntimeError):
    """Raised when a batch cannot be finalized safely."""


def _build_manifest_locked(
    result: FastF1BatchResult,
    checkpoint: FastF1BatchCheckpoint,
    *,
    created_at: datetime | None = None,
) -> FastF1BatchManifest:
    if result.request != checkpoint.request:
        raise FastF1BatchFinalizationError("Batch result does not match checkpoint request.")

    if checkpoint.config is None:
        raise FastF1BatchFinalizationError(
            "Finalization requires a configuration-bound checkpoint."
        )

    if checkpoint.load_intent() is not None:
        raise FastF1BatchFinalizationError("Cannot finalize an unresolved acquisition.")

    rows = checkpoint.load()
    history = checkpoint.load_history()

    checkpoint.load_cooldown()

    latest = {(row["season"], row["round_number"]): row for row in rows}

    historical_latest: dict[
        tuple[object, object],
        dict[str, object],
    ] = {}

    for history_row in history:
        identity = (
            history_row["season"],
            history_row["round_number"],
        )

        historical_latest[identity] = {
            key: value for key, value in history_row.items() if key != "sequence"
        }

    if historical_latest != latest:
        raise FastF1BatchFinalizationError("Latest checkpoint outcomes disagree with history.")

    if len(rows) != len(result.request.races):
        raise FastF1BatchFinalizationError("Checkpoint does not contain every requested race.")

    provenances = {
        provenance.directory: provenance for provenance in checkpoint.load_all_provenance()
    }

    historical_directories = {
        history_row["snapshot_directory"]
        for history_row in history
        if history_row["snapshot_directory"] is not None
    }

    for directory in provenances:
        if str(directory) not in historical_directories:
            raise FastF1BatchFinalizationError("Checkpoint contains orphan snapshot provenance.")

    entries: list[FastF1BatchManifestEntry] = []

    for outcome in result.outcomes:
        identity = (
            outcome.request.season,
            outcome.request.round,
        )

        persisted_row = latest.get(identity)

        if persisted_row is None:
            raise FastF1BatchFinalizationError("Requested race is absent from checkpoint.")

        status_value = persisted_row["status"]

        if not isinstance(status_value, str):
            raise FastF1BatchFinalizationError("Invalid persisted outcome status.")

        persisted_status = BatchRaceStatus(status_value)

        expected_failure = outcome.failure_kind.value if outcome.failure_kind is not None else None

        if persisted_row["failure_kind"] != expected_failure:
            raise FastF1BatchFinalizationError(
                "Result failure classification differs from checkpoint."
            )

        provenance = None

        if outcome.successful:
            if persisted_status not in SUCCESSFUL_STATUSES:
                raise FastF1BatchFinalizationError(
                    "Successful result has no successful checkpoint."
                )

            reference = outcome.reference

            if reference is None:
                raise FastF1BatchFinalizationError("Successful result has no snapshot reference.")

            if persisted_row["snapshot_directory"] != str(reference.directory):
                raise FastF1BatchFinalizationError("Result snapshot differs from checkpoint.")

            provenance = provenances.get(reference.directory)

            if provenance is None:
                raise FastF1BatchFinalizationError("Successful snapshot lacks trusted provenance.")

            if provenance.request != outcome.request or provenance.reference != reference:
                raise FastF1BatchFinalizationError("Persisted provenance differs from result.")

            try:
                provenance.verify()

            except (OSError, ValueError) as error:
                raise FastF1BatchFinalizationError(
                    "Persisted snapshot identity verification failed."
                ) from error

        else:
            if persisted_status is not outcome.status:
                raise FastF1BatchFinalizationError("Unsuccessful result differs from checkpoint.")

            if persisted_row["snapshot_directory"] is not None:
                raise FastF1BatchFinalizationError("Unsuccessful checkpoint contains a snapshot.")

        entries.append(
            FastF1BatchManifestEntry(
                request=outcome.request,
                status=outcome.status,
                provenance=provenance,
                failure_kind=outcome.failure_kind,
            )
        )

    return FastF1BatchManifest(
        request=result.request,
        execution_fingerprint=checkpoint.fingerprint,
        created_at=(created_at if created_at is not None else datetime.now(UTC)),
        entries=tuple(entries),
    )


def build_checkpoint_manifest(
    result: FastF1BatchResult,
    checkpoint: FastF1BatchCheckpoint,
    *,
    created_at: datetime | None = None,
) -> FastF1BatchManifest:
    """Build a manifest using persisted snapshot identities."""

    with checkpoint.execution_lock():
        return _build_manifest_locked(
            result,
            checkpoint,
            created_at=created_at,
        )


def finalize_batch(
    result: FastF1BatchResult,
    checkpoint: FastF1BatchCheckpoint,
    store: FastF1BatchManifestStore,
    *,
    created_at: datetime | None = None,
) -> tuple[FastF1BatchManifest, Path]:
    """Validate and publish a checkpoint-authoritative manifest."""

    with checkpoint.execution_lock():
        manifest = _build_manifest_locked(
            result,
            checkpoint,
            created_at=created_at,
        )

        path = store.save(
            manifest,
            verify_publications=True,
        )

        restored = store.load(
            manifest.fingerprint,
            verify_publications=True,
        )

        if restored != manifest:
            raise FastF1BatchFinalizationError("Stored manifest differs from finalized manifest.")

        return manifest, path
