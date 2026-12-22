from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic, sleep

from f1_rsai.data.fastf1_batch_checkpoint import (
    FastF1BatchCheckpoint,
)
from f1_rsai.data.fastf1_batch_contract import (
    BatchFailurePolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_executor import (
    FastF1BatchExecutionError,
    FastF1BatchExecutor,
    ProgressCallback,
)
from f1_rsai.data.fastf1_batch_intent import (
    AcquisitionIntentStage,
    FastF1AcquisitionIntent,
)
from f1_rsai.data.fastf1_batch_lock import FastF1BatchLock
from f1_rsai.data.fastf1_batch_planner import (
    BatchAction,
    FastF1BatchPlanItem,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
)
from f1_rsai.data.fastf1_batch_reconciliation import (
    FastF1BatchReconciler,
    ReconciliationStatus,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
    FastF1BatchResult,
)
from f1_rsai.data.fastf1_config import AcquisitionMode
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_publication_binding import (
    FastF1PublicationBinding,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)


class FastF1BatchResumeError(RuntimeError):
    """Raised when persistent execution cannot resume safely."""


class FastF1ResumableBatchExecutor(FastF1BatchExecutor):
    """Execute historical acquisition with durable recovery."""

    def __init__(
        self,
        config: FastF1BatchConfig,
        *,
        checkpoint_dir: Path | str,
    ) -> None:
        super().__init__(config)

        self.checkpoint_dir = Path(checkpoint_dir)

        self.batch_lock = FastF1BatchLock(
            config.acquisition.raw_dir,
            timeout_seconds=config.acquisition.lock_timeout_seconds,
        )

        self.reconciler = FastF1BatchReconciler(
            self.catalog, self.offline, require_publication_identity=True
        )

    def checkpoint_for(
        self,
        request: FastF1BatchRequest,
    ) -> FastF1BatchCheckpoint:
        return FastF1BatchCheckpoint(
            self.checkpoint_dir,
            request,
            config=self.config,
        )

    def _recover_reference(
        self,
        item: FastF1BatchPlanItem,
        row: dict[str, object],
        checkpoint: FastF1BatchCheckpoint,
    ) -> FastF1SnapshotReference:
        """Recover a snapshot using its persistent provenance."""

        directory = row["snapshot_directory"]

        if not isinstance(directory, str):
            raise FastF1BatchResumeError("Persisted snapshot directory is invalid.")

        provenance = checkpoint.load_provenance(Path(directory))

        if provenance is None:
            raise FastF1BatchResumeError(
                "Previously successful snapshot lacks trusted provenance. "
                "Explicit legacy checkpoint recovery is required."
            )

        if provenance.request != item.request:
            raise FastF1BatchResumeError("Persisted snapshot provenance race mismatch.")

        provenance.verify()

        references = self.catalog.discover(
            item.request.season,
            item.request.round,
        )

        matches = tuple(
            reference for reference in references if reference.directory == Path(directory)
        )

        if len(matches) != 1:
            raise FastF1BatchResumeError("Persisted snapshot is no longer available.")

        reference = matches[0]

        if provenance.reference != reference:
            raise FastF1BatchResumeError("Persisted snapshot reference has changed.")

        self._validate_reference(
            item,
            reference,
        )

        provenance.verify()

        return reference

    def _recover_success(
        self,
        item: FastF1BatchPlanItem,
        row: dict[str, object],
        checkpoint: FastF1BatchCheckpoint,
    ) -> FastF1BatchRaceResult:
        """Return a verified previously completed race outcome."""

        started = monotonic()

        reference = self._recover_reference(
            item,
            row,
            checkpoint,
        )

        return FastF1BatchRaceResult(
            request=item.request,
            status=BatchRaceStatus.REUSED,
            reference=reference,
            elapsed_seconds=monotonic() - started,
        )

    @staticmethod
    def _wait_for_cooldown(
        checkpoint: FastF1BatchCheckpoint,
    ) -> None:
        deadline = checkpoint.load_cooldown()

        if deadline is None:
            return

        while True:
            remaining = (deadline - datetime.now(UTC)).total_seconds()

            if remaining <= 0:
                return

            sleep(min(remaining, 60.0))

    def _cooldown_deadline(
        self,
        item: FastF1BatchPlanItem,
        outcome: FastF1BatchRaceResult,
    ) -> datetime | None:
        if (
            self.config.acquisition.mode is not AcquisitionMode.ONLINE
            or item.action is not BatchAction.ACQUIRE
        ):
            return None

        delay = self.config.minimum_interval_seconds

        if outcome.failure_kind is AcquisitionFailureKind.RATE_LIMIT:
            delay = max(
                delay,
                self.config.rate_limit_cooldown_seconds,
            )

        return datetime.now(UTC) + timedelta(seconds=delay)

    def _reconcile_pending(
        self,
        checkpoint: FastF1BatchCheckpoint,
    ) -> None:
        intent = checkpoint.load_intent()

        if intent is None:
            return

        started = monotonic()

        try:
            result = self.reconciler.reconcile(intent)

        except Exception as error:
            raise FastF1BatchResumeError(
                "Unfinished acquisition could not be "
                "reconciled safely. Intent has been retained."
            ) from error

        item = FastF1BatchPlanItem(
            request=intent.request,
            action=BatchAction.ACQUIRE,
        )

        if result.status is ReconciliationStatus.RECOVERED:
            if result.reference is None:
                raise FastF1BatchResumeError("Recovered publication has no reference.")

            outcome = FastF1BatchRaceResult(
                request=intent.request,
                status=BatchRaceStatus.ACQUIRED,
                reference=result.reference,
                elapsed_seconds=monotonic() - started,
            )

        else:
            outcome = FastF1BatchRaceResult(
                request=intent.request,
                status=BatchRaceStatus.FAILED,
                failure_kind=AcquisitionFailureKind.UNKNOWN,
                elapsed_seconds=monotonic() - started,
            )

        checkpoint.record(
            outcome,
            cooldown_until=self._cooldown_deadline(
                item,
                outcome,
            ),
            resolve_intent=intent,
        )

    def _execute_acquisition(
        self,
        item: FastF1BatchPlanItem,
        checkpoint: FastF1BatchCheckpoint,
    ) -> tuple[FastF1BatchRaceResult, bool]:
        if self.config.acquisition.mode is AcquisitionMode.SNAPSHOT_ONLY:
            raise FastF1BatchResumeError("Snapshot-only execution cannot acquire data.")

        if self.config.acquisition.mode is AcquisitionMode.ONLINE:
            self._wait_for_cooldown(checkpoint)

        started = monotonic()

        intent = checkpoint.begin_intent(item.request)

        try:
            data = self._fetch_race(item.request)

            if data.request != item.request:
                raise FastF1BatchExecutionError("Acquired race identity does not match request.")

        except Exception as error:  # noqa: BLE001
            outcome = FastF1BatchRaceResult(
                request=item.request,
                status=BatchRaceStatus.FAILED,
                failure_kind=self._failure_kind(error),
                elapsed_seconds=monotonic() - started,
            )

            checkpoint.record(
                outcome,
                cooldown_until=self._cooldown_deadline(
                    item,
                    outcome,
                ),
                resolve_intent=intent,
            )

            return outcome, self._requires_stop(error)

        prepared: FastF1AcquisitionIntent | None = None

        def prepare_publication(
            binding: FastF1PublicationBinding,
        ) -> None:
            nonlocal prepared

            if prepared is not None:
                raise FastF1BatchResumeError("Publication was prepared more than once.")

            directory = binding.destination_directory

            candidate = intent.prepare_publication(
                data.retrieved_at,
                manifest_sha256=binding.identity.manifest_sha256,
            )

            expected_directory = (
                Path(self.config.acquisition.raw_dir)
                / f"{item.request.season}_{item.request.round}_race"
                / directory.name
            )

            if (
                directory != expected_directory
                or directory.name != candidate.expected_snapshot_name
            ):
                raise FastF1BatchResumeError("Publication destination does not match intent.")

            binding.verify_staging()

            prepared = checkpoint.prepare_publication(
                intent,
                data.retrieved_at,
                manifest_sha256=binding.identity.manifest_sha256,
            )

            if prepared != candidate:
                raise FastF1BatchResumeError(
                    "Persisted publication identity does not match preparation."
                )

        try:
            directory = self.ingestor.save(
                data,
                bind_publication=prepare_publication,
            )

        except Exception as error:
            raise FastF1BatchResumeError(
                "Snapshot publication failed. " "Acquisition intent has been retained."
            ) from error

        if (
            prepared is None
            or prepared.stage is not AcquisitionIntentStage.PUBLICATION_PENDING
            or prepared.publication_identity is None
        ):
            raise FastF1BatchResumeError("Snapshot publication bypassed durable preparation.")

        identity = prepared.publication_identity

        try:
            reference = self._find_published_reference(
                item,
                directory,
            )

            identity.verify(reference.directory)

            self._validate_reference(
                item,
                reference,
            )

            identity.verify(reference.directory)

        except Exception as error:
            raise FastF1BatchResumeError(
                "Published snapshot failed validation. " "Acquisition intent has been retained."
            ) from error

        outcome = FastF1BatchRaceResult(
            request=item.request,
            status=BatchRaceStatus.ACQUIRED,
            reference=reference,
            elapsed_seconds=monotonic() - started,
        )

        checkpoint.record(
            outcome,
            cooldown_until=self._cooldown_deadline(
                item,
                outcome,
            ),
            resolve_intent=prepared,
        )

        return outcome, False

    def _execute_non_acquisition(
        self,
        item: FastF1BatchPlanItem,
        checkpoint: FastF1BatchCheckpoint,
    ) -> tuple[FastF1BatchRaceResult, bool]:
        """Execute reuse or missing-data handling with provenance."""

        started = monotonic()
        unsafe_failure = False

        provenance: FastF1SnapshotProvenance | None = None

        try:
            if item.action is BatchAction.REUSE:
                if item.reference is None:
                    raise FastF1BatchResumeError("Reuse plan has no snapshot reference.")

                provenance = checkpoint.load_provenance(item.reference.directory)

                if provenance is None:
                    provenance = FastF1SnapshotProvenance.capture(item.reference)

                provenance.verify()

            outcome = self._execute_item(item)

            if outcome.successful:
                if provenance is None or outcome.reference != provenance.reference:
                    raise FastF1BatchResumeError("Reused snapshot provenance mismatch.")

                provenance.verify()

        except Exception as error:  # noqa: BLE001
            unsafe_failure = (
                self._requires_stop(error)
                or provenance is not None
                or item.action is BatchAction.REUSE
            )

            provenance = None

            outcome = FastF1BatchRaceResult(
                request=item.request,
                status=BatchRaceStatus.FAILED,
                failure_kind=self._failure_kind(error),
                elapsed_seconds=monotonic() - started,
            )

        checkpoint.record(
            outcome,
            provenance=provenance,
        )

        return outcome, unsafe_failure

    def _validate_completed(
        self,
        request: FastF1BatchRequest,
        checkpoint: FastF1BatchCheckpoint,
    ) -> dict[tuple[int, int], FastF1BatchRaceResult]:
        persisted = {(row["season"], row["round_number"]): row for row in checkpoint.load()}

        completed: dict[
            tuple[int, int],
            FastF1BatchRaceResult,
        ] = {}

        for race in request.races:
            identity = (race.season, race.round)
            previous = persisted.get(identity)

            if previous is None:
                continue

            if previous["status"] not in (
                BatchRaceStatus.ACQUIRED.value,
                BatchRaceStatus.REUSED.value,
            ):
                continue

            item = FastF1BatchPlanItem(
                request=race,
                action=BatchAction.ACQUIRE,
            )

            try:
                completed[identity] = self._recover_success(item, previous, checkpoint)

            except Exception as error:
                raise FastF1BatchResumeError(
                    "Previously successful snapshot failed "
                    "revalidation. Explicit recovery is required."
                ) from error

        return completed

    def _execute_persistent(
        self,
        request: FastF1BatchRequest,
        checkpoint: FastF1BatchCheckpoint,
        progress_callback: ProgressCallback | None,
    ) -> FastF1BatchResult:
        checkpoint.initialize()

        checkpoint.load_history()
        checkpoint.load_cooldown()

        completed = self._validate_completed(
            request,
            checkpoint,
        )

        pending = checkpoint.load_intent()

        self._reconcile_pending(checkpoint)

        if pending is not None:
            identity = (
                pending.request.season,
                pending.request.round,
            )

            for row in checkpoint.load():
                if (
                    row["season"],
                    row["round_number"],
                ) != identity:
                    continue

                if row["status"] == BatchRaceStatus.ACQUIRED.value:
                    item = FastF1BatchPlanItem(
                        request=pending.request,
                        action=BatchAction.ACQUIRE,
                    )

                    completed[identity] = self._recover_success(item, row, checkpoint)

        plan = self.planner.build(request)

        outcomes: list[FastF1BatchRaceResult] = []
        stopped = False

        for item in plan.items:
            identity = (
                item.request.season,
                item.request.round,
            )

            unsafe_failure = False

            if identity in completed:
                outcome = completed[identity]

            elif stopped:
                outcome = FastF1BatchRaceResult(
                    request=item.request,
                    status=BatchRaceStatus.SKIPPED,
                )

                checkpoint.record(outcome)

            elif item.action is BatchAction.ACQUIRE:
                outcome, unsafe_failure = self._execute_acquisition(
                    item,
                    checkpoint,
                )

            else:
                outcome, unsafe_failure = self._execute_non_acquisition(
                    item,
                    checkpoint,
                )

            if unsafe_failure or (
                not outcome.successful and self.config.failure_policy is BatchFailurePolicy.STOP
            ):
                stopped = True

            outcomes.append(outcome)

            if progress_callback is not None:
                progress_callback(
                    self._progress(
                        request,
                        outcomes,
                    ),
                    outcome,
                )

        return FastF1BatchResult(
            request=request,
            outcomes=tuple(outcomes),
        )

    def execute(
        self,
        request: FastF1BatchRequest,
        *,
        progress_callback: ProgressCallback | None = None,
    ) -> FastF1BatchResult:
        if not isinstance(request, FastF1BatchRequest):
            raise FastF1BatchResumeError("Invalid batch request.")

        if progress_callback is not None and not callable(progress_callback):
            raise FastF1BatchResumeError("Progress callback must be callable.")

        checkpoint = self.checkpoint_for(request)

        with (
            self.batch_lock.acquire(),
            checkpoint.execution_lock(),
        ):
            return self._execute_persistent(
                request,
                checkpoint,
                progress_callback,
            )
