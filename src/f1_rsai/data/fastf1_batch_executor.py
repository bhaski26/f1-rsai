from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import monotonic

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_batch_contract import (
    BatchFailurePolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_planner import (
    BatchAction,
    FastF1BatchPlanItem,
    FastF1BatchPlanner,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchProgress,
    FastF1BatchRaceResult,
    FastF1BatchResult,
)
from f1_rsai.data.fastf1_config import AcquisitionMode
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_scheduled_access import (
    FastF1ScheduledAccess,
    provider_failure_kind,
    requires_batch_stop,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
    FastF1SnapshotReference,
)
from f1_rsai.data.ingestion.fastf1_raw import FastF1RawIngestor

ProgressCallback = Callable[
    [FastF1BatchProgress, FastF1BatchRaceResult],
    None,
]


class FastF1BatchExecutionError(RuntimeError):
    """Raised when batch execution cannot proceed safely."""


class FastF1BatchExecutor:
    """Execute historical race acquisition sequentially."""

    def __init__(
        self,
        config: FastF1BatchConfig,
    ) -> None:
        if not isinstance(config, FastF1BatchConfig):
            raise FastF1BatchExecutionError("Invalid batch configuration.")

        self.config = config

        self.planner = FastF1BatchPlanner(config)

        self.client = FastF1Client(config=config.acquisition)

        self.offline = FastF1OfflineClient(raw_dir=config.acquisition.raw_dir)

        self.catalog = FastF1SnapshotCatalog(config.acquisition.raw_dir)

        self.ingestor = FastF1RawIngestor(
            client=self.client,
            raw_dir=config.acquisition.raw_dir,
        )

        self.scheduled_access = FastF1ScheduledAccess(
            config.acquisition,
            minimum_interval_seconds=(config.minimum_interval_seconds),
            rate_limit_cooldown_seconds=(config.rate_limit_cooldown_seconds),
        )

    def _fetch_race(
        self,
        request: FastF1SessionRequest,
    ) -> FastF1SessionData:
        """Acquire through the shared provider scheduler."""

        return self.scheduled_access.execute(lambda: self.client.fetch_race(request))

    def _validate_reference(
        self,
        item: FastF1BatchPlanItem,
        reference: FastF1SnapshotReference,
    ) -> None:
        result = self.offline.replay(reference)

        if result.data.request != item.request:
            raise FastF1BatchExecutionError("Snapshot race identity does not match request.")

    def _find_published_reference(
        self,
        item: FastF1BatchPlanItem,
        directory: Path,
    ) -> FastF1SnapshotReference:
        references = self.catalog.discover(
            item.request.season,
            item.request.round,
        )

        matches = tuple(reference for reference in references if reference.directory == directory)

        if len(matches) != 1:
            raise FastF1BatchExecutionError("Published snapshot could not be identified uniquely.")

        return matches[0]

    def _execute_item(
        self,
        item: FastF1BatchPlanItem,
    ) -> FastF1BatchRaceResult:
        started = monotonic()

        if item.action is BatchAction.MISSING:
            return FastF1BatchRaceResult(
                request=item.request,
                status=BatchRaceStatus.MISSING,
                failure_kind=AcquisitionFailureKind.MISSING_DATA,
                elapsed_seconds=monotonic() - started,
            )

        if item.action is BatchAction.REUSE:
            reference = item.reference

            if reference is None:
                raise FastF1BatchExecutionError("Reuse action has no snapshot reference.")

            self._validate_reference(
                item,
                reference,
            )

            return FastF1BatchRaceResult(
                request=item.request,
                status=BatchRaceStatus.REUSED,
                reference=reference,
                elapsed_seconds=monotonic() - started,
            )

        if self.config.acquisition.mode is AcquisitionMode.SNAPSHOT_ONLY:
            raise FastF1BatchExecutionError("Snapshot-only execution cannot acquire new data.")

        data = self._fetch_race(item.request)

        if data.request != item.request:
            raise FastF1BatchExecutionError("Acquired race identity does not match request.")

        directory = self.ingestor.save(data)

        reference = self._find_published_reference(
            item,
            directory,
        )

        self._validate_reference(
            item,
            reference,
        )

        return FastF1BatchRaceResult(
            request=item.request,
            status=BatchRaceStatus.ACQUIRED,
            reference=reference,
            elapsed_seconds=monotonic() - started,
        )

    @staticmethod
    def _failure_kind(
        error: Exception,
    ) -> AcquisitionFailureKind:
        if isinstance(
            error,
            FastF1BatchExecutionError,
        ):
            return AcquisitionFailureKind.INVALID_DATA

        return provider_failure_kind(error)

    @staticmethod
    def _requires_stop(
        error: Exception,
    ) -> bool:
        return requires_batch_stop(error)

    @staticmethod
    def _progress(
        request: FastF1BatchRequest,
        outcomes: list[FastF1BatchRaceResult],
    ) -> FastF1BatchProgress:
        return FastF1BatchProgress(
            total=request.race_count,
            completed=len(outcomes),
            successful=sum(outcome.successful for outcome in outcomes),
            failed=sum(outcome.status is BatchRaceStatus.FAILED for outcome in outcomes),
            missing=sum(outcome.status is BatchRaceStatus.MISSING for outcome in outcomes),
            skipped=sum(outcome.status is BatchRaceStatus.SKIPPED for outcome in outcomes),
        )

    def execute(
        self,
        request: FastF1BatchRequest,
        *,
        progress_callback: ProgressCallback | None = None,
    ) -> FastF1BatchResult:
        if progress_callback is not None and not callable(progress_callback):
            raise FastF1BatchExecutionError("Progress callback must be callable.")

        plan = self.planner.build(request)

        outcomes: list[FastF1BatchRaceResult] = []

        stopped = False

        for item in plan.items:
            started = monotonic()
            unsafe_failure = False

            if stopped:
                outcome = FastF1BatchRaceResult(
                    request=item.request,
                    status=BatchRaceStatus.SKIPPED,
                )

            else:
                try:
                    outcome = self._execute_item(item)

                except Exception as error:  # noqa: BLE001
                    kind = self._failure_kind(error)

                    unsafe_failure = self._requires_stop(error)

                    outcome = FastF1BatchRaceResult(
                        request=item.request,
                        status=BatchRaceStatus.FAILED,
                        failure_kind=kind,
                        elapsed_seconds=monotonic() - started,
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
