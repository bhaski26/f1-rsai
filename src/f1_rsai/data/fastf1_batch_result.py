from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import FastF1BatchRequest
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_snapshot_catalog import FastF1SnapshotReference


class FastF1BatchResultError(ValueError):
    """Raised when batch execution results are inconsistent."""


class BatchRaceStatus(StrEnum):
    ACQUIRED = "acquired"
    REUSED = "reused"
    MISSING = "missing"
    FAILED = "failed"
    SKIPPED = "skipped"


SUCCESSFUL_STATUSES = frozenset(
    {
        BatchRaceStatus.ACQUIRED,
        BatchRaceStatus.REUSED,
    }
)


@dataclass(frozen=True, slots=True)
class FastF1BatchRaceResult:
    """Structured outcome of one race acquisition."""

    request: FastF1SessionRequest
    status: BatchRaceStatus
    elapsed_seconds: float = 0.0
    reference: FastF1SnapshotReference | None = None
    failure_kind: AcquisitionFailureKind | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, FastF1SessionRequest):
            raise FastF1BatchResultError("Invalid race request.")

        if not isinstance(self.status, BatchRaceStatus):
            raise FastF1BatchResultError("Invalid race status.")

        if type(self.elapsed_seconds) not in (int, float):
            raise FastF1BatchResultError("Elapsed time must be numeric.")

        if self.elapsed_seconds < 0 or not math.isfinite(self.elapsed_seconds):
            raise FastF1BatchResultError("Invalid elapsed time.")

        if self.status in SUCCESSFUL_STATUSES:
            if not isinstance(
                self.reference,
                FastF1SnapshotReference,
            ):
                raise FastF1BatchResultError("Successful acquisition requires a snapshot.")

            if (
                self.reference.season != self.request.season
                or self.reference.round_number != self.request.round
            ):
                raise FastF1BatchResultError("Snapshot identity does not match race request.")

            if self.failure_kind is not None:
                raise FastF1BatchResultError("Successful acquisition cannot contain a failure.")

        else:
            if self.reference is not None:
                raise FastF1BatchResultError("Unsuccessful acquisition cannot contain a snapshot.")

            if self.status is BatchRaceStatus.FAILED:
                if not isinstance(
                    self.failure_kind,
                    AcquisitionFailureKind,
                ):
                    raise FastF1BatchResultError("Failed acquisition requires a failure category.")

            elif self.status is BatchRaceStatus.MISSING:
                if self.failure_kind is not AcquisitionFailureKind.MISSING_DATA:
                    raise FastF1BatchResultError(
                        "Missing acquisition requires missing-data status."
                    )

            elif self.failure_kind is not None:
                raise FastF1BatchResultError("Skipped acquisition cannot contain a failure.")

    @property
    def successful(self) -> bool:
        return self.status in SUCCESSFUL_STATUSES


@dataclass(frozen=True, slots=True)
class FastF1BatchProgress:
    """Immutable execution progress notification."""

    total: int
    completed: int
    successful: int
    failed: int
    missing: int
    skipped: int

    def __post_init__(self) -> None:
        values = (
            self.total,
            self.completed,
            self.successful,
            self.failed,
            self.missing,
            self.skipped,
        )

        if any(type(value) is not int or value < 0 for value in values):
            raise FastF1BatchResultError("Progress counters must be nonnegative integers.")

        if self.completed > self.total:
            raise FastF1BatchResultError("Completed count exceeds total.")

        if self.successful + self.failed + self.missing + self.skipped != self.completed:
            raise FastF1BatchResultError("Progress counters are inconsistent.")

    @property
    def completion_fraction(self) -> float:
        if self.total == 0:
            return 1.0

        return self.completed / self.total

    @property
    def coverage_fraction(self) -> float:
        if self.total == 0:
            return 1.0

        return self.successful / self.total


@dataclass(frozen=True, slots=True)
class FastF1BatchResult:
    """Complete outcome of a batch acquisition."""

    request: FastF1BatchRequest
    outcomes: tuple[FastF1BatchRaceResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(
            self.request,
            FastF1BatchRequest,
        ):
            raise FastF1BatchResultError("Invalid batch request.")

        if not isinstance(self.outcomes, tuple):
            raise FastF1BatchResultError("Batch outcomes must be a tuple.")

        if not all(isinstance(outcome, FastF1BatchRaceResult) for outcome in self.outcomes):
            raise FastF1BatchResultError("Invalid race outcome.")

        identities = tuple(outcome.request for outcome in self.outcomes)

        if identities != self.request.races:
            raise FastF1BatchResultError("Batch outcomes do not match requested races.")

    def count(
        self,
        status: BatchRaceStatus,
    ) -> int:
        return sum(outcome.status is status for outcome in self.outcomes)

    @property
    def acquired_count(self) -> int:
        return self.count(BatchRaceStatus.ACQUIRED)

    @property
    def reused_count(self) -> int:
        return self.count(BatchRaceStatus.REUSED)

    @property
    def failed_count(self) -> int:
        return self.count(BatchRaceStatus.FAILED)

    @property
    def missing_count(self) -> int:
        return self.count(BatchRaceStatus.MISSING)

    @property
    def skipped_count(self) -> int:
        return self.count(BatchRaceStatus.SKIPPED)

    @property
    def successful_count(self) -> int:
        return self.acquired_count + self.reused_count

    @property
    def complete_success(self) -> bool:
        return self.successful_count == self.request.race_count

    @property
    def coverage_fraction(self) -> float:
        return self.successful_count / self.request.race_count

    @property
    def progress(self) -> FastF1BatchProgress:
        return FastF1BatchProgress(
            total=self.request.race_count,
            completed=len(self.outcomes),
            successful=self.successful_count,
            failed=self.failed_count,
            missing=self.missing_count,
            skipped=self.skipped_count,
        )
