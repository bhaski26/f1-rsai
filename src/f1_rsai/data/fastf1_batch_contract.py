from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_snapshot_catalog import SnapshotSelection

MAX_BATCH_RACES = 1000
MAX_BATCH_DELAY_SECONDS = 3600.0


class FastF1BatchConfigurationError(ValueError):
    """Raised when batch acquisition configuration is invalid."""


class ExistingSnapshotPolicy(StrEnum):
    """Policy for previously published race snapshots."""

    REUSE = "reuse"
    REFRESH = "refresh"


class BatchFailurePolicy(StrEnum):
    """Policy controlling execution after an acquisition failure."""

    CONTINUE = "continue"
    STOP = "stop"


@dataclass(frozen=True, slots=True)
class FastF1BatchRequest:
    """Immutable collection of unique race requests."""

    races: tuple[FastF1SessionRequest, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.races, tuple):
            raise FastF1BatchConfigurationError("Batch races must be a tuple.")

        if not self.races:
            raise FastF1BatchConfigurationError("Batch must contain at least one race.")

        if len(self.races) > MAX_BATCH_RACES:
            raise FastF1BatchConfigurationError("Batch exceeds the supported race limit.")

        identities: set[tuple[int, int]] = set()

        for request in self.races:
            if not isinstance(
                request,
                FastF1SessionRequest,
            ):
                raise FastF1BatchConfigurationError("Invalid batch race request.")

            identity = (
                request.season,
                request.round,
            )

            if identity in identities:
                raise FastF1BatchConfigurationError(f"Duplicate batch race: {identity}.")

            identities.add(identity)

        object.__setattr__(
            self,
            "races",
            tuple(
                sorted(
                    self.races,
                    key=lambda request: (
                        request.season,
                        request.round,
                    ),
                )
            ),
        )

    @property
    def race_count(self) -> int:
        return len(self.races)

    @property
    def seasons(self) -> tuple[int, ...]:
        return tuple(sorted({request.season for request in self.races}))


@dataclass(frozen=True, slots=True)
class FastF1BatchConfig:
    """Execution policies for historical batch acquisition."""

    acquisition: FastF1AcquisitionConfig

    existing_snapshot_policy: ExistingSnapshotPolicy = ExistingSnapshotPolicy.REUSE

    failure_policy: BatchFailurePolicy = BatchFailurePolicy.CONTINUE

    minimum_interval_seconds: float = 2.0

    rate_limit_cooldown_seconds: float = 60.0

    snapshot_selection: SnapshotSelection | None = None

    def __post_init__(self) -> None:
        if not isinstance(
            self.acquisition,
            FastF1AcquisitionConfig,
        ):
            raise FastF1BatchConfigurationError("Invalid acquisition configuration.")

        if not isinstance(
            self.existing_snapshot_policy,
            ExistingSnapshotPolicy,
        ):
            raise FastF1BatchConfigurationError("Invalid existing snapshot policy.")

        if not isinstance(
            self.failure_policy,
            BatchFailurePolicy,
        ):
            raise FastF1BatchConfigurationError("Invalid batch failure policy.")

        for name in (
            "minimum_interval_seconds",
            "rate_limit_cooldown_seconds",
        ):
            value = getattr(self, name)

            if type(value) not in (int, float):
                raise FastF1BatchConfigurationError(f"{name} must be numeric.")

            if not 0 <= value <= MAX_BATCH_DELAY_SECONDS:
                raise FastF1BatchConfigurationError(f"{name} is outside the supported range.")

            if not math.isfinite(value):
                raise FastF1BatchConfigurationError(f"{name} must be finite.")

        if self.rate_limit_cooldown_seconds <= 0:
            raise FastF1BatchConfigurationError("Rate-limit cooldown must be positive.")

        if self.acquisition.force_renew:
            raise FastF1BatchConfigurationError(
                "Destructive cache renewal is not permitted " "during batch acquisition."
            )

        if self.snapshot_selection is not None:
            if not isinstance(
                self.snapshot_selection,
                SnapshotSelection,
            ):
                raise FastF1BatchConfigurationError("Invalid snapshot selection.")

            if self.acquisition.mode is not AcquisitionMode.SNAPSHOT_ONLY:
                raise FastF1BatchConfigurationError(
                    "Snapshot selection requires snapshot-only mode."
                )

        if (
            self.acquisition.mode is AcquisitionMode.SNAPSHOT_ONLY
            and self.existing_snapshot_policy is ExistingSnapshotPolicy.REFRESH
        ):
            raise FastF1BatchConfigurationError(
                "Snapshot-only acquisition cannot refresh snapshots."
            )
