from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    ExistingSnapshotPolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_config import AcquisitionMode
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
    FastF1SnapshotReference,
)
from f1_rsai.data.fastf1_snapshot_errors import (
    FastF1SnapshotMissingError,
)


class FastF1BatchPlanningError(RuntimeError):
    """Raised when a batch acquisition plan cannot be constructed."""


class BatchAction(StrEnum):
    ACQUIRE = "acquire"
    REUSE = "reuse"
    MISSING = "missing"


@dataclass(frozen=True, slots=True)
class FastF1BatchPlanItem:
    """Planned action for one race."""

    request: FastF1SessionRequest
    action: BatchAction
    reference: FastF1SnapshotReference | None = None

    def __post_init__(self) -> None:
        if not isinstance(
            self.request,
            FastF1SessionRequest,
        ):
            raise FastF1BatchPlanningError("Invalid plan request.")

        if not isinstance(self.action, BatchAction):
            raise FastF1BatchPlanningError("Invalid plan action.")

        if self.action is BatchAction.REUSE:
            if not isinstance(
                self.reference,
                FastF1SnapshotReference,
            ):
                raise FastF1BatchPlanningError("Reuse requires a snapshot reference.")

            if (
                self.reference.season != self.request.season
                or self.reference.round_number != self.request.round
            ):
                raise FastF1BatchPlanningError("Snapshot reference does not match the race.")

        elif self.reference is not None:
            raise FastF1BatchPlanningError("Only reuse actions may contain references.")


@dataclass(frozen=True, slots=True)
class FastF1BatchPlan:
    """Deterministic acquisition plan."""

    request: FastF1BatchRequest
    items: tuple[FastF1BatchPlanItem, ...]

    def __post_init__(self) -> None:
        if not isinstance(
            self.request,
            FastF1BatchRequest,
        ):
            raise FastF1BatchPlanningError("Invalid batch plan request.")

        if not isinstance(self.items, tuple):
            raise FastF1BatchPlanningError("Plan items must be a tuple.")

        if not all(isinstance(item, FastF1BatchPlanItem) for item in self.items):
            raise FastF1BatchPlanningError("Invalid batch plan item.")

        planned = tuple(item.request for item in self.items)

        if planned != self.request.races:
            raise FastF1BatchPlanningError("Plan items do not match the batch request.")

    @property
    def acquisition_count(self) -> int:
        return sum(item.action is BatchAction.ACQUIRE for item in self.items)

    @property
    def reuse_count(self) -> int:
        return sum(item.action is BatchAction.REUSE for item in self.items)

    @property
    def missing_count(self) -> int:
        return sum(item.action is BatchAction.MISSING for item in self.items)


class FastF1BatchPlanner:
    """Construct acquisition plans without contacting the provider."""

    def __init__(
        self,
        config: FastF1BatchConfig,
    ) -> None:
        if not isinstance(
            config,
            FastF1BatchConfig,
        ):
            raise FastF1BatchPlanningError("Invalid batch configuration.")

        self.config = config

        self.catalog = FastF1SnapshotCatalog(config.acquisition.raw_dir)

    def _plan_race(
        self,
        request: FastF1SessionRequest,
    ) -> FastF1BatchPlanItem:
        mode = self.config.acquisition.mode

        if (
            mode is not AcquisitionMode.SNAPSHOT_ONLY
            and self.config.existing_snapshot_policy is ExistingSnapshotPolicy.REFRESH
        ):
            return FastF1BatchPlanItem(
                request=request,
                action=BatchAction.ACQUIRE,
            )

        try:
            reference = self.catalog.select(
                request.season,
                request.round,
                self.config.snapshot_selection,
            )

        except FastF1SnapshotMissingError:
            action = (
                BatchAction.MISSING
                if mode is AcquisitionMode.SNAPSHOT_ONLY
                else BatchAction.ACQUIRE
            )

            return FastF1BatchPlanItem(
                request=request,
                action=action,
            )

        return FastF1BatchPlanItem(
            request=request,
            action=BatchAction.REUSE,
            reference=reference,
        )

    def build(
        self,
        request: FastF1BatchRequest,
    ) -> FastF1BatchPlan:
        if not isinstance(
            request,
            FastF1BatchRequest,
        ):
            raise FastF1BatchPlanningError("Invalid batch request.")

        return FastF1BatchPlan(
            request=request,
            items=tuple(self._plan_race(race) for race in request.races),
        )
