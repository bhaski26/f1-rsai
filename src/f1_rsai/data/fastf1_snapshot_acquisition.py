from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
    FastF1SnapshotReference,
    SnapshotSelection,
    SnapshotSelectionMode,
)
from f1_rsai.data.fastf1_snapshot_errors import (
    FastF1SnapshotAcquisitionError,
    FastF1SnapshotIdentityError,
    FastF1SnapshotRequestError,
)


@dataclass(frozen=True, slots=True)
class FastF1SnapshotAcquisitionResult:
    """Validated historical data and its source reference."""

    reference: FastF1SnapshotReference
    data: FastF1SessionData


class FastF1SnapshotAcquisition:
    """Acquire historical race data without provider operations."""

    def __init__(
        self,
        raw_dir: str | Path,
        *,
        loader: Callable[[Path], FastF1SessionData],
    ) -> None:
        if not callable(loader):
            raise FastF1SnapshotAcquisitionError("Snapshot loader must be callable.")

        self.catalog = FastF1SnapshotCatalog(raw_dir)
        self._loader = loader

    @staticmethod
    def _validate_identity(
        request: FastF1SessionRequest,
        reference: FastF1SnapshotReference,
        data: FastF1SessionData,
    ) -> None:
        if not isinstance(data, FastF1SessionData):
            raise FastF1SnapshotIdentityError("Snapshot loader returned invalid session data.")

        if data.request != request:
            raise FastF1SnapshotIdentityError("Snapshot race identity does not match the request.")

        if data.retrieved_at != reference.retrieved_at:
            raise FastF1SnapshotIdentityError(
                "Snapshot retrieval timestamp does not match " "the selected reference."
            )

        if data.session_name != "Race":
            raise FastF1SnapshotIdentityError("Selected snapshot is not a race session.")

    def _load_reference(
        self,
        request: FastF1SessionRequest,
        reference: FastF1SnapshotReference,
    ) -> FastF1SnapshotAcquisitionResult:
        """Load and validate an already selected reference."""

        try:
            data = self._loader(reference.directory)

            self._validate_identity(
                request,
                reference,
                data,
            )

        except FastF1SnapshotAcquisitionError:
            raise

        except Exception as exc:
            raise FastF1SnapshotAcquisitionError(
                "Unable to acquire the selected historical snapshot."
            ) from exc

        return FastF1SnapshotAcquisitionResult(
            reference=reference,
            data=data,
        )

    def acquire(
        self,
        request: FastF1SessionRequest,
        selection: SnapshotSelection | None = None,
    ) -> FastF1SnapshotAcquisitionResult:
        """Select, validate and load a historical race snapshot."""

        if not isinstance(request, FastF1SessionRequest):
            raise FastF1SnapshotRequestError("Invalid historical race request.")

        try:
            reference = self.catalog.select(
                request.season,
                request.round,
                selection,
            )

        except Exception as exc:
            raise FastF1SnapshotAcquisitionError(
                "Unable to acquire the selected historical snapshot."
            ) from exc

        return self._load_reference(
            request,
            reference,
        )

    def acquire_exact(
        self,
        reference: FastF1SnapshotReference,
    ) -> FastF1SnapshotAcquisitionResult:
        """Replay an explicitly identified historical snapshot."""

        if not isinstance(reference, FastF1SnapshotReference):
            raise FastF1SnapshotRequestError("Invalid snapshot reference.")

        try:
            request = FastF1SessionRequest(
                reference.season,
                reference.round_number,
            )

        except (TypeError, ValueError) as exc:
            raise FastF1SnapshotRequestError("Invalid snapshot reference.") from exc

        selected = self.catalog.select(
            request.season,
            request.round,
            SnapshotSelection(
                mode=SnapshotSelectionMode.EXACT,
                timestamp=reference.retrieved_at,
            ),
        )

        if selected != reference:
            raise FastF1SnapshotIdentityError("Snapshot reference does not belong to this catalog.")

        return self._load_reference(
            request,
            selected,
        )
