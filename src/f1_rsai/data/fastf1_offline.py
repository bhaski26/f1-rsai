from __future__ import annotations

from pathlib import Path

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_snapshot_acquisition import (
    FastF1SnapshotAcquisition,
    FastF1SnapshotAcquisitionResult,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
    SnapshotSelection,
)
from f1_rsai.data.ingestion.fastf1_reader import (
    FastF1SnapshotReader,
)


class FastF1OfflineClient:
    """Production client for validated historical snapshot acquisition.

    This client does not configure the FastF1 provider, acquire
    provider locks, authenticate, or request remote data.
    """

    def __init__(
        self,
        raw_dir: str | Path = Path("data/raw/fastf1"),
    ) -> None:
        self.reader = FastF1SnapshotReader()

        self.acquisition = FastF1SnapshotAcquisition(
            raw_dir,
            loader=self.reader.read,
        )

    def discover(
        self,
        request: FastF1SessionRequest,
    ) -> tuple[FastF1SnapshotReference, ...]:
        """Discover available snapshots for a historical race."""

        return self.acquisition.catalog.discover(
            request.season,
            request.round,
        )

    def fetch_race(
        self,
        request: FastF1SessionRequest,
        selection: SnapshotSelection | None = None,
    ) -> FastF1SnapshotAcquisitionResult:
        """Select and load a fully validated historical snapshot."""

        return self.acquisition.acquire(
            request,
            selection,
        )

    def replay(
        self,
        reference: FastF1SnapshotReference,
    ) -> FastF1SnapshotAcquisitionResult:
        """Replay an explicitly identified historical snapshot."""

        return self.acquisition.acquire_exact(reference)
