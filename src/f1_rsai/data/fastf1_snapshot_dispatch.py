from __future__ import annotations

from pathlib import Path

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_snapshot_catalog import (
    SnapshotSelection,
)


def acquire_snapshot(
    request: FastF1SessionRequest,
    raw_dir: str | Path,
    selection: SnapshotSelection | None = None,
) -> FastF1SessionData:
    """Acquire validated session data from local snapshot storage.

    This function does not initialize the online provider,
    configure its cache, authenticate, or retry failed requests.
    """

    client = FastF1OfflineClient(raw_dir)

    result = client.fetch_race(
        request,
        selection,
    )

    return result.data
