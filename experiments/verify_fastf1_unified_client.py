from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
    SnapshotSelection,
    SnapshotSelectionMode,
)


def main() -> None:
    config = FastF1AcquisitionConfig(
        mode=AcquisitionMode.SNAPSHOT_ONLY,
        raw_dir=Path("data/raw/fastf1"),
        cache_dir=Path("data/cache/fastf1"),
    )

    request = FastF1SessionRequest(2024, 4)

    operations = (
        "fastf1.get_session",
        "fastf1.set_auth_method",
        "fastf1.Cache.configure",
        "requests.sessions.Session.request",
        "socket.socket.connect",
        "socket.socket.connect_ex",
        "socket.getaddrinfo",
    )

    with ExitStack() as stack:
        guards = [
            stack.enter_context(
                patch(
                    operation,
                    side_effect=AssertionError(f"Forbidden operation: {operation}"),
                )
            )
            for operation in operations
        ]

        client = FastF1Client(config=config)

        catalog = FastF1SnapshotCatalog(config.raw_dir)

        references = catalog.discover(
            request.season,
            request.round,
        )

        if not references:
            raise RuntimeError("No historical snapshots available.")

        print("=" * 65)
        print("FASTF1 UNIFIED ACQUISITION CLIENT")
        print("=" * 65)
        print(f"Mode: {config.mode.value}")

        latest = client.fetch_race(request)

        assert latest.retrieved_at == references[-1].retrieved_at

        for reference in references:
            selection = SnapshotSelection(
                mode=SnapshotSelectionMode.EXACT,
                timestamp=reference.retrieved_at,
            )

            first = client.fetch_race(
                request,
                selection=selection,
            )

            second = client.fetch_race(
                request,
                selection=selection,
            )

            assert first.request == request

            assert first.retrieved_at == reference.retrieved_at

            for name in (
                "laps",
                "weather",
                "race_control_messages",
                "results",
            ):
                pd.testing.assert_frame_equal(
                    getattr(first, name),
                    getattr(second, name),
                    check_exact=True,
                    check_dtype=True,
                )

            print()
            print(f"Snapshot: {reference.snapshot_name}")
            print(f"Event: {first.event_name}")
            print(f"Laps: {len(first.laps)}")
            print("Exact replay: PASS")

        historical = client.fetch_race(
            request,
            selection=SnapshotSelection(
                mode=SnapshotSelectionMode.AS_OF,
                timestamp=references[0].retrieved_at,
            ),
        )

        assert historical.retrieved_at == references[0].retrieved_at

        for guard in guards:
            guard.assert_not_called()

        print()
        print("Unified client dispatch: PASS")
        print("Latest snapshot acquisition: PASS")
        print("Exact snapshot acquisition: PASS")
        print("Historical cutoff acquisition: PASS")
        print("Deterministic replay: PASS")
        print("Provider prohibition: PASS")
        print("Network prohibition: PASS")
        print()
        print("Unified client verification completed.")


if __name__ == "__main__":
    main()
