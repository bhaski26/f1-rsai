from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_snapshot_catalog import (
    SnapshotSelection,
    SnapshotSelectionMode,
)

TABLE_NAMES = (
    "laps",
    "weather",
    "race_control_messages",
    "results",
)


def main() -> None:
    request = FastF1SessionRequest(2024, 4)

    forbidden_operations = (
        "fastf1.get_session",
        "fastf1.set_auth_method",
        "fastf1.Cache.configure",
        "requests.sessions.Session.request",
        "socket.socket.connect",
        "socket.socket.connect_ex",
        "socket.getaddrinfo",
    )

    from contextlib import ExitStack

    with ExitStack() as stack:
        guards = []

        for operation in forbidden_operations:
            guard = stack.enter_context(
                patch(
                    operation,
                    side_effect=AssertionError(f"Forbidden offline operation: {operation}"),
                )
            )

            guards.append(guard)

        client = FastF1OfflineClient(Path("data/raw/fastf1"))

        references = client.discover(request)

        if len(references) < 2:
            raise RuntimeError("At least two historical snapshots are required.")

        print("=" * 70)
        print("FASTF1 PRODUCTION OFFLINE ACQUISITION")
        print("=" * 70)

        print(f"Snapshots discovered: {len(references)}")

        for reference in references:
            result = client.replay(reference)

            assert result.reference == reference
            assert result.data.request == request

            assert result.data.retrieved_at == reference.retrieved_at

            print()
            print(f"Snapshot: {reference.snapshot_name}")
            print(f"Event: {result.data.event_name}")
            print(f"Provider: {result.data.provider_version}")
            print("Integrity validation: PASS")

            for table_name in TABLE_NAMES:
                table = getattr(result.data, table_name)

                assert isinstance(table, pd.DataFrame)
                assert not table.empty

                print(f"  {table_name}: " f"{len(table)} rows, " f"{len(table.columns)} columns")

            repeated = client.replay(reference)

            for table_name in TABLE_NAMES:
                pd.testing.assert_frame_equal(
                    getattr(result.data, table_name),
                    getattr(repeated.data, table_name),
                    check_exact=True,
                    check_dtype=True,
                )

            print("Exact deterministic replay: PASS")

        latest = client.fetch_race(request)

        assert latest.reference == references[-1]

        earliest = client.fetch_race(
            request,
            SnapshotSelection(
                mode=SnapshotSelectionMode.EXACT,
                timestamp=references[0].retrieved_at,
            ),
        )

        assert earliest.reference == references[0]

        historical = client.fetch_race(
            request,
            SnapshotSelection(
                mode=SnapshotSelectionMode.AS_OF,
                timestamp=(references[1].retrieved_at - timedelta(microseconds=1)),
            ),
        )

        assert historical.reference == references[0]

        for guard in guards:
            guard.assert_not_called()

        print()
        print("=" * 70)
        print("VERIFICATION RESULTS")
        print("=" * 70)

        print("Production reader integration: PASS")
        print("Snapshot integrity validation: PASS")
        print("Race identity validation: PASS")
        print("Latest selection: PASS")
        print("Exact selection: PASS")
        print("Historical cutoff selection: PASS")
        print("Deterministic dataframe replay: PASS")
        print("Provider access prohibition: PASS")
        print("Authentication prohibition: PASS")
        print("HTTP request prohibition: PASS")
        print("Socket connection prohibition: PASS")
        print("DNS resolution prohibition: PASS")

        print()
        print("Production offline verification completed.")


if __name__ == "__main__":
    main()
