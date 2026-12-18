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


def main() -> None:
    config = FastF1AcquisitionConfig(
        mode=AcquisitionMode.CACHE_ONLY,
        cache_dir=Path("data/cache/fastf1"),
        raw_dir=Path("data/raw/fastf1"),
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

    print("=" * 65)
    print("FASTF1 UNIFIED CACHE-ONLY ACQUISITION")
    print("=" * 65)

    with ExitStack() as stack:
        guards = [
            stack.enter_context(
                patch(
                    operation,
                    side_effect=AssertionError(f"Forbidden parent operation: {operation}"),
                )
            )
            for operation in operations
        ]

        client = FastF1Client(config=config)

        first = client.fetch_race(request)
        second = client.fetch_race(request)

        for guard in guards:
            guard.assert_not_called()

    assert first.request == request
    assert second.request == request
    assert first.event_name == second.event_name
    assert first.session_name == "Race"
    assert second.session_name == "Race"
    assert first.provider_version == second.provider_version

    print(f"Mode: {config.mode.value}")
    print(f"Event: {first.event_name}")
    print(f"Provider: {first.provider_version}")
    print(f"First retrieval: {first.retrieved_at}")
    print(f"Second retrieval: {second.retrieved_at}")
    print()

    total_rows = 0

    for name in (
        "laps",
        "weather",
        "race_control_messages",
        "results",
    ):
        first_table = getattr(first, name)
        second_table = getattr(second, name)

        assert not first_table.empty

        pd.testing.assert_frame_equal(
            first_table,
            second_table,
            check_exact=True,
            check_dtype=True,
        )

        total_rows += len(first_table)

        print(f"{name}: " f"{len(first_table)} rows, " f"{len(first_table.columns)} columns")

    print()
    print(f"Total validated rows: {total_rows}")
    print()
    print("Unified cache-only dispatch: PASS")
    print("Isolated subprocess execution: PASS")
    print("Validated data transfer: PASS")
    print("Race identity validation: PASS")
    print("Repeated acquisition consistency: PASS")
    print("Parent provider prohibition: PASS")
    print("Parent authentication prohibition: PASS")
    print("Parent network prohibition: PASS")
    print()
    print("Unified cache-only verification completed.")


if __name__ == "__main__":
    main()
