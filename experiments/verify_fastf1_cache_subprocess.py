from pathlib import Path
from unittest.mock import patch

import pandas as pd

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_cache_subprocess import (
    FastF1CacheSubprocess,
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

    manager = FastF1CacheSubprocess(
        config,
        timeout_seconds=300.0,
    )

    request = FastF1SessionRequest(
        2024,
        4,
    )

    print("=" * 65)
    print("FASTF1 ISOLATED CACHE-ONLY ACQUISITION")
    print("=" * 65)

    with patch(
        "fastf1.get_session",
        side_effect=AssertionError("Parent provider access prohibited."),
    ) as provider_guard:
        first = manager.fetch_race(request)

        second = manager.fetch_race(request)

        provider_guard.assert_not_called()

    assert first.request == request
    assert second.request == request

    assert first.event_name == second.event_name
    assert first.session_name == "Race"
    assert first.provider_version == second.provider_version

    print(f"Event: {first.event_name}")
    print(f"Provider: {first.provider_version}")
    print(f"First retrieval: {first.retrieved_at}")
    print(f"Second retrieval: {second.retrieved_at}")

    for name in (
        "laps",
        "weather",
        "race_control_messages",
        "results",
    ):
        first_table = getattr(
            first,
            name,
        )

        second_table = getattr(
            second,
            name,
        )

        assert not first_table.empty

        pd.testing.assert_frame_equal(
            first_table,
            second_table,
            check_exact=True,
            check_dtype=True,
        )

        print(f"{name}: " f"{len(first_table)} rows, " f"{len(first_table.columns)} columns")

    print()
    print("Subprocess execution: PASS")
    print("Validated data transfer: PASS")
    print("Race identity validation: PASS")
    print("Repeated acquisition consistency: PASS")
    print("Parent provider prohibition: PASS")
    print()
    print("Cache subprocess verification completed.")


if __name__ == "__main__":
    main()
