from __future__ import annotations

import pandas as pd

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_storage import (
    FASTF1_TABLE_FILES,
)
from f1_rsai.data.ingestion.fastf1_raw import (
    FastF1RawIngestor,
)
from f1_rsai.data.ingestion.fastf1_reader import (
    FastF1SnapshotReader,
)
from f1_rsai.data.validation.fastf1_raw import (
    FastF1RawValidator,
)


def main() -> None:
    print("=" * 80)
    print("F1-RSAI REAL HISTORICAL SNAPSHOT ROUND-TRIP")
    print("=" * 80)

    request = FastF1SessionRequest(
        season=2024,
        round=4,
    )

    client = FastF1Client()

    print("\nAcquiring historical race data...")

    original = client.fetch_race(request)

    print(f"Event: {original.event_name}")
    print(f"Session: {original.session_name}")
    print(f"Provider: {original.provider_version}")
    print(f"Retrieved at: {original.retrieved_at}")

    ingestor = FastF1RawIngestor(
        client=client,
    )

    print("\nPersisting snapshot...")

    snapshot = ingestor.save(original)

    print(f"Snapshot: {snapshot}")

    print("\nValidating persisted snapshot...")

    report = FastF1RawValidator().validate(snapshot)

    if report["valid"] is not True:
        raise RuntimeError("Snapshot validation failed.")

    print("\nReconstructing offline session...")

    restored = FastF1SnapshotReader().read(snapshot)

    metadata_fields = (
        "request",
        "event_name",
        "session_name",
        "session_date",
        "retrieved_at",
        "provider_version",
    )

    print("\nSESSION METADATA VERIFICATION")

    metadata_checks = 0

    for field in metadata_fields:
        expected = getattr(
            original,
            field,
        )

        actual = getattr(
            restored,
            field,
        )

        if expected != actual:
            raise RuntimeError(f"Metadata mismatch: {field}")

        metadata_checks += 1

        print(f"{field:<25} : PASSED")

    print("\nEXACT DATAFRAME VERIFICATION")

    table_checks = 0
    total_records = 0

    for name in FASTF1_TABLE_FILES:
        expected = getattr(
            original,
            name,
        ).reset_index(drop=True)

        actual = getattr(
            restored,
            name,
        )

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_dtype=True,
            check_exact=True,
        )

        table_checks += 1
        total_records += len(actual)

        print(f"\n{name.upper()}")
        print(f"  Rows       : {len(actual)}")
        print(f"  Columns    : {len(actual.columns)}")
        print("  Values     : EXACT MATCH")
        print("  Data types : EXACT MATCH")
        print("  Index      : VERIFIED")
        print("  Null values: EXACT MATCH")

    if total_records != report["total_records"]:
        raise RuntimeError("Total record count mismatch.")

    print("\n" + "=" * 80)
    print("ROUND-TRIP SUMMARY")
    print("=" * 80)

    print(f"Metadata checks : {metadata_checks}")
    print(f"Table checks    : {table_checks}")
    print(f"Total records   : {total_records}")
    print(f"Parquet bytes   : {report['total_table_bytes']}")
    print(f"Snapshot        : {snapshot}")

    print("\nREAL SNAPSHOT ROUND-TRIP: PASSED")


if __name__ == "__main__":
    main()
