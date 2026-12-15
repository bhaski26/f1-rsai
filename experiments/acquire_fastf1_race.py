import json

import pandas as pd

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.ingestion.fastf1_raw import (
    FastF1RawIngestor,
    calculate_sha256,
)


def main() -> None:
    request = FastF1SessionRequest(
        season=2024,
        round=4,
    )

    ingestor = FastF1RawIngestor()

    acquisition_dir = ingestor.fetch_and_save(request)

    print("=" * 90)
    print("F1-RSAI HISTORICAL SNAPSHOT ACQUISITION")
    print("=" * 90)

    print("Acquisition directory:", acquisition_dir)

    manifest_path = acquisition_dir / "manifest.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    print("\nACQUISITION METADATA")
    print("-" * 90)

    for key in (
        "source",
        "schema_version",
        "provider_version",
        "season",
        "round",
        "event_name",
        "session_name",
        "retrieved_at",
        "created_at",
    ):
        print(f"{key:<25}: {manifest[key]}")

    print("\nPERSISTED TABLES")
    print("-" * 90)

    total_bytes = 0

    for name, metadata in manifest["tables"].items():
        path = acquisition_dir / metadata["file"]

        table = pd.read_parquet(path)

        checksum_matches = calculate_sha256(path) == metadata["sha256"]

        row_count_matches = len(table) == metadata["row_count"]

        columns_match = list(table.columns) == metadata["columns"]

        missing_values_match = {
            str(column): int(count) for column, count in table.isna().sum().items()
        } == metadata["missing_values"]

        total_bytes += path.stat().st_size

        print(f"\nTable: {name}")
        print("Rows:", len(table))
        print("Columns:", len(table.columns))
        print("Size (bytes):", path.stat().st_size)
        print("Checksum verified:", checksum_matches)
        print("Row count verified:", row_count_matches)
        print("Columns verified:", columns_match)
        print("Missing values verified:", missing_values_match)

        if not all(
            (
                checksum_matches,
                row_count_matches,
                columns_match,
                missing_values_match,
            )
        ):
            raise RuntimeError(f"Snapshot verification failed: {name}")

    print("\nSTORAGE SUMMARY")
    print("-" * 90)
    print("Total tables:", len(manifest["tables"]))
    print("Total Parquet bytes:", total_bytes)
    print("Manifest bytes:", manifest_path.stat().st_size)

    print("\nFASTF1 SNAPSHOT ACQUISITION: PASSED")


if __name__ == "__main__":
    main()
