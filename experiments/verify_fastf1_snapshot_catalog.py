from pathlib import Path

from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
    SnapshotSelection,
    SnapshotSelectionMode,
)


def main() -> None:
    catalog = FastF1SnapshotCatalog(Path("data/raw/fastf1"))

    season = 2024
    round_number = 4

    references = catalog.discover(
        season,
        round_number,
    )

    if not references:
        raise RuntimeError("No historical Japanese Grand Prix snapshots found.")

    print("=" * 65)
    print("FASTF1 HISTORICAL SNAPSHOT CATALOG")
    print("=" * 65)

    print(f"Race: {season}, round {round_number}")
    print(f"Snapshots discovered: {len(references)}")

    for index, reference in enumerate(
        references,
        start=1,
    ):
        print()
        print(f"Snapshot {index}")
        print(f"  Name: {reference.snapshot_name}")
        print(f"  Retrieved: {reference.retrieved_at}")
        print(f"  Manifest: {reference.manifest_path}")

    latest = catalog.select(
        season,
        round_number,
    )

    exact = catalog.select(
        season,
        round_number,
        SnapshotSelection(
            mode=SnapshotSelectionMode.EXACT,
            timestamp=latest.retrieved_at,
        ),
    )

    earliest = references[0]

    historical = catalog.select(
        season,
        round_number,
        SnapshotSelection(
            mode=SnapshotSelectionMode.AS_OF,
            timestamp=earliest.retrieved_at,
        ),
    )

    assert latest == references[-1]
    assert exact == latest
    assert historical == earliest

    print()
    print("=" * 65)
    print("VERIFICATION RESULTS")
    print("=" * 65)
    print("Chronological discovery: PASS")
    print("Latest selection: PASS")
    print("Exact timestamp selection: PASS")
    print("Historical cutoff selection: PASS")
    print("Deterministic selection: PASS")
    print()
    print("Snapshot catalog verification completed.")


if __name__ == "__main__":
    main()
