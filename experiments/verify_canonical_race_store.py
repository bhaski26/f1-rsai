from __future__ import annotations

import json
from pathlib import Path

from f1_rsai.data.canonical_race_quality import (
    CanonicalRaceQualityValidator,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
    canonical_multi_race_fingerprint,
    canonical_race_fingerprint,
)
from f1_rsai.data.fastf1_canonical import (
    FastF1CanonicalTransformer,
)
from f1_rsai.data.fastf1_offline import (
    FastF1OfflineClient,
)
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fastf1"

CANONICAL_DIR = PROJECT_ROOT / "data" / "processed" / "fastf1" / "canonical"


def main() -> None:
    print("=" * 70)
    print("CANONICAL RACE QUALITY AND PERSISTENCE")
    print("=" * 70)
    print("Execution mode: offline")
    print("Authentication required: no")

    catalog = FastF1SnapshotCatalog(RAW_DIR)

    reference = catalog.select(2024, 4)

    identity = FastF1PublicationIdentity.from_directory(reference.directory)

    offline = FastF1OfflineClient(RAW_DIR)

    data = offline.replay(reference).data

    identity.verify(reference.directory)

    transformer = FastF1CanonicalTransformer(
        season=data.request.season,
        round_number=data.request.round,
        retrieved_at=data.retrieved_at,
        provider_version=data.provider_version,
        manifest_sha256=identity.manifest_sha256,
    )

    dataset = transformer.transform(
        event_name=data.event_name,
        session_name=data.session_name,
        session_date=data.session_date,
        laps=data.laps,
        weather=data.weather,
        race_control_messages=data.race_control_messages,
        results=data.results,
    )

    identity.verify(reference.directory)

    validator = CanonicalRaceQualityValidator()

    report = validator.validate(dataset)

    print()
    print("QUALITY REPORT")
    print("-" * 70)

    print(
        json.dumps(
            report.summary(),
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print(f"Lap timing coverage: " f"{report.lap_time_coverage:.2%}")

    print(f"Consecutive timed pairs: " f"{report.consecutive_timed_pairs}")

    print(f"Clean timed pairs: " f"{report.clean_timed_pairs}")

    print(f"Quality errors: {report.error_count}")
    print(f"Quality warnings: {report.warning_count}")

    if not report.structurally_valid:
        print()
        print("PERSISTENCE BLOCKED: " "dataset contains structural quality errors.")

        raise SystemExit(1)

    store = CanonicalRaceStore(CANONICAL_DIR)

    fingerprint = canonical_race_fingerprint(dataset)

    destination = store.save(dataset)

    restored = store.load(fingerprint)

    original_mtime = destination.stat().st_mtime_ns

    repeated = store.save(dataset)

    collection = store.load_many((fingerprint,))

    collection_fingerprint = canonical_multi_race_fingerprint(collection)

    checks = {
        "structural quality validation": (report.structurally_valid),
        "pace candidates available": (report.has_pace_candidates),
        "canonical file published": (destination.is_file()),
        "fingerprint filename": (destination.stem == fingerprint),
        "dataset round trip": (restored == dataset),
        "restored fingerprint": (canonical_race_fingerprint(restored) == fingerprint),
        "idempotent destination": (repeated == destination),
        "idempotent modification time": (repeated.stat().st_mtime_ns == original_mtime),
        "multi-race collection": (collection.race_count == 1),
        "collection lap preservation": (collection.total_laps == dataset.lap_count),
        "quality report reproducibility": (validator.validate(restored) == report),
        "staging cleanup": (not list(CANONICAL_DIR.glob(".canonical-*.tmp"))),
    }

    print()
    print("PERSISTENCE")
    print("-" * 70)

    print(f"Dataset: {destination}")
    print(f"Fingerprint: {fingerprint}")

    print(f"Collection fingerprint: " f"{collection_fingerprint}")

    print(f"Storage size: " f"{destination.stat().st_size:,} bytes")

    print()
    print("VERIFICATION")
    print("-" * 70)

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"

        print(f"{status} | {name}")

    print("-" * 70)

    print(f"Passed: " f"{sum(checks.values())}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)

    print("CANONICAL QUALITY AND PERSISTENCE: PASS")


if __name__ == "__main__":
    main()
