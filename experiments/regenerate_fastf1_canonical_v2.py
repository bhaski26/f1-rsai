from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    CANONICAL_SCHEMA_VERSION,
    CanonicalRaceStore,
    canonical_multi_race_fingerprint,
)
from f1_rsai.data.clients.fastf1 import (
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
)
from f1_rsai.data.fastf1_canonical_replay import (
    FastF1CanonicalReplay,
)
from f1_rsai.data.fastf1_offline import (
    FastF1OfflineClient,
)

EXPECTED_SNAPSHOT_DIGEST = "b593d2f159450f21c38324b1fca725691" "0ccdbb53fe83e12c4f35bd3626eb9de"

PREVIOUS_CANONICAL_DIGEST = "a661c64e15f0805e0322c82d23d4f336" "58a5188ed62c84bfa3315e7c58705df5"

PREVIOUS_COLLECTION_DIGEST = "bc04638d7994954c8f6555e54565322a" "1afef32c4262a2f7daa0a0123c448afe"


def main() -> None:
    started = perf_counter()

    root = Path(__file__).resolve().parents[1]

    raw_directory = root / "data" / "raw" / "fastf1"

    canonical_directory = root / "data" / "processed" / "fastf1" / "canonical"

    print("=" * 70)
    print("FASTF1 CANONICAL SCHEMA V2 REGENERATION")
    print("=" * 70)
    print("Execution mode: offline")
    print("Authentication required: no")
    print("Race: 2024 Japanese Grand Prix")
    print(f"Canonical schema version: " f"{CANONICAL_SCHEMA_VERSION}")

    if CANONICAL_SCHEMA_VERSION != 2:
        raise RuntimeError("Canonical schema version 2 is required.")

    offline = FastF1OfflineClient(raw_directory)

    request = FastF1SessionRequest(
        2024,
        4,
    )

    matching = []

    for reference in offline.discover(request):
        provenance = FastF1SnapshotProvenance.capture(reference)

        if provenance.manifest_sha256 == EXPECTED_SNAPSHOT_DIGEST:
            matching.append(provenance)

    if len(matching) != 1:
        raise RuntimeError("Expected exactly one pinned Japanese GP snapshot.")

    provenance = matching[0]

    provenance.verify()

    store = CanonicalRaceStore(canonical_directory)

    previous_path = store.path_for(PREVIOUS_CANONICAL_DIGEST)

    if not previous_path.is_file():
        raise RuntimeError("Previous canonical dataset is missing.")

    previous_bytes = previous_path.read_bytes()

    replay = FastF1CanonicalReplay(offline)

    replayed = replay.replay(provenance)

    repeated = replay.replay(provenance)

    dataset = replayed.dataset

    digest = replayed.canonical_fingerprint

    collection = CanonicalMultiRaceDataset(races=(dataset,))

    collection_digest = canonical_multi_race_fingerprint(collection)

    winners = tuple(result for result in dataset.results if result.finishing_position == 1)

    nonwinners = tuple(result for result in dataset.results if result.finishing_position != 1)

    reported_gaps = tuple(
        result for result in nonwinners if result.gap_to_winner_seconds is not None
    )

    checks = {
        "schema version 2": (CANONICAL_SCHEMA_VERSION == 2),
        "pinned snapshot preserved": (provenance.manifest_sha256 == EXPECTED_SNAPSHOT_DIGEST),
        "race identity preserved": (
            dataset.session.race.season == 2024 and dataset.session.race.round_number == 4
        ),
        "lap inventory preserved": (dataset.lap_count == 907),
        "driver inventory preserved": (dataset.driver_count == 20),
        "result inventory preserved": (len(dataset.results) == 20),
        "deterministic replay": (digest == repeated.canonical_fingerprint),
        "canonical fingerprint changed": (digest != PREVIOUS_CANONICAL_DIGEST),
        "collection fingerprint changed": (collection_digest != PREVIOUS_COLLECTION_DIGEST),
        "record provenance preserved": all(
            record.provenance.snapshot_manifest_sha256 == EXPECTED_SNAPSHOT_DIGEST
            for record in dataset.records
        ),
        "exactly one winner": (len(winners) == 1),
        "winner elapsed time preserved": (
            len(winners) == 1
            and winners[0].race_time_seconds is not None
            and winners[0].race_time_seconds > 0
        ),
        "winner has no time gap": (len(winners) == 1 and winners[0].gap_to_winner_seconds is None),
        "nonwinner elapsed times absent": all(
            result.race_time_seconds is None for result in nonwinners
        ),
        "reported time gaps available": (len(reported_gaps) > 0),
        "reported time gaps nonnegative": all(
            result.gap_to_winner_seconds is not None and result.gap_to_winner_seconds >= 0
            for result in reported_gaps
        ),
    }

    if all(checks.values()):
        store.save(
            dataset,
            require_valid=True,
        )

        path = store.path_for(digest)

        restored = store.load(digest)

        checks.update(
            {
                "version 2 dataset published": (path.is_file()),
                "canonical round trip": (restored == dataset),
                "previous canonical file preserved": (previous_path.read_bytes() == previous_bytes),
            }
        )

        published_bytes = path.read_bytes()

        store.save(
            dataset,
            require_valid=True,
        )

        checks["idempotent publication"] = path.read_bytes() == published_bytes

    provenance.verify()

    checks["raw snapshot verified after regeneration"] = True

    print()
    print("VERIFICATION")
    print("-" * 70)

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"

        print(f"{status} | {name}")

    print("-" * 70)

    print(f"Passed: {sum(checks.values())}/{len(checks)}")

    print()
    print("RACE RESULT TIME SUMMARY")
    print("-" * 70)

    ordered_results = sorted(
        dataset.results,
        key=lambda result: (
            result.finishing_position if result.finishing_position is not None else 999
        ),
    )

    for result in ordered_results:
        print(
            f"Position={result.finishing_position} | "
            f"Driver={result.driver_id} | "
            f"Elapsed={result.race_time_seconds} | "
            f"Gap={result.gap_to_winner_seconds} | "
            f"Status={result.status}"
        )

    print()
    print("REGENERATION SUMMARY")
    print("-" * 70)

    print(
        json.dumps(
            {
                "schema_version": (CANONICAL_SCHEMA_VERSION),
                "season": 2024,
                "round_number": 4,
                "lap_count": dataset.lap_count,
                "driver_count": dataset.driver_count,
                "result_count": len(dataset.results),
                "reported_time_gaps": len(reported_gaps),
                "snapshot_manifest_sha256": (provenance.manifest_sha256),
                "previous_canonical_fingerprint": (PREVIOUS_CANONICAL_DIGEST),
                "canonical_fingerprint": digest,
                "canonical_collection_fingerprint": (collection_digest),
                "canonical_path": str(store.path_for(digest)),
                "historical_acquisition_complete": False,
                "real_model_performance_verified": False,
                "deployment_authorized": False,
                "elapsed_seconds": round(
                    perf_counter() - started,
                    3,
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )

    if not all(checks.values()):
        raise SystemExit(1)

    print()
    print("CANONICAL SCHEMA V2 REGENERATION: PASS")


if __name__ == "__main__":
    main()
