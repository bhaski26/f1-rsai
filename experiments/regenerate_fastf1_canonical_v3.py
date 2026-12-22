from __future__ import annotations

import json
from pathlib import Path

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

SNAPSHOT_DIGEST = "b593d2f159450f21c38324b1fca725691" "0ccdbb53fe83e12c4f35bd3626eb9de"

V1_DIGEST = "a661c64e15f0805e0322c82d23d4f336" "58a5188ed62c84bfa3315e7c58705df5"

V2_DIGEST = "c2ff9b4a0d0f85c842cdd8cc1e821f730" "3a8f27cc08f40b36b045410a12621d1"


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    if CANONICAL_SCHEMA_VERSION != 3:
        raise RuntimeError("Canonical schema version 3 required.")

    offline = FastF1OfflineClient(root / "data/raw/fastf1")

    request = FastF1SessionRequest(
        2024,
        4,
    )

    provenances = [
        FastF1SnapshotProvenance.capture(reference) for reference in offline.discover(request)
    ]

    matching = [
        provenance for provenance in provenances if provenance.manifest_sha256 == SNAPSHOT_DIGEST
    ]

    if len(matching) != 1:
        raise RuntimeError("Pinned Japanese GP snapshot not uniquely identified.")

    provenance = matching[0]

    replay = FastF1CanonicalReplay(offline)

    result = replay.replay(provenance)

    repeated = replay.replay(provenance)

    dataset = result.dataset

    digest = result.canonical_fingerprint

    store = CanonicalRaceStore(root / "data/processed/fastf1/canonical")

    previous = {
        old_digest: store.path_for(old_digest).read_bytes() for old_digest in (V1_DIGEST, V2_DIGEST)
    }

    winners = [item for item in dataset.results if item.finishing_position == 1]

    gaps = [item for item in dataset.results if item.gap_to_winner_seconds is not None]

    lapped = [item for item in dataset.results if (item.status or "").casefold() == "lapped"]

    raw_times = [item for item in dataset.results if item.provider_result_time_seconds is not None]

    checks = {
        "schema version 3": (CANONICAL_SCHEMA_VERSION == 3),
        "snapshot identity": (provenance.manifest_sha256 == SNAPSHOT_DIGEST),
        "deterministic replay": (digest == repeated.canonical_fingerprint),
        "new canonical identity": (digest not in previous),
        "lap inventory": (dataset.lap_count == 907),
        "driver inventory": (dataset.driver_count == 20),
        "result inventory": (len(dataset.results) == 20),
        "winner elapsed time": (len(winners) == 1 and winners[0].race_time_seconds == 6863.566),
        "winner raw time": (
            len(winners) == 1
            and winners[0].provider_result_time_seconds == winners[0].race_time_seconds
        ),
        "same-lap gaps": (len(gaps) == 8),
        "lapped-driver inventory": (len(lapped) == 8),
        "lapped gaps absent": all(item.gap_to_winner_seconds is None for item in lapped),
        "lapped raw times preserved": all(
            item.provider_result_time_seconds is not None for item in lapped
        ),
        "provider time inventory": (len(raw_times) == 17),
        "snapshot provenance": all(
            item.provenance.snapshot_manifest_sha256 == SNAPSHOT_DIGEST for item in dataset.records
        ),
    }

    if all(checks.values()):
        store.save(
            dataset,
            require_valid=True,
        )

        checks["canonical round trip"] = store.load(digest) == dataset

        checks["previous versions preserved"] = all(
            store.path_for(old_digest).read_bytes() == content
            for old_digest, content in previous.items()
        )

    provenance.verify()

    checks["raw snapshot verified"] = True

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print(f"Passed: {sum(checks.values())}/{len(checks)}")

    collection = CanonicalMultiRaceDataset(races=(dataset,))

    print(
        json.dumps(
            {
                "schema_version": CANONICAL_SCHEMA_VERSION,
                "canonical_fingerprint": digest,
                "canonical_collection_fingerprint": (canonical_multi_race_fingerprint(collection)),
                "canonical_path": str(store.path_for(digest)),
                "lap_count": dataset.lap_count,
                "driver_count": dataset.driver_count,
                "same_lap_gaps": len(gaps),
                "lapped_drivers": len(lapped),
                "provider_times": len(raw_times),
                "deployment_authorized": False,
            },
            indent=2,
        )
    )

    if not all(checks.values()):
        raise SystemExit(1)

    print("CANONICAL SCHEMA V3 REGENERATION: PASS")


if __name__ == "__main__":
    main()
