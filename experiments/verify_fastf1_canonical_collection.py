from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from f1_rsai.data.canonical_collection_manifest import (
    CanonicalCollectionEntry,
    CanonicalCollectionError,
    CanonicalCollectionManifest,
)
from f1_rsai.data.canonical_collection_store import (
    CanonicalCollectionStore,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
    canonical_multi_race_fingerprint,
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

EXPECTED_CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6403115e4812f377f7a2f7ed1af4a31b"

EXPECTED_COLLECTION_DIGEST = "3197740bc086703683c580a4dfae23facd7c34a1e0ec989638202e9058b548de"


def main() -> None:
    started = perf_counter()

    root = Path(__file__).resolve().parents[1]

    raw_directory = root / "data" / "raw" / "fastf1"

    canonical_directory = root / "data" / "processed" / "fastf1" / "canonical"

    print("=" * 70)
    print("FASTF1 CANONICAL COLLECTION INTEGRATION")
    print("=" * 70)
    print("Execution mode: offline")
    print("Authentication required: no")
    print("Race: 2024 Japanese Grand Prix")

    existing_store = CanonicalRaceStore(canonical_directory)

    existing = existing_store.load(EXPECTED_CANONICAL_DIGEST)

    existing_collection = CanonicalMultiRaceDataset(races=(existing,))

    offline = FastF1OfflineClient(raw_directory)

    from f1_rsai.data.clients.fastf1 import (
        FastF1SessionRequest,
    )

    request = FastF1SessionRequest(2024, 4)

    references = offline.discover(request)

    matching = []

    for reference in references:
        provenance = FastF1SnapshotProvenance.capture(reference)

        if provenance.manifest_sha256 == EXPECTED_SNAPSHOT_DIGEST:
            matching.append(provenance)

    if len(matching) != 1:
        raise RuntimeError("Expected exactly one pinned Japanese GP snapshot.")

    provenance = matching[0]

    replay = FastF1CanonicalReplay(offline)

    replayed = replay.replay(provenance)

    repeated = replay.replay(provenance)

    collection = CanonicalMultiRaceDataset(races=(replayed.dataset,))

    collection_digest = canonical_multi_race_fingerprint(collection)

    entry = CanonicalCollectionEntry(
        season=2024,
        round_number=4,
        snapshot_manifest_sha256=(provenance.manifest_sha256),
        canonical_fingerprint=(replayed.canonical_fingerprint),
        lap_count=replayed.dataset.lap_count,
        driver_count=replayed.dataset.driver_count,
    )

    checks: dict[str, bool] = {
        "pinned snapshot identity": (provenance.manifest_sha256 == EXPECTED_SNAPSHOT_DIGEST),
        "race identity": (
            replayed.dataset.session.race.season == 2024
            and replayed.dataset.session.race.round_number == 4
        ),
        "lap inventory": (replayed.dataset.lap_count == 907),
        "driver inventory": (replayed.dataset.driver_count == 20),
        "deterministic canonical replay": (
            replayed.canonical_fingerprint == repeated.canonical_fingerprint
        ),
        "canonical fingerprint preserved": (
            replayed.canonical_fingerprint == EXPECTED_CANONICAL_DIGEST
        ),
        "canonical collection fingerprint preserved": (
            collection_digest == EXPECTED_COLLECTION_DIGEST
        ),
        "existing canonical dataset preserved": (existing == replayed.dataset),
        "existing collection fingerprint preserved": (
            canonical_multi_race_fingerprint(existing_collection) == collection_digest
        ),
        "record snapshot provenance": all(
            record.provenance.snapshot_manifest_sha256 == EXPECTED_SNAPSHOT_DIGEST
            for record in replayed.dataset.records
        ),
    }

    with tempfile.TemporaryDirectory(prefix="f1-rsai-collection-") as temporary:
        temporary_root = Path(temporary)

        store = CanonicalRaceStore(temporary_root / "canonical")

        store.save(
            replayed.dataset,
            require_valid=True,
        )

        collection_store = CanonicalCollectionStore(
            temporary_root / "collections",
            store,
        )

        # These two digests are deliberately test-only.
        # No historical acquisition manifest is fabricated
        # or published to the production data directory.
        manifest = CanonicalCollectionManifest(
            acquisition_manifest_fingerprint="1" * 64,
            acquisition_dataset_fingerprint="2" * 64,
            canonical_dataset_fingerprint=(collection_digest),
            requested_races=46,
            entries=(entry,),
        )

        path = collection_store.save(manifest)

        restored_manifest = collection_store.load(manifest.fingerprint)

        restored_collection = collection_store.restore(restored_manifest)

        checks.update(
            {
                "collection manifest publication": (path.is_file()),
                "collection manifest round trip": (restored_manifest == manifest),
                "collection dataset round trip": (restored_collection == collection),
                "collection fingerprint round trip": (
                    canonical_multi_race_fingerprint(restored_collection) == collection_digest
                ),
                "idempotent collection publication": (collection_store.save(manifest) == path),
                "partial coverage preserved": (
                    not restored_manifest.complete
                    and restored_manifest.race_count == 1
                    and restored_manifest.requested_races == 46
                ),
            }
        )

        incorrect_entry = replace(
            entry,
            snapshot_manifest_sha256="0" * 64,
        )

        incorrect_manifest = replace(
            manifest,
            entries=(incorrect_entry,),
        )

        provenance_rejected = False

        try:
            collection_store.restore(incorrect_manifest)
        except CanonicalCollectionError:
            provenance_rejected = True

        checks["incorrect snapshot provenance rejected"] = provenance_rejected

        incorrect_inventory = replace(
            manifest,
            entries=(
                replace(
                    entry,
                    lap_count=908,
                ),
            ),
        )

        inventory_rejected = False

        try:
            collection_store.restore(incorrect_inventory)
        except CanonicalCollectionError:
            inventory_rejected = True

        checks["incorrect lap inventory rejected"] = inventory_rejected

        original_bytes = path.read_bytes()

        tampering_rejected = False

        try:
            with path.open("ab") as handle:
                handle.write(b"tampered")

            try:
                collection_store.load(manifest.fingerprint)
            except CanonicalCollectionError:
                tampering_rejected = True

        finally:
            path.write_bytes(original_bytes)

        checks["manifest tampering rejected"] = tampering_rejected

        checks["restored manifest verified"] = (
            collection_store.load(manifest.fingerprint) == manifest
        )

    print()
    print("VERIFICATION")
    print("-" * 70)

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"

        print(f"{status} | {name}")

    print("-" * 70)

    print(f"Passed: {sum(checks.values())}/{len(checks)}")

    print()
    print("COLLECTION SUMMARY")
    print("-" * 70)

    print(
        json.dumps(
            {
                "season": 2024,
                "round_number": 4,
                "race_count": 1,
                "lap_count": replayed.dataset.lap_count,
                "driver_count": replayed.dataset.driver_count,
                "snapshot_manifest_sha256": (provenance.manifest_sha256),
                "canonical_fingerprint": (replayed.canonical_fingerprint),
                "canonical_collection_fingerprint": (collection_digest),
                "historical_acquisition_complete": False,
                "production_manifest_published": False,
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
    print("FASTF1 CANONICAL COLLECTION INTEGRATION: PASS")


if __name__ == "__main__":
    main()
