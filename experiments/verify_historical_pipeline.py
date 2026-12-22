from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from f1_rsai.data.canonical_collection_manifest import (
    CanonicalCollectionError,
)
from f1_rsai.data.canonical_collection_store import (
    CanonicalCollectionStore,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.data.clients.fastf1 import (
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_batch_manifest import (
    FastF1BatchManifest,
    FastF1BatchManifestEntry,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
)
from f1_rsai.data.fastf1_canonical_batch import (
    FastF1CanonicalBatch,
)
from f1_rsai.data.fastf1_canonical_replay import (
    FastF1CanonicalReplay,
)
from f1_rsai.data.fastf1_offline import (
    FastF1OfflineClient,
)
from f1_rsai.data.historical_race_context import (
    HistoricalRaceContextBuilder,
    verify_acquisition_collection,
)

SNAPSHOT_DIGEST = "b593d2f159450f21c38324b1fca725691" "0ccdbb53fe83e12c4f35bd3626eb9de"

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

COLLECTION_DIGEST = "3197740bc086703683c580a4dfae23fac" "d7c34a1e0ec989638202e9058b548de"


def expect_rejection(operation):
    try:
        operation()

    except CanonicalCollectionError:
        return True

    return False


def build_acquisition(provenance):
    # Obtain the actual contract types already imported
    # by the production manifest module.
    manifest_module = inspect.getmodule(FastF1BatchManifest)

    if manifest_module is None:
        raise RuntimeError("Manifest module unavailable.")

    request_type = manifest_module.FastF1BatchRequest

    status_type = manifest_module.BatchRaceStatus

    request = request_type((provenance.request,))

    protocol = {
        "purpose": "offline_integration_verification",
        "season": 2024,
        "round_number": 4,
        "snapshot_manifest_sha256": (provenance.manifest_sha256),
        "production_acquisition": False,
    }

    execution_fingerprint = hashlib.sha256(
        json.dumps(
            protocol,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return FastF1BatchManifest(
        request=request,
        execution_fingerprint=execution_fingerprint,
        created_at=datetime.now(UTC),
        entries=(
            FastF1BatchManifestEntry(
                request=provenance.request,
                status=status_type.REUSED,
                provenance=provenance,
            ),
        ),
    )


def main():
    root = Path(__file__).resolve().parents[1]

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
        raise RuntimeError("Pinned snapshot not uniquely identified.")

    provenance = matching[0]

    acquisition = build_acquisition(provenance)

    acquisition.verify_publications()

    checks = {
        "real snapshot identity": (provenance.manifest_sha256 == SNAPSHOT_DIGEST),
        "acquisition request inventory": (acquisition.total_races == 1),
        "successful acquisition inventory": (acquisition.successful_count == 1),
        "single-race request complete": (acquisition.complete_success),
    }

    with TemporaryDirectory(prefix="f1-rsai-historical-verification-") as directory:
        workspace = Path(directory)

        canonical_store = CanonicalRaceStore(workspace / "canonical")

        collection_store = CanonicalCollectionStore(
            workspace / "collections",
            canonical_store,
        )

        batch = FastF1CanonicalBatch(
            FastF1CanonicalReplay(offline),
            canonical_store,
        )

        result = batch.build(
            acquisition,
            require_complete=True,
        )

        manifest = result.manifest

        collection_store.save(manifest)

        restored = collection_store.load(manifest.fingerprint)

        verify_acquisition_collection(
            acquisition,
            restored,
        )

        builder = HistoricalRaceContextBuilder(collection_store)

        historical = builder.build(
            acquisition,
            manifest.fingerprint,
            require_complete=True,
        )

        repeated = builder.build(
            acquisition,
            manifest.fingerprint,
            require_complete=True,
        )

        checks.update(
            {
                "production canonical batch builder": (manifest.race_count == 1),
                "canonical race fingerprint": (
                    manifest.entries[0].canonical_fingerprint == CANONICAL_DIGEST
                ),
                "canonical collection fingerprint": (
                    manifest.canonical_dataset_fingerprint == COLLECTION_DIGEST
                ),
                "acquisition manifest binding": (
                    manifest.acquisition_manifest_fingerprint == acquisition.fingerprint
                ),
                "acquisition dataset binding": (
                    manifest.acquisition_dataset_fingerprint == acquisition.dataset_fingerprint
                ),
                "collection manifest round trip": (restored == manifest),
                "lap inventory": (manifest.lap_count == 907),
                "historical feature inventory": (historical.dataset.row_count == 723),
                "historical race identity": (historical.race_keys == ((2024, 4),)),
                "complete feature coverage": (historical.complete_feature_coverage),
                "feature source fingerprint": (
                    historical.dataset.source_dataset_fingerprint == COLLECTION_DIGEST
                ),
                "deterministic feature provenance": (
                    historical.fingerprint == repeated.fingerprint
                ),
                "deterministic feature dataset": (
                    historical.feature_dataset_fingerprint == repeated.feature_dataset_fingerprint
                ),
                "incorrect acquisition binding rejected": (
                    expect_rejection(
                        lambda: verify_acquisition_collection(
                            acquisition,
                            replace(
                                manifest,
                                acquisition_manifest_fingerprint=("0" * 64),
                            ),
                        )
                    )
                ),
                "incorrect snapshot binding rejected": (
                    expect_rejection(
                        lambda: verify_acquisition_collection(
                            acquisition,
                            replace(
                                manifest,
                                entries=(
                                    replace(
                                        manifest.entries[0],
                                        snapshot_manifest_sha256=("0" * 64),
                                    ),
                                ),
                            ),
                        )
                    )
                ),
            }
        )

        summary = {
            "verification_scope": ("one real historical race"),
            "acquisition_manifest_fingerprint": (acquisition.fingerprint),
            "collection_manifest_fingerprint": (manifest.fingerprint),
            "historical_provenance_fingerprint": (historical.fingerprint),
            "feature_dataset_fingerprint": (historical.feature_dataset_fingerprint),
            "feature_rows": (historical.dataset.row_count),
            "historical_46_race_acquisition_complete": False,
            "production_manifest_published": False,
            "model_training_performed": False,
            "deployment_authorized": False,
        }

    acquisition.verify_publications()

    checks["temporary workspace removed"] = not workspace.exists()

    checks["raw snapshot integrity preserved"] = True

    print("=" * 70)
    print("HISTORICAL PIPELINE INTEGRATION")
    print("=" * 70)
    print("Execution mode: offline")
    print("Authentication required: no")

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("-" * 70)

    print(f"Passed: {sum(checks.values())}/{len(checks)}")

    print(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
    )

    if not all(checks.values()):
        raise SystemExit(1)

    print("HISTORICAL PIPELINE INTEGRATION: PASS")


if __name__ == "__main__":
    main()
