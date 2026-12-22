from __future__ import annotations

from dataclasses import dataclass

from f1_rsai.data.canonical_collection_manifest import (
    CanonicalCollectionEntry,
    CanonicalCollectionError,
    CanonicalCollectionManifest,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
    CanonicalRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
    canonical_multi_race_fingerprint,
)
from f1_rsai.data.fastf1_batch_manifest import (
    FastF1BatchManifest,
)
from f1_rsai.data.fastf1_canonical_replay import (
    FastF1CanonicalReplay,
)


@dataclass(frozen=True, slots=True)
class FastF1CanonicalBatchResult:
    manifest: CanonicalCollectionManifest

    dataset: CanonicalMultiRaceDataset

    def __post_init__(self) -> None:
        if (
            canonical_multi_race_fingerprint(self.dataset)
            != self.manifest.canonical_dataset_fingerprint
        ):
            raise CanonicalCollectionError("Canonical collection fingerprint mismatch.")

        if self.dataset.race_count != self.manifest.race_count:
            raise CanonicalCollectionError("Canonical collection race inventory mismatch.")

        if self.dataset.total_laps != self.manifest.lap_count:
            raise CanonicalCollectionError("Canonical collection lap inventory mismatch.")


class FastF1CanonicalBatch:
    def __init__(
        self,
        replay: FastF1CanonicalReplay,
        store: CanonicalRaceStore,
    ) -> None:
        self.replay = replay
        self.store = store

    def build(
        self,
        acquisition: FastF1BatchManifest,
        *,
        require_complete: bool = True,
    ) -> FastF1CanonicalBatchResult:
        if require_complete and not acquisition.complete_success:
            raise CanonicalCollectionError("Complete acquisition coverage is required.")

        if acquisition.successful_count == 0:
            raise CanonicalCollectionError("Acquisition contains no successful snapshots.")

        acquisition.verify_publications()

        entries: list[CanonicalCollectionEntry] = []

        datasets: list[CanonicalRaceDataset] = []

        successful = sorted(
            (entry for entry in acquisition.entries if entry.successful),
            key=lambda entry: (
                entry.request.season,
                entry.request.round,
            ),
        )

        for entry in successful:
            provenance = entry.provenance

            if provenance is None:
                raise CanonicalCollectionError("Successful acquisition lacks provenance.")

            replayed = self.replay.replay(provenance)

            dataset = replayed.dataset

            self.store.save(
                dataset,
                require_valid=True,
            )

            restored = self.store.load(replayed.canonical_fingerprint)

            entries.append(
                CanonicalCollectionEntry(
                    season=entry.request.season,
                    round_number=entry.request.round,
                    snapshot_manifest_sha256=(provenance.manifest_sha256),
                    canonical_fingerprint=(replayed.canonical_fingerprint),
                    lap_count=restored.lap_count,
                    driver_count=restored.driver_count,
                )
            )

            datasets.append(restored)

        acquisition.verify_publications()

        collection = CanonicalMultiRaceDataset(races=tuple(datasets))

        manifest = CanonicalCollectionManifest(
            acquisition_manifest_fingerprint=(acquisition.fingerprint),
            acquisition_dataset_fingerprint=(acquisition.dataset_fingerprint),
            canonical_dataset_fingerprint=(canonical_multi_race_fingerprint(collection)),
            requested_races=acquisition.total_races,
            entries=tuple(entries),
        )

        return FastF1CanonicalBatchResult(
            manifest=manifest,
            dataset=collection,
        )
