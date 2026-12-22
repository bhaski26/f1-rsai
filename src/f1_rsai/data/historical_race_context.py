from __future__ import annotations

import hashlib
from dataclasses import dataclass

from f1_rsai.data.canonical_collection_manifest import (
    CanonicalCollectionError,
    CanonicalCollectionManifest,
    encode_collection_payload,
)
from f1_rsai.data.canonical_collection_store import (
    CanonicalCollectionStore,
)
from f1_rsai.data.canonical_race_store import (
    canonical_multi_race_fingerprint,
)
from f1_rsai.data.fastf1_batch_manifest import (
    FastF1BatchManifest,
)
from f1_rsai.data.race_context_contract import (
    RaceContextTrainingDataset,
)
from f1_rsai.data.race_context_features import (
    RaceContextFeatureBuilder,
)


@dataclass(frozen=True, slots=True)
class HistoricalRaceContextDataset:
    acquisition_manifest_fingerprint: str

    acquisition_dataset_fingerprint: str

    collection_manifest_fingerprint: str

    canonical_dataset_fingerprint: str

    requested_races: int

    canonical_races: int

    dataset: RaceContextTrainingDataset

    def __post_init__(self) -> None:
        if self.dataset.source_dataset_fingerprint != self.canonical_dataset_fingerprint:
            raise CanonicalCollectionError("Historical feature source fingerprint mismatch.")

        if not (0 < self.canonical_races <= self.requested_races):
            raise CanonicalCollectionError("Invalid historical race inventory.")

        if self.dataset.row_count < 1:
            raise CanonicalCollectionError("Historical feature dataset is empty.")

        if self.feature_race_count > self.canonical_races:
            raise CanonicalCollectionError("Historical feature race inventory mismatch.")

    @property
    def race_keys(
        self,
    ) -> tuple[tuple[int, int], ...]:
        return tuple(
            sorted(
                {
                    (
                        row.feature_row.session.race.season,
                        row.feature_row.session.race.round_number,
                    )
                    for row in self.dataset.rows
                }
            )
        )

    @property
    def feature_race_count(self) -> int:
        return len(self.race_keys)

    @property
    def complete_acquisition(self) -> bool:
        return self.canonical_races == self.requested_races

    @property
    def complete_feature_coverage(self) -> bool:
        return self.feature_race_count == self.canonical_races

    @property
    def feature_dataset_fingerprint(self) -> str:
        return hashlib.sha256(
            encode_collection_payload(self.dataset.model_dump(mode="json"))
        ).hexdigest()

    def payload(self) -> dict[str, object]:
        return {
            "version": 1,
            "acquisition_manifest_fingerprint": (self.acquisition_manifest_fingerprint),
            "acquisition_dataset_fingerprint": (self.acquisition_dataset_fingerprint),
            "collection_manifest_fingerprint": (self.collection_manifest_fingerprint),
            "canonical_dataset_fingerprint": (self.canonical_dataset_fingerprint),
            "feature_dataset_fingerprint": (self.feature_dataset_fingerprint),
            "feature_version": (self.dataset.feature_version),
            "requested_races": self.requested_races,
            "canonical_races": self.canonical_races,
            "feature_races": self.feature_race_count,
            "feature_rows": self.dataset.row_count,
            "race_keys": [list(key) for key in self.race_keys],
            "complete_acquisition": (self.complete_acquisition),
            "complete_feature_coverage": (self.complete_feature_coverage),
            "deployment_authorized": False,
        }

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(encode_collection_payload(self.payload())).hexdigest()


def verify_acquisition_collection(
    acquisition: FastF1BatchManifest,
    collection: CanonicalCollectionManifest,
    *,
    require_complete: bool = True,
) -> None:
    if acquisition.fingerprint != collection.acquisition_manifest_fingerprint:
        raise CanonicalCollectionError("Acquisition manifest fingerprint mismatch.")

    if acquisition.dataset_fingerprint != collection.acquisition_dataset_fingerprint:
        raise CanonicalCollectionError("Acquisition dataset fingerprint mismatch.")

    if acquisition.total_races != collection.requested_races:
        raise CanonicalCollectionError("Acquisition requested race count mismatch.")

    if acquisition.successful_count != collection.race_count:
        raise CanonicalCollectionError("Acquisition successful race count mismatch.")

    if require_complete and (not acquisition.complete_success or not collection.complete):
        raise CanonicalCollectionError("Complete historical acquisition is required.")

    expected: dict[
        tuple[int, int],
        str,
    ] = {}

    for entry in acquisition.entries:
        if not entry.successful:
            continue

        provenance = entry.provenance

        if provenance is None:
            raise CanonicalCollectionError("Successful acquisition lacks provenance.")

        key = (
            entry.request.season,
            entry.request.round,
        )

        expected[key] = provenance.manifest_sha256

    observed = {entry.race_key: (entry.snapshot_manifest_sha256) for entry in collection.entries}

    if observed != expected:
        raise CanonicalCollectionError("Acquisition snapshot inventory mismatch.")

    acquisition.verify_publications()


class HistoricalRaceContextBuilder:
    def __init__(
        self,
        collection_store: CanonicalCollectionStore,
        feature_builder: RaceContextFeatureBuilder | None = None,
    ) -> None:
        self.collection_store = collection_store

        self.feature_builder = (
            RaceContextFeatureBuilder() if feature_builder is None else feature_builder
        )

    def build(
        self,
        acquisition: FastF1BatchManifest,
        collection_fingerprint: str,
        *,
        require_complete: bool = True,
    ) -> HistoricalRaceContextDataset:
        manifest = self.collection_store.load(collection_fingerprint)

        verify_acquisition_collection(
            acquisition,
            manifest,
            require_complete=require_complete,
        )

        canonical = self.collection_store.restore(manifest)

        if canonical_multi_race_fingerprint(canonical) != manifest.canonical_dataset_fingerprint:
            raise CanonicalCollectionError("Historical canonical fingerprint mismatch.")

        features = self.feature_builder.build_multi_race_training(canonical)

        result = HistoricalRaceContextDataset(
            acquisition_manifest_fingerprint=(acquisition.fingerprint),
            acquisition_dataset_fingerprint=(acquisition.dataset_fingerprint),
            collection_manifest_fingerprint=(manifest.fingerprint),
            canonical_dataset_fingerprint=(manifest.canonical_dataset_fingerprint),
            requested_races=(manifest.requested_races),
            canonical_races=manifest.race_count,
            dataset=features,
        )

        expected_keys = {entry.race_key for entry in manifest.entries}

        if not set(result.race_keys).issubset(expected_keys):
            raise CanonicalCollectionError("Unexpected historical feature race.")

        if require_complete and (not result.complete_feature_coverage):
            raise CanonicalCollectionError("Historical feature coverage is incomplete.")

        acquisition.verify_publications()

        return result
