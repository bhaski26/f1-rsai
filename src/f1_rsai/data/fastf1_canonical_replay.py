from __future__ import annotations

from dataclasses import dataclass

from f1_rsai.data.canonical_race_dataset import (
    CanonicalRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    canonical_race_fingerprint,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
)
from f1_rsai.data.fastf1_canonical import (
    FastF1CanonicalTransformer,
)
from f1_rsai.data.fastf1_offline import (
    FastF1OfflineClient,
)


class FastF1CanonicalReplayError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class FastF1CanonicalReplayResult:
    provenance: FastF1SnapshotProvenance

    dataset: CanonicalRaceDataset

    canonical_fingerprint: str

    def __post_init__(self) -> None:
        if canonical_race_fingerprint(self.dataset) != self.canonical_fingerprint:
            raise FastF1CanonicalReplayError("Canonical replay fingerprint mismatch.")

        race = self.dataset.session.race

        if (
            race.season != self.provenance.request.season
            or race.round_number != self.provenance.request.round
        ):
            raise FastF1CanonicalReplayError("Canonical replay race identity mismatch.")

    def payload(self) -> dict[str, object]:
        return {
            "season": self.provenance.request.season,
            "round_number": self.provenance.request.round,
            "snapshot_manifest_sha256": (self.provenance.manifest_sha256),
            "canonical_fingerprint": (self.canonical_fingerprint),
            "lap_count": self.dataset.lap_count,
            "driver_count": self.dataset.driver_count,
        }


class FastF1CanonicalReplay:
    def __init__(
        self,
        offline: FastF1OfflineClient,
    ) -> None:
        self.offline = offline

    def replay(
        self,
        provenance: FastF1SnapshotProvenance,
    ) -> FastF1CanonicalReplayResult:
        provenance.verify()

        replayed = self.offline.replay(provenance.reference)

        data = replayed.data

        if data.request != provenance.request:
            raise FastF1CanonicalReplayError("Snapshot replay request mismatch.")

        if data.retrieved_at != provenance.retrieved_at:
            raise FastF1CanonicalReplayError("Snapshot retrieval timestamp mismatch.")

        transformer = FastF1CanonicalTransformer(
            season=data.request.season,
            round_number=data.request.round,
            retrieved_at=data.retrieved_at,
            provider_version=data.provider_version,
            manifest_sha256=provenance.manifest_sha256,
        )

        dataset = transformer.transform(
            event_name=data.event_name,
            session_name=data.session_name,
            session_date=data.session_date,
            laps=data.laps,
            weather=data.weather,
            race_control_messages=(data.race_control_messages),
            results=data.results,
        )

        provenance.verify()

        return FastF1CanonicalReplayResult(
            provenance=provenance,
            dataset=dataset,
            canonical_fingerprint=(canonical_race_fingerprint(dataset)),
        )
