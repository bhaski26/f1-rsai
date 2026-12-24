"""Cache-independent Phase 10 historical archive and replay regressions."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from f1_rsai.dashboard.dashboard_contract import DashboardError
from f1_rsai.dashboard.dashboard_historical import HistoricalRaceLibrary
from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalRaceControlEvent,
    CanonicalRaceLap,
    CanonicalSessionMetadata,
    RaceControlCategory,
    RaceIdentity,
    RaceSourceProvenance,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import CanonicalRaceDataset
from f1_rsai.data.canonical_race_store import (
    canonical_race_fingerprint,
    encode_canonical_race,
)

ORIGIN = datetime(2024, 1, 1, tzinfo=UTC)


def make_fixture(
    season: int = 2024,
) -> CanonicalRaceDataset:
    """Build deterministic synthetic acceptance data.

    These records are test fixtures, not actual Formula 1 results.
    """

    session = SessionIdentity(
        race=RaceIdentity(
            season=season,
            round_number=1,
        )
    )

    def provenance(
        record_id: str,
    ) -> RaceSourceProvenance:
        return RaceSourceProvenance(
            source="synthetic_acceptance_fixture",
            source_record_id=record_id,
            retrieved_at=ORIGIN,
        )

    drivers = tuple(
        CanonicalDriverEntry(
            session=session,
            provenance=provenance(driver_id),
            driver_id=driver_id,
            driver_number=number,
        )
        for driver_id, number in (
            ("LEADER", 1),
            ("TRAILER", 2),
        )
    )

    laps = tuple(
        CanonicalRaceLap(
            session=session,
            provenance=provenance(f"{driver_id}-{lap}"),
            driver_id=driver_id,
            lap_number=lap,
            lap_end_seconds=end,
            position=position,
            compound=TyreCompound.MEDIUM,
            tyre_age_laps=lap,
        )
        for driver_id, lap, end, position in (
            ("LEADER", 1, 90.0, 1),
            ("LEADER", 2, 180.0, 1),
            ("LEADER", 3, 270.0, 1),
            ("TRAILER", 1, 100.0, 2),
            ("TRAILER", 2, 290.0, 2),
        )
    )

    controls = (
        CanonicalRaceControlEvent(
            session=session,
            provenance=provenance("available"),
            event_id="available",
            event_seconds=179.5,
            lap_number=2,
            scope="Track",
            flag="GREEN",
            category=RaceControlCategory.FLAG,
            message="Available before cutoff",
        ),
        CanonicalRaceControlEvent(
            session=session,
            provenance=provenance("delayed"),
            event_id="delayed",
            event_seconds=180.75,
            lap_number=2,
            scope="Track",
            flag="YELLOW",
            category=RaceControlCategory.FLAG,
            message="Not yet available at cutoff",
        ),
        CanonicalRaceControlEvent(
            session=session,
            provenance=provenance("unknown-clock"),
            event_id="unknown-clock",
            event_at=ORIGIN,
            lap_number=1,
            scope="Track",
            flag="RED",
            category=RaceControlCategory.FLAG,
            message="No resolved relative clock",
        ),
        CanonicalRaceControlEvent(
            session=session,
            provenance=provenance("future"),
            event_id="future",
            event_seconds=290.0,
            lap_number=3,
            scope="Track",
            flag="RED",
            category=RaceControlCategory.FLAG,
            message="Later race event",
        ),
    )

    return CanonicalRaceDataset(
        metadata=CanonicalSessionMetadata(
            session=session,
            provenance=provenance("metadata"),
            event_name="Synthetic acceptance fixture",
            session_name="Race",
            scheduled_laps=5,
        ),
        drivers=drivers,
        laps=laps,
        race_control_events=controls,
    )


def write_fixture(
    directory: Path,
    dataset: CanonicalRaceDataset,
) -> str:
    """Persist test data under its actual canonical fingerprint."""

    digest = canonical_race_fingerprint(dataset)

    path = directory / f"{digest}.json"

    path.write_bytes(encode_canonical_race(dataset))

    return digest


def test_archive_accepts_only_matching_content_address(
    tmp_path: Path,
) -> None:
    dataset = make_fixture()

    digest = write_fixture(
        tmp_path,
        dataset,
    )

    wrong_digest = "0" * 64

    raw = encode_canonical_race(dataset)

    (tmp_path / f"{wrong_digest}.json").write_bytes(raw)

    (tmp_path / "alias.json").write_bytes(raw)

    library = HistoricalRaceLibrary(canonical_dir=tmp_path)

    catalog = library.catalog_payload()

    assert [session["digest"] for session in catalog["sessions"]] == [digest]

    assert catalog["sessions"][0]["file_bytes"] == len(raw)

    assert {item["file"] for item in catalog["rejected_artifacts"]} == {
        f"{wrong_digest}.json",
        "alias.json",
    }

    for invalid in (
        wrong_digest,
        "alias",
    ):
        with pytest.raises(DashboardError):
            library.session_payload(invalid)


def test_archive_concurrent_multiseason_discovery(
    tmp_path: Path,
) -> None:
    first = write_fixture(
        tmp_path,
        make_fixture(2023),
    )

    second = write_fixture(
        tmp_path,
        make_fixture(2024),
    )

    library = HistoricalRaceLibrary(canonical_dir=tmp_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        catalogs = list(
            pool.map(
                lambda _: library.catalog_payload(),
                range(8),
            )
        )

    for catalog in catalogs:
        assert catalog["seasons"] == [
            2024,
            2023,
        ]

        assert [session["digest"] for session in catalog["sessions"]] == [
            second,
            first,
        ]

        assert catalog["rejected_artifacts"] == []

        assert catalog["deployment_authorized"] is False


def test_replay_uses_first_lap_completion_and_availability(
    tmp_path: Path,
) -> None:
    digest = write_fixture(
        tmp_path,
        make_fixture(),
    )

    library = HistoricalRaceLibrary(canonical_dir=tmp_path)

    frame = library.replay_frame_payload(
        digest,
        2,
    )

    drivers = {row["driver_id"]: row for row in frame["drivers"]}

    # The leader completes lap 2 at 180 seconds.
    # Historical timing availability delay is 1.5 seconds.

    assert frame["cutoff_ms"] == 181_500

    assert drivers["LEADER"]["completed_laps"] == 2

    # The trailing driver does not complete lap 2
    # until 290 seconds. That observation is unavailable.

    assert drivers["TRAILER"]["completed_laps"] == 1

    # Future, delayed and unresolved control messages
    # must not be exposed in the causal replay frame.

    assert [row["event_id"] for row in frame["recent_race_control"]] == ["available"]

    assert frame["historical_availability_measured"] is False

    assert frame["deployment_authorized"] is False

    # Identical inputs must produce an identical replay.

    assert frame == library.replay_frame_payload(
        digest,
        2,
    )
