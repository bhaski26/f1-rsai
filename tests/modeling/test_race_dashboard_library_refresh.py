"""Offline historical library refresh and integrity tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from f1_rsai.dashboard.dashboard_contract import DashboardError
from f1_rsai.dashboard.dashboard_historical import (
    HistoricalRaceLibrary,
)
from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalRaceLap,
    CanonicalSessionMetadata,
    RaceIdentity,
    RaceSourceProvenance,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
    encode_canonical_race,
)

TIMESTAMP = datetime(
    2024,
    4,
    7,
    12,
    tzinfo=UTC,
)


def make_dataset(
    season: int = 2024,
    round_number: int = 4,
) -> CanonicalRaceDataset:
    """Construct isolated synthetic test evidence."""

    session = SessionIdentity(
        race=RaceIdentity(
            season=season,
            round_number=round_number,
        ),
    )

    def provenance(
        record: str,
    ) -> RaceSourceProvenance:
        return RaceSourceProvenance(
            source="test_fixture",
            source_record_id=(f"{session.session_key}:{record}"),
            retrieved_at=TIMESTAMP,
            provider_version="test",
            snapshot_manifest_sha256="a" * 64,
        )

    metadata = CanonicalSessionMetadata(
        session=session,
        provenance=provenance("metadata"),
        event_name="Test Grand Prix",
        session_name="Race",
        scheduled_laps=4,
    )

    driver = CanonicalDriverEntry(
        session=session,
        provenance=provenance("driver"),
        driver_id="test_driver",
        driver_number=1,
        abbreviation="TST",
    )

    laps = tuple(
        CanonicalRaceLap(
            session=session,
            provenance=provenance(f"lap:{number}"),
            driver_id=driver.driver_id,
            driver_number=1,
            lap_number=number,
            lap_time_seconds=90.0,
            lap_start_seconds=(number - 1) * 90.0,
            lap_end_seconds=number * 90.0,
            compound=TyreCompound.MEDIUM,
            tyre_age_laps=number,
            position=1,
            is_accurate=True,
            is_deleted=False,
        )
        for number in range(1, 5)
    )

    return CanonicalRaceDataset(
        metadata=metadata,
        drivers=(driver,),
        laps=laps,
    )


def catalog_digests(
    library: HistoricalRaceLibrary,
) -> set[str]:
    return {session["digest"] for session in library.catalog_payload()["sessions"]}


def test_missing_directory_can_later_receive_archive(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    library = HistoricalRaceLibrary(canonical_dir=directory)

    assert library.catalog_payload()["sessions"] == []

    assert not directory.exists()

    store = CanonicalRaceStore(directory)

    path = store.save(make_dataset())

    assert catalog_digests(library) == {path.stem}

    payload = library.session_payload(path.stem)

    assert payload["metadata"]["season"] == 2024

    assert payload["metadata"]["source"] == "test_fixture"

    assert payload["deployment_authorized"] is False


def test_new_races_appear_without_restart(
    tmp_path: Path,
) -> None:
    store = CanonicalRaceStore(tmp_path / "canonical")

    first = store.save(make_dataset(2024, 4))

    library = HistoricalRaceLibrary(store.directory)

    assert catalog_digests(library) == {first.stem}

    second = store.save(make_dataset(2023, 10))

    third = store.save(make_dataset(2025, 1))

    catalog = library.catalog_payload()

    assert catalog["seasons"] == [
        2025,
        2024,
        2023,
    ]

    assert catalog_digests(library) == {
        first.stem,
        second.stem,
        third.stem,
    }

    assert library.session_payload(second.stem)["metadata"]["round_number"] == 10


def test_unchanged_artifacts_are_not_redecoded(
    tmp_path: Path,
) -> None:
    store = CanonicalRaceStore(tmp_path / "canonical")

    first = store.save(make_dataset(2024, 4))

    library = HistoricalRaceLibrary(store.directory)

    with patch.object(
        CanonicalRaceStore,
        "load",
        autospec=True,
        side_effect=CanonicalRaceStore.load,
    ) as loader:
        assert catalog_digests(library) == {first.stem}

        assert catalog_digests(library) == {first.stem}

        library.session_payload(first.stem)

        assert loader.call_count == 1

        second = store.save(make_dataset(2025, 1))

        assert catalog_digests(library) == {
            first.stem,
            second.stem,
        }

        assert loader.call_count == 2


def test_deleted_artifact_is_no_longer_available(
    tmp_path: Path,
) -> None:
    store = CanonicalRaceStore(tmp_path / "canonical")

    path = store.save(make_dataset())

    library = HistoricalRaceLibrary(store.directory)

    assert catalog_digests(library) == {path.stem}

    path.unlink()

    assert catalog_digests(library) == set()

    with pytest.raises(DashboardError):
        library.session_payload(path.stem)

    with pytest.raises(DashboardError):
        library.replay_frame_payload(
            path.stem,
            1,
        )


def test_changed_artifact_is_rejected_and_can_recover(
    tmp_path: Path,
) -> None:
    store = CanonicalRaceStore(tmp_path / "canonical")

    dataset = make_dataset()

    path = store.save(dataset)

    original_bytes = path.read_bytes()

    library = HistoricalRaceLibrary(store.directory)

    assert catalog_digests(library) == {path.stem}

    path.write_bytes(b"corrupted historical archive")

    catalog = library.catalog_payload()

    assert catalog["sessions"] == []

    assert len(catalog["rejected_artifacts"]) == 1

    assert catalog["rejected_artifacts"][0]["digest"] == path.stem

    with pytest.raises(DashboardError):
        library.session_payload(path.stem)

    path.write_bytes(original_bytes)

    assert catalog_digests(library) == {path.stem}

    assert library.catalog_payload()["rejected_artifacts"] == []

    assert library.session_payload(path.stem)["metadata"]["season"] == 2024


def test_misnamed_canonical_artifact_is_rejected(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    directory.mkdir()

    dataset = make_dataset()

    invalid_digest = "0" * 64

    path = directory / (f"{invalid_digest}.json")

    path.write_bytes(encode_canonical_race(dataset))

    library = HistoricalRaceLibrary(directory)

    catalog = library.catalog_payload()

    assert catalog["sessions"] == []

    assert catalog["rejected_artifacts"][0]["digest"] == invalid_digest

    with pytest.raises(DashboardError):
        library.session_payload(invalid_digest)


def test_partial_publication_files_are_ignored(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    directory.mkdir()

    (directory / ".canonical-staging.tmp").write_bytes(b"incomplete publication")

    library = HistoricalRaceLibrary(directory)

    catalog = library.catalog_payload()

    assert catalog["sessions"] == []

    assert catalog["rejected_artifacts"] == []


def test_catalog_diagnostics_are_independently_owned(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    directory.mkdir()

    path = directory / (f"{'0' * 64}.json")

    path.write_bytes(b"invalid artifact")

    library = HistoricalRaceLibrary(directory)

    first = library.catalog_payload()

    first["rejected_artifacts"][0]["reason"] = "modified by caller"

    second = library.catalog_payload()

    assert second["rejected_artifacts"][0]["reason"] != "modified by caller"

    first["rejected_artifacts"].clear()

    assert len(library.catalog_payload()["rejected_artifacts"]) == 1


def test_cached_counterfactual_cannot_bypass_removal(
    tmp_path: Path,
) -> None:
    store = CanonicalRaceStore(tmp_path / "canonical")

    path = store.save(make_dataset())

    library = HistoricalRaceLibrary(store.directory)

    first = library.counterfactual_payload(
        path.stem,
        "test_driver",
        1,
    )

    assert first["eligible"] is False

    path.unlink()

    with pytest.raises(DashboardError):
        library.counterfactual_payload(
            path.stem,
            "test_driver",
            1,
        )


def test_concurrent_catalog_requests_remain_consistent(
    tmp_path: Path,
) -> None:
    store = CanonicalRaceStore(tmp_path / "canonical")

    first = store.save(make_dataset(2024, 4))

    library = HistoricalRaceLibrary(store.directory)

    def read_catalog() -> tuple[
        set[str],
        set[int],
    ]:
        payload = library.catalog_payload()

        return (
            {item["digest"] for item in payload["sessions"]},
            set(payload["seasons"]),
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        pending = [executor.submit(read_catalog) for _ in range(12)]

        second = store.save(make_dataset(2025, 1))

        pending.extend(executor.submit(read_catalog) for _ in range(12))

        results = [request.result(timeout=30) for request in pending]

    valid_snapshots = (
        (
            {first.stem},
            {2024},
        ),
        (
            {first.stem, second.stem},
            {2024, 2025},
        ),
    )

    for result in results:
        assert result in valid_snapshots

    assert catalog_digests(library) == {
        first.stem,
        second.stem,
    }
