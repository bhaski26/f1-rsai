"""Historical archive residency and scalability regression tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from test_race_dashboard_library_refresh import (
    make_dataset,
)

from f1_rsai.dashboard.dashboard_archive import (
    HistoricalArchiveIndex,
)
from f1_rsai.dashboard.dashboard_contract import (
    DashboardError,
)
from f1_rsai.dashboard.dashboard_historical import (
    HistoricalRaceLibrary,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
    CanonicalRaceStoreError,
)


def populate_archive(
    directory: Path,
    count: int,
) -> list[Path]:
    """Publish isolated synthetic archive fixtures."""

    store = CanonicalRaceStore(directory)

    return [
        store.save(
            make_dataset(
                2024,
                round_number,
            )
        )
        for round_number in range(
            1,
            count + 1,
        )
    ]


@pytest.mark.parametrize(
    ("entries", "encoded_bytes"),
    [
        (0, 100),
        (1, 0),
        (-1, 100),
        (1, -1),
        (True, 100),
        (1, False),
    ],
)
def test_invalid_residency_configuration(
    tmp_path: Path,
    entries: int,
    encoded_bytes: int,
) -> None:
    with pytest.raises(ValueError):
        HistoricalArchiveIndex(
            tmp_path / "canonical",
            max_resident_datasets=entries,
            max_resident_encoded_bytes=encoded_bytes,
        )


def test_large_catalog_retains_bounded_datasets(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    artifacts = populate_archive(
        directory,
        count=16,
    )

    library = HistoricalRaceLibrary(
        directory,
        max_resident_datasets=3,
    )

    catalog = library.catalog_payload()

    assert len(catalog["sessions"]) == 16

    assert {row["digest"] for row in catalog["sessions"]} == {path.stem for path in artifacts}

    stats = library.archive_statistics()

    assert stats.indexed_datasets == 16

    assert stats.resident_datasets == 3

    assert stats.validation_attempts == 16

    assert stats.evictions == 13

    assert stats.resident_encoded_bytes <= stats.max_resident_encoded_bytes


def test_unchanged_catalog_does_not_redecode_evicted_races(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    populate_archive(
        directory,
        count=8,
    )

    library = HistoricalRaceLibrary(
        directory,
        max_resident_datasets=2,
    )

    first = library.catalog_payload()

    before = library.archive_statistics()

    second = library.catalog_payload()

    after = library.archive_statistics()

    assert first == second

    assert before.validation_attempts == after.validation_attempts == 8

    assert after.resident_datasets == 2

    assert after.directory_scans == before.directory_scans + 1


def test_targeted_lookup_does_not_scan_full_directory(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    paths = populate_archive(
        directory,
        count=8,
    )

    library = HistoricalRaceLibrary(
        directory,
        max_resident_datasets=2,
    )

    library.catalog_payload()

    before = library.archive_statistics()

    for path in paths:
        session = library.session_payload(path.stem)

        assert session["digest"] == path.stem

        assert session["deployment_authorized"] is False

    after = library.archive_statistics()

    assert after.directory_scans == before.directory_scans

    assert after.targeted_lookups == before.targeted_lookups + 8

    assert after.resident_datasets <= 2

    assert after.indexed_datasets == 8


def test_evicted_dataset_can_be_hydrated(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    paths = populate_archive(
        directory,
        count=4,
    )

    library = HistoricalRaceLibrary(
        directory,
        max_resident_datasets=1,
    )

    library.catalog_payload()

    # The catalog validates paths in sorted order.
    # The first should have been evicted.
    first = min(paths)

    before = library.archive_statistics()

    payload = library.session_payload(first.stem)

    after = library.archive_statistics()

    assert payload["digest"] == first.stem

    assert after.hydrations == (before.hydrations + 1)

    assert after.validation_attempts == (before.validation_attempts + 1)

    assert after.resident_datasets == 1


def test_resident_dataset_lookup_is_reused(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    path = populate_archive(
        directory,
        count=1,
    )[0]

    library = HistoricalRaceLibrary(directory)

    first = library.session_payload(path.stem)

    second = library.session_payload(path.stem)

    assert first == second

    stats = library.archive_statistics()

    assert stats.directory_scans == 0

    assert stats.validation_attempts == 1

    assert stats.resident_hits == 1

    assert stats.targeted_lookups == 2


def test_encoded_byte_budget_limits_residency(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    paths = populate_archive(
        directory,
        count=4,
    )

    largest = max(path.stat().st_size for path in paths)

    library = HistoricalRaceLibrary(
        directory,
        max_resident_datasets=10,
        max_resident_encoded_bytes=largest,
    )

    catalog = library.catalog_payload()

    stats = library.archive_statistics()

    assert len(catalog["sessions"]) == 4

    assert stats.indexed_datasets == 4

    assert stats.resident_datasets == 1

    assert stats.resident_encoded_bytes <= largest


def test_oversized_dataset_remains_queryable(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    path = populate_archive(
        directory,
        count=1,
    )[0]

    library = HistoricalRaceLibrary(
        directory,
        max_resident_datasets=2,
        max_resident_encoded_bytes=1,
    )

    catalog = library.catalog_payload()

    assert len(catalog["sessions"]) == 1

    assert library.archive_statistics().resident_datasets == 0

    payload = library.session_payload(path.stem)

    assert payload["digest"] == path.stem

    stats = library.archive_statistics()

    assert stats.indexed_datasets == 1

    assert stats.resident_datasets == 0

    assert stats.resident_encoded_bytes == 0

    assert stats.validation_attempts == 2


def test_new_race_supports_targeted_discovery(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    library = HistoricalRaceLibrary(directory)

    assert library.catalog_payload()["sessions"] == []

    store = CanonicalRaceStore(directory)

    path = store.save(
        make_dataset(
            2025,
            1,
        )
    )

    payload = library.session_payload(path.stem)

    assert payload["metadata"]["season"] == 2025

    stats = library.archive_statistics()

    assert stats.indexed_datasets == 1

    assert stats.directory_scans == 1

    assert stats.targeted_lookups == 1


def test_residency_eviction_preserves_research_cache(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    first, second = populate_archive(
        directory,
        count=2,
    )

    library = HistoricalRaceLibrary(
        directory,
        max_resident_datasets=1,
    )

    with patch.object(
        library,
        "_compute_replay_frame",
        return_value={
            "deployment_authorized": False,
            "lap": 2,
        },
    ) as compute:
        initial = library.replay_frame_payload(
            first.stem,
            2,
        )

        library.session_payload(second.stem)

        assert library.archive_statistics().resident_datasets == 1

        repeated = library.replay_frame_payload(
            first.stem,
            2,
        )

        assert repeated == initial

        compute.assert_called_once_with(
            first.stem,
            2,
        )

    stats = library.cache_statistics()["frames"]

    assert stats.hits == 1

    assert stats.entries == 1


def test_targeted_corruption_invalidates_research(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    first, second = populate_archive(
        directory,
        count=2,
    )

    library = HistoricalRaceLibrary(
        directory,
        max_resident_datasets=1,
    )

    with patch.object(
        library,
        "_compute_replay_frame",
        return_value={
            "deployment_authorized": False,
            "lap": 2,
        },
    ):
        library.replay_frame_payload(
            first.stem,
            2,
        )

    library.session_payload(second.stem)

    first.write_bytes(b"corrupted archive")

    with pytest.raises(DashboardError):
        library.session_payload(first.stem)

    assert library.cache_statistics()["frames"].entries == 0

    catalog = library.catalog_payload()

    assert len(catalog["sessions"]) == 1

    assert catalog["sessions"][0]["digest"] == second.stem

    assert any(row["digest"] == first.stem for row in catalog["rejected_artifacts"])


def test_catalog_metadata_is_isolated_from_callers(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    populate_archive(
        directory,
        count=1,
    )

    library = HistoricalRaceLibrary(directory)

    first = library.catalog_payload()

    first["sessions"][0]["event_name"] = "Modified by caller"

    first["sessions"][0]["counts"]["laps"] = 999999

    second = library.catalog_payload()

    assert second["sessions"][0]["event_name"] == "Test Grand Prix"

    assert second["sessions"][0]["counts"]["laps"] == 4


def test_deleted_nonresident_artifact_is_removed(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    paths = populate_archive(
        directory,
        count=3,
    )

    library = HistoricalRaceLibrary(
        directory,
        max_resident_datasets=1,
    )

    library.catalog_payload()

    removed = min(paths)

    removed.unlink()

    with pytest.raises(DashboardError):
        library.session_payload(removed.stem)

    stats = library.archive_statistics()

    assert stats.indexed_datasets == 2

    assert stats.resident_datasets == 1


def test_transient_validation_failure_is_retried(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "canonical"

    path = populate_archive(
        directory,
        count=1,
    )[0]

    library = HistoricalRaceLibrary(directory)

    temporary = CanonicalRaceStoreError("Unable to load canonical dataset.")

    temporary.__cause__ = OSError("Temporary filesystem failure.")

    with patch.object(
        CanonicalRaceStore,
        "load",
        side_effect=temporary,
    ):
        first = library.catalog_payload()

        assert first["sessions"] == []

        assert len(first["rejected_artifacts"]) == 1

    # No file modification is required for recovery.
    second = library.catalog_payload()

    assert len(second["sessions"]) == 1

    assert second["sessions"][0]["digest"] == path.stem

    assert second["rejected_artifacts"] == []


def test_invalid_digest_does_not_pollute_catalog(
    tmp_path: Path,
) -> None:
    library = HistoricalRaceLibrary(tmp_path / "canonical")

    with pytest.raises(DashboardError):
        library.session_payload("../../outside")

    stats = library.archive_statistics()

    assert stats.indexed_datasets == 0

    assert stats.rejected_artifacts == 0
