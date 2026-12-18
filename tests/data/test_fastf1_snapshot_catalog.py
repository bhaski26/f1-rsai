from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from f1_rsai.data.fastf1_snapshot_catalog import (
    SNAPSHOT_TIMESTAMP_FORMAT,
    FastF1SnapshotCatalog,
    FastF1SnapshotCatalogError,
    SnapshotSelection,
    SnapshotSelectionMode,
    normalize_timestamp,
)

BASE_TIME = datetime(2026, 12, 15, 10, 30, 0, 123456, tzinfo=UTC)


@pytest.fixture
def catalog(tmp_path):
    return FastF1SnapshotCatalog(tmp_path / "raw")


def create_snapshot(
    catalog,
    timestamp,
    season=2024,
    round_number=4,
):
    name = "retrieved_" + timestamp.astimezone(UTC).strftime(SNAPSHOT_TIMESTAMP_FORMAT)

    directory = (
        catalog.race_directory(
            season,
            round_number,
        )
        / name
    )

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    (directory / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    return directory


@pytest.fixture
def populated_catalog(catalog):
    timestamps = [
        BASE_TIME,
        BASE_TIME + timedelta(hours=1),
        BASE_TIME + timedelta(hours=2),
    ]

    for timestamp in reversed(timestamps):
        create_snapshot(catalog, timestamp)

    return catalog, timestamps


def test_missing_catalog_returns_empty(catalog):
    assert catalog.discover(2024, 4) == ()

    assert not catalog.raw_dir.exists()


def test_missing_race_returns_empty(catalog):
    create_snapshot(catalog, BASE_TIME)

    assert catalog.discover(2024, 5) == ()


def test_discovery_is_chronological(populated_catalog):
    catalog, timestamps = populated_catalog

    references = catalog.discover(2024, 4)

    assert [reference.retrieved_at for reference in references] == timestamps


def test_discovery_returns_immutable_tuple(
    populated_catalog,
):
    catalog, _ = populated_catalog

    assert isinstance(
        catalog.discover(2024, 4),
        tuple,
    )


def test_reference_identity(catalog):
    directory = create_snapshot(
        catalog,
        BASE_TIME,
    )

    reference = catalog.select(2024, 4)

    assert reference.season == 2024
    assert reference.round_number == 4
    assert reference.race_key == "2024_4_race"
    assert reference.directory == directory
    assert reference.snapshot_name == directory.name

    assert reference.manifest_path == directory / "manifest.json"


def test_latest_selection(populated_catalog):
    catalog, timestamps = populated_catalog

    selected = catalog.select(2024, 4)

    assert selected.retrieved_at == timestamps[-1]


def test_explicit_latest_selection(populated_catalog):
    catalog, timestamps = populated_catalog

    selected = catalog.select(
        2024,
        4,
        SnapshotSelection(
            mode=SnapshotSelectionMode.LATEST,
        ),
    )

    assert selected.retrieved_at == timestamps[-1]


@pytest.mark.parametrize("index", [0, 1, 2])
def test_exact_selection(populated_catalog, index):
    catalog, timestamps = populated_catalog

    selected = catalog.select(
        2024,
        4,
        SnapshotSelection(
            mode=SnapshotSelectionMode.EXACT,
            timestamp=timestamps[index],
        ),
    )

    assert selected.retrieved_at == timestamps[index]


def test_exact_selection_requires_exact_microsecond(
    populated_catalog,
):
    catalog, timestamps = populated_catalog

    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.select(
            2024,
            4,
            SnapshotSelection(
                mode=SnapshotSelectionMode.EXACT,
                timestamp=(timestamps[0] + timedelta(microseconds=1)),
            ),
        )


@pytest.mark.parametrize("index", [0, 1, 2])
def test_as_of_includes_exact_cutoff(
    populated_catalog,
    index,
):
    catalog, timestamps = populated_catalog

    selected = catalog.select(
        2024,
        4,
        SnapshotSelection(
            mode=SnapshotSelectionMode.AS_OF,
            timestamp=timestamps[index],
        ),
    )

    assert selected.retrieved_at == timestamps[index]


def test_as_of_between_snapshots(populated_catalog):
    catalog, timestamps = populated_catalog

    selected = catalog.select(
        2024,
        4,
        SnapshotSelection(
            mode=SnapshotSelectionMode.AS_OF,
            timestamp=(timestamps[1] + timedelta(minutes=30)),
        ),
    )

    assert selected.retrieved_at == timestamps[1]


def test_as_of_before_first_snapshot(
    populated_catalog,
):
    catalog, timestamps = populated_catalog

    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.select(
            2024,
            4,
            SnapshotSelection(
                mode=SnapshotSelectionMode.AS_OF,
                timestamp=(timestamps[0] - timedelta(microseconds=1)),
            ),
        )


def test_as_of_after_latest_snapshot(
    populated_catalog,
):
    catalog, timestamps = populated_catalog

    selected = catalog.select(
        2024,
        4,
        SnapshotSelection(
            mode=SnapshotSelectionMode.AS_OF,
            timestamp=(timestamps[-1] + timedelta(days=1)),
        ),
    )

    assert selected.retrieved_at == timestamps[-1]


def test_timezone_equivalence(populated_catalog):
    catalog, timestamps = populated_catalog

    india = timezone(timedelta(hours=5, minutes=30))

    selected = catalog.select(
        2024,
        4,
        SnapshotSelection(
            mode=SnapshotSelectionMode.EXACT,
            timestamp=timestamps[1].astimezone(india),
        ),
    )

    assert selected.retrieved_at == timestamps[1]


@pytest.mark.parametrize(
    "mode",
    [
        SnapshotSelectionMode.EXACT,
        SnapshotSelectionMode.AS_OF,
    ],
)
def test_timestamp_required(mode):
    with pytest.raises(FastF1SnapshotCatalogError):
        SnapshotSelection(mode=mode)


def test_latest_rejects_timestamp():
    with pytest.raises(FastF1SnapshotCatalogError):
        SnapshotSelection(timestamp=BASE_TIME)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        123,
        "2026-12-15",
        datetime(2026, 12, 15),  # noqa: DTZ001
    ],
)
def test_invalid_timestamp(value):
    with pytest.raises(FastF1SnapshotCatalogError):
        normalize_timestamp(value)


@pytest.mark.parametrize(
    "mode",
    [
        None,
        True,
        "latest",
        "unknown",
        1,
    ],
)
def test_invalid_selection_mode(mode):
    with pytest.raises(FastF1SnapshotCatalogError):
        SnapshotSelection(mode=mode)


@pytest.mark.parametrize(
    "season",
    [
        2017,
        0,
        -1,
        10000,
        True,
        "2024",
        2024.0,
    ],
)
def test_invalid_season(catalog, season):
    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.discover(season, 4)


@pytest.mark.parametrize(
    "round_number",
    [
        0,
        -1,
        True,
        "4",
        4.0,
    ],
)
def test_invalid_round(catalog, round_number):
    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.discover(2024, round_number)


def test_missing_snapshot_selection(catalog):
    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.select(2024, 4)


def test_invalid_selection_object(catalog):
    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.select(
            2024,
            4,
            selection="latest",
        )


def test_races_are_independent(catalog):
    first = create_snapshot(
        catalog,
        BASE_TIME,
        season=2024,
        round_number=4,
    )

    create_snapshot(
        catalog,
        BASE_TIME + timedelta(days=1),
        season=2024,
        round_number=5,
    )

    create_snapshot(
        catalog,
        BASE_TIME + timedelta(days=2),
        season=2025,
        round_number=4,
    )

    assert catalog.select(2024, 4).directory == first


def test_unpublished_entries_are_ignored(catalog):
    create_snapshot(catalog, BASE_TIME)

    race_dir = catalog.race_directory(2024, 4)

    (race_dir / ".snapshot.lock").touch()

    (race_dir / ".staging-example").mkdir()

    (race_dir / "notes.txt").touch()

    (race_dir / "unrelated-directory").mkdir()

    assert len(catalog.discover(2024, 4)) == 1


def test_invalid_calendar_timestamp(catalog):
    race_dir = catalog.race_directory(2024, 4)

    invalid = race_dir / "retrieved_20260230T103000123456Z"

    invalid.mkdir(parents=True)

    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.discover(2024, 4)


def test_published_snapshot_must_be_directory(catalog):
    race_dir = catalog.race_directory(2024, 4)

    race_dir.mkdir(parents=True)

    name = "retrieved_" + BASE_TIME.strftime(SNAPSHOT_TIMESTAMP_FORMAT)

    (race_dir / name).touch()

    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.discover(2024, 4)


def test_missing_manifest_rejected(catalog):
    directory = create_snapshot(
        catalog,
        BASE_TIME,
    )

    (directory / "manifest.json").unlink()

    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.discover(2024, 4)


def test_manifest_directory_rejected(catalog):
    directory = create_snapshot(
        catalog,
        BASE_TIME,
    )

    manifest = directory / "manifest.json"

    manifest.unlink()
    manifest.mkdir()

    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.discover(2024, 4)


def test_corrupt_latest_does_not_silently_fallback(
    catalog,
):
    create_snapshot(catalog, BASE_TIME)

    latest = create_snapshot(
        catalog,
        BASE_TIME + timedelta(hours=1),
    )

    (latest / "manifest.json").unlink()

    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.select(2024, 4)


def test_catalog_does_not_modify_files(catalog):
    directory = create_snapshot(
        catalog,
        BASE_TIME,
    )

    manifest = directory / "manifest.json"

    before = manifest.read_bytes()
    modified = manifest.stat().st_mtime_ns

    for _ in range(3):
        catalog.discover(2024, 4)
        catalog.select(2024, 4)

    assert manifest.read_bytes() == before
    assert manifest.stat().st_mtime_ns == modified


def test_catalog_accepts_string_path(tmp_path):
    catalog = FastF1SnapshotCatalog(str(tmp_path / "raw"))

    assert isinstance(catalog.raw_dir, Path)


def test_race_directory_cannot_be_file(catalog):
    race_dir = catalog.race_directory(2024, 4)

    race_dir.parent.mkdir(parents=True)

    race_dir.touch()

    with pytest.raises(FastF1SnapshotCatalogError):
        catalog.discover(2024, 4)


def test_as_of_selection_stable_after_new_snapshot(
    catalog,
):
    create_snapshot(catalog, BASE_TIME)

    policy = SnapshotSelection(
        mode=SnapshotSelectionMode.AS_OF,
        timestamp=BASE_TIME,
    )

    before = catalog.select(
        2024,
        4,
        policy,
    )

    create_snapshot(
        catalog,
        BASE_TIME + timedelta(days=1),
    )

    after = catalog.select(
        2024,
        4,
        policy,
    )

    assert before == after


def test_latest_selection_updates_after_publication(
    catalog,
):
    create_snapshot(catalog, BASE_TIME)

    before = catalog.select(2024, 4)

    create_snapshot(
        catalog,
        BASE_TIME + timedelta(days=1),
    )

    after = catalog.select(2024, 4)

    assert after.retrieved_at > before.retrieved_at
