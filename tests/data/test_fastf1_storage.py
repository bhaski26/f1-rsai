from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier

import pytest
from filelock import Timeout

from f1_rsai.data.fastf1_storage import (
    FASTF1_TABLE_FILES,
    build_race_key,
    build_snapshot_name,
    calculate_sha256,
    create_race_lock,
    is_staging_directory,
)
from f1_rsai.data.ingestion.fastf1_recovery import (
    FastF1SnapshotRecovery,
)


@pytest.fixture
def race_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "2024_4_race"
    directory.mkdir()
    return directory


def test_race_key() -> None:
    assert build_race_key(2024, 4) == "2024_4_race"


@pytest.mark.parametrize(
    ("season", "round_number"),
    [
        (2017, 4),
        (2024, 0),
        (2024, -1),
        (True, 4),
        (2024, True),
    ],
)
def test_invalid_race_key(
    season: int,
    round_number: int,
) -> None:
    with pytest.raises(ValueError):
        build_race_key(season, round_number)


def test_snapshot_name() -> None:
    timestamp = datetime(
        2024,
        4,
        8,
        7,
        30,
        0,
        123456,
        tzinfo=UTC,
    )

    assert build_snapshot_name(timestamp) == "retrieved_20240408T073000123456Z"


def test_snapshot_name_normalizes_timezone() -> None:
    timestamp = datetime(
        2024,
        4,
        8,
        13,
        0,
        tzinfo=timezone(timedelta(hours=5, minutes=30)),
    )

    assert build_snapshot_name(timestamp) == "retrieved_20240408T073000000000Z"


def test_naive_snapshot_timestamp() -> None:
    timestamp = datetime(
        2024,
        4,
        8,
        tzinfo=UTC,
    ).replace(tzinfo=None)

    with pytest.raises(ValueError):
        build_snapshot_name(timestamp)


def test_table_inventory() -> None:
    assert set(FASTF1_TABLE_FILES) == {
        "laps",
        "weather",
        "race_control_messages",
        "results",
    }


def test_checksum(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_bytes(b"abc")

    assert calculate_sha256(path) == (
        "ba7816bf8f01cfea414140de5dae2223" "b00361a396177a9cb410ff61f20015ad"
    )


def test_staging_directory_detection(
    race_dir: Path,
) -> None:
    path = race_dir / (".retrieved_20240408T073000000000Z_abc123")
    path.mkdir()

    assert is_staging_directory(path)


@pytest.mark.parametrize(
    "name",
    [
        "retrieved_20240408T073000000000Z",
        ".snapshot.lock",
        ".retrieved_invalid",
        "unrelated",
        ".retrieved_20240408T073000000000Z",
    ],
)
def test_unrelated_directory_not_staging(
    race_dir: Path,
    name: str,
) -> None:
    path = race_dir / name
    path.mkdir()

    assert not is_staging_directory(path)


def test_staging_named_file_is_not_directory(
    race_dir: Path,
) -> None:
    path = race_dir / (".retrieved_20240408T073000000000Z_abc123")
    path.write_text("test", encoding="utf-8")

    assert not is_staging_directory(path)


def test_lock_excludes_second_writer(
    race_dir: Path,
) -> None:
    first_lock = create_race_lock(race_dir)
    second_lock = create_race_lock(race_dir)

    with first_lock, pytest.raises(Timeout):
        second_lock.acquire(timeout=0.1)


def test_lock_can_be_reacquired(
    race_dir: Path,
) -> None:
    with create_race_lock(race_dir):
        pass

    with create_race_lock(race_dir):
        pass


def test_lock_released_after_exception(
    race_dir: Path,
) -> None:
    with pytest.raises(RuntimeError), create_race_lock(race_dir):
        raise RuntimeError("Simulated writer failure")

    with create_race_lock(race_dir):
        pass


def test_concurrent_lock_serializes_updates(
    race_dir: Path,
) -> None:
    counter = race_dir / "counter.txt"
    counter.write_text("0", encoding="utf-8")

    barrier = Barrier(4)

    def update() -> None:
        barrier.wait(timeout=10)

        for _ in range(10):
            with create_race_lock(race_dir):
                value = int(counter.read_text(encoding="utf-8"))

                counter.write_text(
                    str(value + 1),
                    encoding="utf-8",
                )

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(update) for _ in range(4)]

        for future in futures:
            future.result(timeout=30)

    assert counter.read_text(encoding="utf-8") == "40"


def test_recovery_missing_race(
    tmp_path: Path,
) -> None:
    recovery = FastF1SnapshotRecovery(tmp_path)

    report = recovery.recover(2024, 4)

    assert report.abandoned_count == 0
    assert report.removed_count == 0
    assert report.dry_run is True


def test_recovery_dry_run(
    race_dir: Path,
) -> None:
    staging = race_dir / (".retrieved_20240408T073000000000Z_abc123")
    staging.mkdir()

    recovery = FastF1SnapshotRecovery(race_dir.parent)

    report = recovery.recover(2024, 4)

    assert report.abandoned_count == 1
    assert report.removed_count == 0
    assert staging.exists()


def test_recovery_removes_abandoned_directory(
    race_dir: Path,
) -> None:
    staging = race_dir / (".retrieved_20240408T073000000000Z_abc123")
    staging.mkdir()

    (staging / "partial.parquet").write_bytes(b"incomplete")

    recovery = FastF1SnapshotRecovery(race_dir.parent)

    report = recovery.recover(
        2024,
        4,
        dry_run=False,
    )

    assert report.abandoned_count == 1
    assert report.removed_count == 1
    assert not staging.exists()


def test_recovery_preserves_published_snapshots(
    race_dir: Path,
) -> None:
    published = race_dir / ("retrieved_20240408T073000000000Z")
    published.mkdir()

    unrelated = race_dir / "unrelated"
    unrelated.mkdir()

    recovery = FastF1SnapshotRecovery(race_dir.parent)

    report = recovery.recover(
        2024,
        4,
        dry_run=False,
    )

    assert report.removed_count == 0
    assert published.exists()
    assert unrelated.exists()


def test_recovery_is_idempotent(
    race_dir: Path,
) -> None:
    staging = race_dir / (".retrieved_20240408T073000000000Z_abc123")
    staging.mkdir()

    recovery = FastF1SnapshotRecovery(race_dir.parent)

    first = recovery.recover(
        2024,
        4,
        dry_run=False,
    )

    second = recovery.recover(
        2024,
        4,
        dry_run=False,
    )

    assert first.removed_count == 1
    assert second.removed_count == 0
