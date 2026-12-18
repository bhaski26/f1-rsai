import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from requests_cache.backends.sqlite import SQLiteCache

from f1_rsai.data.fastf1_cache import (
    CACHE_OWNERSHIP_CONTENT,
    FastF1CacheError,
    FastF1CacheManager,
)
from f1_rsai.data.fastf1_cache_cleanup import (
    HTTP_CACHE_FILENAME,
)
from f1_rsai.data.fastf1_config import (
    FastF1AcquisitionConfig,
)

SESSION_DIRECTORY = Path("2024/2024-04-07_Japanese_Grand_Prix/2024-04-07_Race")


@pytest.fixture
def manager(tmp_path):
    return FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )


def configure_cache(manager):
    with manager.provider_context():
        pass


def create_parsed_cache(
    manager,
    filename="driver_info.ff1pkl",
    content=b"parsed-cache-data",
):
    path = manager.cache_dir / SESSION_DIRECTORY / filename

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_bytes(content)

    return path


def database_path(manager):
    return manager.cache_dir / HTTP_CACHE_FILENAME


def populate_database(database):
    with closing(sqlite3.connect(database)) as connection:
        connection.executemany(
            "INSERT INTO responses " "(key, value, expires) VALUES (?, ?, ?)",
            [
                ("response-1", b"first", None),
                ("response-2", b"second", None),
            ],
        )

        connection.execute(
            "INSERT INTO redirects " "(key, value, expires) VALUES (?, ?, ?)",
            ("redirect-1", b"response-1", None),
        )

        connection.commit()


def count_records(database):
    with closing(sqlite3.connect(database)) as connection:
        responses = connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

        redirects = connection.execute("SELECT COUNT(*) FROM redirects").fetchone()[0]

        return responses, redirects


def assert_database_integrity(database):
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


def test_real_provider_creates_owned_cache(manager):
    configure_cache(manager)

    assert manager.cache_dir.is_dir()

    assert manager.ownership_path.read_bytes() == CACHE_OWNERSHIP_CONTENT

    assert database_path(manager).is_file()

    assert_database_integrity(database_path(manager))


def test_real_provider_cache_inspection(manager):
    configure_cache(manager)

    database = database_path(manager)

    info = manager.inspect()

    assert info.exists
    assert info.file_count >= 1
    assert info.size_bytes >= database.stat().st_size


def test_real_provider_dry_run(manager):
    configure_cache(manager)

    database = database_path(manager)

    populate_database(database)

    parsed = create_parsed_cache(manager)

    original = database.read_bytes()

    report = manager.clear(deep=True)

    assert report.dry_run
    assert report.ownership_verified
    assert report.http_database_planned
    assert not report.http_database_cleared

    assert report.planned_removed_files == 1

    assert report.planned_reclaimed_bytes == parsed.stat().st_size

    assert report.removed_files == 0
    assert report.before == report.after

    assert parsed.exists()
    assert database.read_bytes() == original
    assert count_records(database) == (2, 1)


def test_real_provider_shallow_cleanup(manager):
    configure_cache(manager)

    database = database_path(manager)

    populate_database(database)

    parsed = create_parsed_cache(manager)

    original = database.read_bytes()

    report = manager.clear(
        dry_run=False,
        confirm=True,
    )

    assert report.removed_files == 1
    assert not report.http_database_cleared

    assert not parsed.exists()
    assert database.read_bytes() == original
    assert count_records(database) == (2, 1)

    assert_database_integrity(database)


def test_real_provider_deep_cleanup(manager):
    configure_cache(manager)

    database = database_path(manager)

    populate_database(database)

    parsed = create_parsed_cache(manager)

    report = manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    assert report.removed_files == 1
    assert report.http_database_cleared
    assert report.http_records_removed == 3

    assert not parsed.exists()
    assert database.exists()
    assert count_records(database) == (0, 0)

    assert_database_integrity(database)


def test_real_provider_repeated_cleanup(manager):
    configure_cache(manager)

    database = database_path(manager)

    populate_database(database)

    create_parsed_cache(manager)

    first = manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    second = manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    assert first.removed_files == 1
    assert first.http_records_removed == 3

    assert second.removed_files == 0
    assert second.http_records_removed == 0

    assert_database_integrity(database)


def test_real_provider_reconfiguration_after_cleanup(manager):
    configure_cache(manager)

    database = database_path(manager)

    populate_database(database)

    manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    configure_cache(manager)

    assert database.exists()
    assert count_records(database) == (0, 0)

    populate_database(database)

    assert count_records(database) == (2, 1)

    assert_database_integrity(database)


def test_real_provider_preserves_unrelated_files(manager):
    configure_cache(manager)

    database = database_path(manager)

    populate_database(database)

    parsed = create_parsed_cache(manager)

    unknown = create_parsed_cache(
        manager,
        filename="custom.ff1pkl",
        content=b"preserve custom cache",
    )

    unrelated = manager.cache_dir / "important.txt"

    unrelated.write_bytes(b"preserve important data")

    report = manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    assert report.removed_files == 1

    assert not parsed.exists()

    assert unknown.read_bytes() == b"preserve custom cache"

    assert unrelated.read_bytes() == b"preserve important data"

    assert manager.ownership_path.exists()


def test_real_provider_preserves_marker_identity(manager):
    configure_cache(manager)

    original = manager.ownership_path.stat()

    create_parsed_cache(manager)

    manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    current = manager.ownership_path.stat()

    assert current.st_ino == original.st_ino
    assert current.st_mtime_ns == original.st_mtime_ns

    assert manager.ownership_path.read_bytes() == CACHE_OWNERSHIP_CONTENT


def test_real_provider_controlled_force_renew(manager):
    configure_cache(manager)

    database = database_path(manager)

    populate_database(database)

    parsed = create_parsed_cache(manager)

    unrelated = manager.cache_dir / "important.txt"

    unrelated.write_bytes(b"preserve")

    renewal = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=manager.cache_dir,
            raw_dir=manager.config.raw_dir,
            force_renew=True,
        )
    )

    with renewal.provider_context():
        assert not parsed.exists()
        assert count_records(database) == (0, 0)

    assert unrelated.read_bytes() == b"preserve"

    assert_database_integrity(database)


def test_real_provider_unowned_cache_protection(manager):
    manager.cache_dir.mkdir()

    database = database_path(manager)

    cache = SQLiteCache(
        db_path=str(database),
    )

    cache.close()

    populate_database(database)

    parsed = create_parsed_cache(manager)

    with pytest.raises(
        FastF1CacheError,
        match="ownership",
    ):
        manager.clear(
            deep=True,
            dry_run=False,
            confirm=True,
        )

    assert parsed.exists()
    assert count_records(database) == (2, 1)

    assert not manager.ownership_path.exists()


def test_real_provider_unowned_force_renew_protection(manager):
    manager.cache_dir.mkdir()

    database = database_path(manager)

    cache = SQLiteCache(
        db_path=str(database),
    )

    cache.close()

    populate_database(database)

    parsed = create_parsed_cache(manager)

    renewal = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=manager.cache_dir,
            raw_dir=manager.config.raw_dir,
            force_renew=True,
        )
    )

    with (
        pytest.raises(
            FastF1CacheError,
            match="ownership",
        ),
        renewal.provider_context(),
    ):
        pytest.fail("Unowned renewal must be blocked.")

    assert parsed.exists()
    assert count_records(database) == (2, 1)


def test_real_provider_database_remains_usable(manager):
    configure_cache(manager)

    database = database_path(manager)

    populate_database(database)

    manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    cache = SQLiteCache(
        db_path=str(database),
    )

    try:
        assert len(cache.responses) == 0
        assert len(cache.redirects) == 0

    finally:
        cache.close()

    assert_database_integrity(database)
