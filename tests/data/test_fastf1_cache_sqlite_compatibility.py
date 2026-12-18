import sqlite3
from contextlib import closing

import pytest
from requests_cache.backends.sqlite import SQLiteCache

from f1_rsai.data.fastf1_cache_cleanup import (
    HTTP_CACHE_FILENAME,
    FastF1CleanupError,
    build_cleanup_plan,
)
from f1_rsai.data.fastf1_cache_execution import (
    clear_http_database,
    execute_cleanup_plan,
)


@pytest.fixture
def real_database(tmp_path):
    database = tmp_path / HTTP_CACHE_FILENAME

    cache = SQLiteCache(
        db_path=str(database),
    )

    cache.close()

    with closing(sqlite3.connect(database)) as connection:
        connection.executemany(
            "INSERT INTO responses " "(key, value, expires) VALUES (?, ?, ?)",
            [
                ("response-1", b"first", None),
                ("response-2", b"second", 2000000000),
            ],
        )

        connection.execute(
            "INSERT INTO redirects " "(key, value, expires) VALUES (?, ?, ?)",
            ("redirect-1", b"response-1", None),
        )

        connection.commit()

    return database


def read_schema(database):
    with closing(sqlite3.connect(database)) as connection:
        return connection.execute(
            "SELECT type, name, sql " "FROM sqlite_master " "ORDER BY type, name"
        ).fetchall()


def count_records(database):
    with closing(sqlite3.connect(database)) as connection:
        responses = connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

        redirects = connection.execute("SELECT COUNT(*) FROM redirects").fetchone()[0]

        return responses, redirects


def test_real_database_schema_supported(real_database):
    assert count_records(real_database) == (2, 1)

    removed = clear_http_database(
        real_database,
        timeout=1.0,
    )

    assert removed == 3
    assert count_records(real_database) == (0, 0)


def test_real_database_schema_preserved(real_database):
    original_schema = read_schema(real_database)

    clear_http_database(
        real_database,
        timeout=1.0,
    )

    assert read_schema(real_database) == original_schema


def test_real_database_remains_available(real_database):
    clear_http_database(
        real_database,
        timeout=1.0,
    )

    assert real_database.is_file()

    cache = SQLiteCache(
        db_path=str(real_database),
    )

    try:
        assert len(cache.responses) == 0
        assert len(cache.redirects) == 0

    finally:
        cache.close()


def test_real_database_integrity_after_cleanup(real_database):
    clear_http_database(
        real_database,
        timeout=1.0,
    )

    with closing(sqlite3.connect(real_database)) as connection:
        result = connection.execute("PRAGMA integrity_check").fetchall()

    assert result == [("ok",)]


def test_real_database_repeated_cleanup(real_database):
    first = clear_http_database(
        real_database,
        timeout=1.0,
    )

    second = clear_http_database(
        real_database,
        timeout=1.0,
    )

    assert first == 3
    assert second == 0


def test_real_database_deep_cleanup_plan(
    tmp_path,
    real_database,
):
    plan = build_cleanup_plan(
        tmp_path,
        [real_database],
        deep=True,
    )

    result = execute_cleanup_plan(
        plan,
        timeout=1.0,
    )

    assert result.http_database_cleared
    assert result.http_records_removed == 3
    assert result.removed_paths == ()
    assert result.removed_bytes == 0
    assert real_database.exists()


def test_real_database_shallow_cleanup_plan(
    tmp_path,
    real_database,
):
    original = real_database.read_bytes()

    plan = build_cleanup_plan(
        tmp_path,
        [real_database],
        deep=False,
    )

    result = execute_cleanup_plan(
        plan,
        timeout=1.0,
    )

    assert not result.http_database_cleared
    assert result.http_records_removed == 0
    assert real_database.read_bytes() == original


@pytest.mark.parametrize(
    ("definition", "message"),
    [
        (
            "key TEXT, value BLOB",
            "Invalid HTTP cache primary key",
        ),
        (
            "key INTEGER PRIMARY KEY, value BLOB",
            "Invalid HTTP cache primary key",
        ),
        (
            "key TEXT PRIMARY KEY, value INTEGER",
            "Invalid HTTP cache value column",
        ),
        (
            "key TEXT PRIMARY KEY, value BLOB, expires TEXT",
            "Invalid HTTP cache expiration column",
        ),
        (
            "key TEXT PRIMARY KEY, value BLOB, extra TEXT",
            "Unrecognized HTTP cache table schema",
        ),
    ],
)
def test_invalid_database_column_definitions(
    tmp_path,
    definition,
    message,
):
    database = tmp_path / HTTP_CACHE_FILENAME

    with closing(sqlite3.connect(database)) as connection:
        connection.execute(f"CREATE TABLE responses ({definition})")

        connection.execute("CREATE TABLE redirects " "(key TEXT PRIMARY KEY, value BLOB)")

        connection.commit()

    original = database.read_bytes()

    with pytest.raises(
        FastF1CleanupError,
        match=message,
    ):
        clear_http_database(
            database,
            timeout=1.0,
        )

    assert database.read_bytes() == original


def test_unexpected_database_view_rejected(real_database):
    with closing(sqlite3.connect(real_database)) as connection:
        connection.execute("CREATE VIEW unexpected_view " "AS SELECT key FROM responses")

        connection.commit()

    with pytest.raises(
        FastF1CleanupError,
        match="Unexpected HTTP cache database object",
    ):
        clear_http_database(
            real_database,
            timeout=1.0,
        )

    assert count_records(real_database) == (2, 1)


def test_unexpected_foreign_keys_rejected(tmp_path):
    database = tmp_path / HTTP_CACHE_FILENAME

    with closing(sqlite3.connect(database)) as connection:
        connection.execute("CREATE TABLE responses " "(key TEXT PRIMARY KEY, value BLOB)")

        connection.execute(
            "CREATE TABLE redirects "
            "(key TEXT PRIMARY KEY, value BLOB, "
            "FOREIGN KEY(key) REFERENCES responses(key))"
        )

        connection.commit()

    with pytest.raises(
        FastF1CleanupError,
        match="Unexpected HTTP cache foreign keys",
    ):
        clear_http_database(
            database,
            timeout=1.0,
        )
