import sqlite3
from pathlib import Path

import pytest

from f1_rsai.data.fastf1_cache_cleanup import (
    HTTP_CACHE_FILENAME,
    FastF1CleanupError,
    build_cleanup_plan,
)
from f1_rsai.data.fastf1_cache_execution import (
    clear_http_database,
    execute_cleanup_plan,
)

SESSION_DIRECTORY = Path("2024/2024-04-07_Japanese_Grand_Prix/2024-04-07_Race")


def create_file(root, relative_path, content=b"12345"):
    path = root / relative_path

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_bytes(content)

    return path


def create_database(root):
    database = root / HTTP_CACHE_FILENAME

    connection = sqlite3.connect(database)

    try:
        connection.execute("CREATE TABLE responses " "(key TEXT PRIMARY KEY, value BLOB)")

        connection.execute("CREATE TABLE redirects " "(key TEXT PRIMARY KEY, value TEXT)")

        connection.executemany(
            "INSERT INTO responses VALUES (?, ?)",
            [
                ("response-1", b"first"),
                ("response-2", b"second"),
            ],
        )

        connection.execute(
            "INSERT INTO redirects VALUES (?, ?)",
            ("redirect-1", "response-1"),
        )

        connection.commit()

    finally:
        connection.close()

    return database


def count_records(database):
    connection = sqlite3.connect(database)

    try:
        responses = connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

        redirects = connection.execute("SELECT COUNT(*) FROM redirects").fetchone()[0]

        return responses, redirects

    finally:
        connection.close()


def test_empty_execution(tmp_path):
    plan = build_cleanup_plan(
        tmp_path,
        [],
    )

    result = execute_cleanup_plan(
        plan,
        timeout=1.0,
    )

    assert result.removed_paths == ()
    assert result.removed_bytes == 0
    assert not result.http_database_cleared
    assert result.http_records_removed == 0


def test_shallow_cleanup_removes_recognized_file(tmp_path):
    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [file],
    )

    result = execute_cleanup_plan(
        plan,
        timeout=1.0,
    )

    assert not file.exists()

    assert result.removed_paths == (file.relative_to(tmp_path),)

    assert result.removed_bytes == 5


def test_unknown_files_are_preserved(tmp_path):
    unknown = create_file(
        tmp_path,
        SESSION_DIRECTORY / "custom.ff1pkl",
        b"preserve",
    )

    known = create_file(
        tmp_path,
        SESSION_DIRECTORY / "weather_data.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [unknown, known],
    )

    execute_cleanup_plan(
        plan,
        timeout=1.0,
    )

    assert unknown.read_bytes() == b"preserve"
    assert not known.exists()


def test_ownership_marker_is_preserved(tmp_path):
    marker = create_file(
        tmp_path,
        ".f1-rsai-cache-owner",
        b"ownership",
    )

    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [marker, file],
    )

    execute_cleanup_plan(
        plan,
        timeout=1.0,
    )

    assert marker.read_bytes() == b"ownership"
    assert not file.exists()


def test_shallow_cleanup_preserves_database(tmp_path):
    database = create_database(tmp_path)

    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    original = database.read_bytes()

    plan = build_cleanup_plan(
        tmp_path,
        [database, file],
        deep=False,
    )

    result = execute_cleanup_plan(
        plan,
        timeout=1.0,
    )

    assert database.read_bytes() == original
    assert count_records(database) == (2, 1)
    assert not result.http_database_cleared
    assert not file.exists()


def test_http_database_clearing(tmp_path):
    database = create_database(tmp_path)

    removed = clear_http_database(
        database,
        timeout=1.0,
    )

    assert removed == 3
    assert database.exists()
    assert count_records(database) == (0, 0)


def test_deep_cleanup(tmp_path):
    database = create_database(tmp_path)

    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    unknown = create_file(
        tmp_path,
        "important.txt",
        b"preserve",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [database, file, unknown],
        deep=True,
    )

    result = execute_cleanup_plan(
        plan,
        timeout=1.0,
    )

    assert result.http_database_cleared
    assert result.http_records_removed == 3
    assert result.removed_bytes == 5

    assert database.exists()
    assert count_records(database) == (0, 0)
    assert not file.exists()
    assert unknown.read_bytes() == b"preserve"


def test_repeated_database_cleanup(tmp_path):
    database = create_database(tmp_path)

    first = clear_http_database(
        database,
        timeout=1.0,
    )

    second = clear_http_database(
        database,
        timeout=1.0,
    )

    assert first == 3
    assert second == 0


def test_unrecognized_database_schema(tmp_path):
    database = tmp_path / HTTP_CACHE_FILENAME

    connection = sqlite3.connect(database)

    try:
        connection.execute("CREATE TABLE important (value TEXT)")

        connection.execute("INSERT INTO important VALUES ('preserve')")

        connection.commit()

    finally:
        connection.close()

    original = database.read_bytes()

    with pytest.raises(
        FastF1CleanupError,
        match="Unrecognized HTTP cache database schema",
    ):
        clear_http_database(
            database,
            timeout=1.0,
        )

    assert database.read_bytes() == original


def test_unrecognized_table_columns(tmp_path):
    database = create_database(tmp_path)

    connection = sqlite3.connect(database)

    try:
        connection.execute("ALTER TABLE responses ADD COLUMN extra TEXT")

        connection.commit()

    finally:
        connection.close()

    with pytest.raises(
        FastF1CleanupError,
        match="Unrecognized HTTP cache table schema",
    ):
        clear_http_database(
            database,
            timeout=1.0,
        )

    assert count_records(database) == (2, 1)


def test_database_triggers_are_rejected(tmp_path):
    database = create_database(tmp_path)

    connection = sqlite3.connect(database)

    try:
        connection.execute(
            "CREATE TRIGGER unexpected_trigger "
            "AFTER DELETE ON responses "
            "BEGIN DELETE FROM redirects; END"
        )

        connection.commit()

    finally:
        connection.close()

    with pytest.raises(
        FastF1CleanupError,
        match="Unexpected HTTP cache database triggers",
    ):
        clear_http_database(
            database,
            timeout=1.0,
        )

    assert count_records(database) == (2, 1)


def test_locked_database_is_not_cleared(tmp_path):
    database = create_database(tmp_path)

    connection = sqlite3.connect(
        database,
        isolation_level=None,
    )

    try:
        connection.execute("BEGIN EXCLUSIVE")

        with pytest.raises(sqlite3.OperationalError):
            clear_http_database(
                database,
                timeout=0.1,
            )

    finally:
        connection.rollback()
        connection.close()

    assert count_records(database) == (2, 1)


def test_corrupted_database_is_preserved(tmp_path):
    database = create_file(
        tmp_path,
        HTTP_CACHE_FILENAME,
        b"not a database",
    )

    with pytest.raises(sqlite3.DatabaseError):
        clear_http_database(
            database,
            timeout=1.0,
        )

    assert database.read_bytes() == b"not a database"


def test_database_failure_prevents_file_deletion(tmp_path):
    database = create_file(
        tmp_path,
        HTTP_CACHE_FILENAME,
        b"invalid database",
    )

    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [database, file],
        deep=True,
    )

    with pytest.raises(sqlite3.DatabaseError):
        execute_cleanup_plan(
            plan,
            timeout=1.0,
        )

    assert file.exists()
    assert database.exists()


def test_orphaned_sidecar_is_rejected(tmp_path):
    sidecar = create_file(
        tmp_path,
        "fastf1_http_cache.sqlite-wal",
    )

    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [sidecar, file],
        deep=True,
    )

    with pytest.raises(
        FastF1CleanupError,
        match="sidecars exist without a database",
    ):
        execute_cleanup_plan(
            plan,
            timeout=1.0,
        )

    assert sidecar.exists()
    assert file.exists()


def test_changed_candidate_prevents_all_deletion(tmp_path):
    first = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    second = create_file(
        tmp_path,
        SESSION_DIRECTORY / "weather_data.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [first, second],
    )

    second.write_bytes(b"changed")

    with pytest.raises(
        FastF1CleanupError,
        match="changed after planning",
    ):
        execute_cleanup_plan(
            plan,
            timeout=1.0,
        )

    assert first.exists()
    assert second.read_bytes() == b"changed"


@pytest.mark.parametrize(
    "failure",
    [
        OSError("Simulated deletion failure"),
        KeyboardInterrupt(),
    ],
)
def test_interrupted_cleanup_can_be_replanned(
    tmp_path,
    monkeypatch,
    failure,
):
    first = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    second = create_file(
        tmp_path,
        SESSION_DIRECTORY / "weather_data.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [first, second],
    )

    original_unlink = Path.unlink

    def interrupted_unlink(path, *args, **kwargs):
        if path == second:
            raise failure

        return original_unlink(
            path,
            *args,
            **kwargs,
        )

    with monkeypatch.context() as patch:
        patch.setattr(
            Path,
            "unlink",
            interrupted_unlink,
        )

        with pytest.raises(type(failure)):
            execute_cleanup_plan(
                plan,
                timeout=1.0,
            )

    assert not first.exists()
    assert second.exists()

    recovery_plan = build_cleanup_plan(
        tmp_path,
        [second],
    )

    result = execute_cleanup_plan(
        recovery_plan,
        timeout=1.0,
    )

    assert not second.exists()
    assert result.removed_bytes == 5


def test_repeated_file_cleanup(tmp_path):
    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    first_plan = build_cleanup_plan(
        tmp_path,
        [file],
    )

    first = execute_cleanup_plan(
        first_plan,
        timeout=1.0,
    )

    second_plan = build_cleanup_plan(
        tmp_path,
        [],
    )

    second = execute_cleanup_plan(
        second_plan,
        timeout=1.0,
    )

    assert first.removed_bytes == 5
    assert second.removed_bytes == 0
    assert second.removed_paths == ()
