import math
import os
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_cache_cleanup import (
    FastF1CleanupError,
)
from f1_rsai.data.fastf1_cache_execution import (
    MAX_SQLITE_TIMEOUT_SECONDS,
    SQLITE_CLOSE_FAILURE_NOTE,
    SQLITE_ROLLBACK_FAILURE_NOTE,
    SQLITE_SIDECAR_SUFFIXES,
    clear_http_database,
)
from f1_rsai.data.fastf1_config import (
    MAX_LOCK_TIMEOUT_SECONDS,
    MAX_RETRY_DELAY_SECONDS,
    FastF1AcquisitionConfig,
    FastF1ConfigurationError,
    FastF1RetryConfig,
)
from f1_rsai.data.filesystem_safety import (
    FilesystemSafetyError,
)


@pytest.mark.parametrize(
    "timeout",
    [
        math.inf,
        -math.inf,
        math.nan,
        0,
        -1,
        1e300,
        10**400,
        MAX_LOCK_TIMEOUT_SECONDS + 1,
    ],
)
def test_invalid_lock_timeout(tmp_path, timeout):
    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            lock_timeout_seconds=timeout,
        )


def test_maximum_lock_timeout_accepted(tmp_path):
    config = FastF1AcquisitionConfig(
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
        lock_timeout_seconds=MAX_LOCK_TIMEOUT_SECONDS,
    )

    assert config.lock_timeout_seconds == MAX_LOCK_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    "delay",
    [
        MAX_RETRY_DELAY_SECONDS + 1,
        1e300,
        math.inf,
        math.nan,
        10**400,
    ],
)
def test_invalid_maximum_retry_delay(delay):
    with pytest.raises(FastF1ConfigurationError):
        FastF1RetryConfig(
            maximum_delay_seconds=delay,
        )


def test_maximum_retry_delay_accepted():
    config = FastF1RetryConfig(
        initial_delay_seconds=MAX_RETRY_DELAY_SECONDS,
        maximum_delay_seconds=MAX_RETRY_DELAY_SECONDS,
    )

    assert config.delay_after_failure(1) == MAX_RETRY_DELAY_SECONDS


def test_extreme_backoff_remains_bounded():
    config = FastF1RetryConfig(
        max_attempts=10,
        initial_delay_seconds=1.0,
        backoff_multiplier=1e300,
        maximum_delay_seconds=MAX_RETRY_DELAY_SECONDS,
    )

    assert config.delay_after_failure(1) == 1.0

    for attempt in range(2, 10):
        assert config.delay_after_failure(attempt) == MAX_RETRY_DELAY_SECONDS


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "fastf1_http_cache.sqlite"

    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE responses " "(key TEXT PRIMARY KEY, value BLOB)")

        connection.execute("CREATE TABLE redirects " "(key TEXT PRIMARY KEY, value TEXT)")

        connection.execute(
            "INSERT INTO responses VALUES (?, ?)",
            ("response", b"test"),
        )

        connection.execute(
            "INSERT INTO redirects VALUES (?, ?)",
            ("redirect", "response"),
        )

        connection.commit()

    return path


@pytest.mark.parametrize(
    "timeout",
    [
        True,
        False,
        None,
        "1",
        0,
        -1,
        math.inf,
        -math.inf,
        math.nan,
        1e300,
        10**400,
        MAX_SQLITE_TIMEOUT_SECONDS + 1,
    ],
)
def test_invalid_sqlite_timeout(
    database,
    timeout,
):
    before = database.read_bytes()

    with pytest.raises(FastF1CleanupError):
        clear_http_database(
            database,
            timeout=timeout,
        )

    assert database.read_bytes() == before


def test_maximum_sqlite_timeout_accepted(database):
    assert (
        clear_http_database(
            database,
            timeout=MAX_SQLITE_TIMEOUT_SECONDS,
        )
        == 2
    )


@pytest.mark.parametrize(
    "suffix",
    SQLITE_SIDECAR_SUFFIXES,
)
def test_directory_sidecar_rejected(
    database,
    suffix,
):
    sidecar = database.with_name(database.name + suffix)

    sidecar.mkdir()

    before = database.read_bytes()

    with pytest.raises(FilesystemSafetyError):
        clear_http_database(
            database,
            timeout=1.0,
        )

    assert database.read_bytes() == before
    assert sidecar.is_dir()


@pytest.mark.parametrize(
    "suffix",
    SQLITE_SIDECAR_SUFFIXES,
)
def test_hardlinked_sidecar_rejected(
    database,
    tmp_path,
    suffix,
):
    target = tmp_path / "protected.txt"

    target.write_bytes(b"protected-content")

    sidecar = database.with_name(database.name + suffix)

    os.link(target, sidecar)

    before = database.read_bytes()

    with pytest.raises(FilesystemSafetyError):
        clear_http_database(
            database,
            timeout=1.0,
        )

    assert database.read_bytes() == before
    assert target.read_bytes() == b"protected-content"


def test_real_wal_database_cleanup(database):
    with closing(sqlite3.connect(database)) as connection:
        mode = connection.execute("PRAGMA journal_mode = WAL").fetchone()

        assert mode[0] == "wal"

        connection.execute(
            "INSERT INTO responses VALUES (?, ?)",
            ("second-response", b"second"),
        )

        connection.commit()

        assert (
            clear_http_database(
                database,
                timeout=1.0,
            )
            == 3
        )

        assert connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 0

        assert connection.execute("SELECT COUNT(*) FROM redirects").fetchone()[0] == 0

        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


@pytest.mark.parametrize(
    "primary_type",
    [
        RuntimeError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
@pytest.mark.parametrize(
    "cleanup_type",
    [
        RuntimeError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_sqlite_cleanup_preserves_primary_error(
    database,
    monkeypatch,
    primary_type,
    cleanup_type,
):
    original = primary_type("Primary failure")

    connection = Mock()

    connection.execute.side_effect = original
    connection.in_transaction = True

    connection.rollback.side_effect = cleanup_type("Rollback failed")

    connection.close.side_effect = cleanup_type("Closure failed")

    monkeypatch.setattr(
        "sqlite3.connect",
        Mock(return_value=connection),
    )

    with pytest.raises(primary_type) as exc_info:
        clear_http_database(
            database,
            timeout=1.0,
        )

    assert exc_info.value is original

    assert SQLITE_ROLLBACK_FAILURE_NOTE in original.__notes__

    assert SQLITE_CLOSE_FAILURE_NOTE in original.__notes__

    connection.rollback.assert_called_once_with()
    connection.close.assert_called_once_with()


def test_sqlite_closes_after_rollback_failure(
    database,
    monkeypatch,
):
    original = RuntimeError("Primary failure")

    connection = Mock()

    connection.execute.side_effect = original
    connection.in_transaction = True

    connection.rollback.side_effect = RuntimeError("Rollback failed")

    monkeypatch.setattr(
        "sqlite3.connect",
        Mock(return_value=connection),
    )

    with pytest.raises(RuntimeError) as exc_info:
        clear_http_database(
            database,
            timeout=1.0,
        )

    assert exc_info.value is original

    connection.close.assert_called_once_with()
