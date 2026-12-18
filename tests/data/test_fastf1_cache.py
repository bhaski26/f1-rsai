import sqlite3
from contextlib import closing
from pathlib import Path
from threading import TIMEOUT_MAX
from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_cache import (
    CACHE_OWNERSHIP_CONTENT,
    FastF1CacheError,
    FastF1CacheManager,
)
from f1_rsai.data.fastf1_cache_cleanup import (
    HTTP_CACHE_FILENAME,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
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


@pytest.fixture
def provider(monkeypatch):
    calls = Mock()

    monkeypatch.setattr(
        "fastf1.Cache.configure",
        calls.configure,
    )

    monkeypatch.setattr(
        "fastf1.Cache.set_enabled",
        calls.set_enabled,
    )

    monkeypatch.setattr(
        "fastf1.Cache.offline_mode",
        calls.offline_mode,
    )

    monkeypatch.setattr(
        "fastf1.Cache.clear_cache",
        calls.clear_cache,
    )

    return calls


@pytest.fixture
def owned_cache(manager, provider):
    with manager.provider_context():
        pass

    provider.reset_mock()

    return manager


def create_file(
    manager,
    relative_path,
    content=b"12345",
):
    path = manager.cache_dir / relative_path

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_bytes(content)

    return path


def create_parsed_cache(
    manager,
    filename="driver_info.ff1pkl",
    content=b"12345",
):
    return create_file(
        manager,
        SESSION_DIRECTORY / filename,
        content,
    )


def create_http_database(manager):
    manager.cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    database = manager.cache_dir / HTTP_CACHE_FILENAME

    with closing(sqlite3.connect(database)) as connection:
        connection.execute(
            "CREATE TABLE responses " "(key TEXT PRIMARY KEY, value BLOB, " "expires INTEGER)"
        )

        connection.execute(
            "CREATE TABLE redirects " "(key TEXT PRIMARY KEY, value BLOB, " "expires INTEGER)"
        )

        connection.executemany(
            "INSERT INTO responses VALUES (?, ?, ?)",
            [
                ("response-1", b"first", None),
                ("response-2", b"second", None),
            ],
        )

        connection.execute(
            "INSERT INTO redirects VALUES (?, ?, ?)",
            ("redirect-1", b"response-1", None),
        )

        connection.commit()

    return database


def count_http_records(database):
    with closing(sqlite3.connect(database)) as connection:
        responses = connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

        redirects = connection.execute("SELECT COUNT(*) FROM redirects").fetchone()[0]

    return responses + redirects


def test_constructor_does_not_create_cache(manager):
    assert not manager.cache_dir.exists()


def test_lock_path_is_outside_cache(manager):
    assert manager.lock_path.parent == manager.cache_dir.parent
    assert manager.lock_path != manager.cache_dir


def test_ownership_path_is_inside_cache(manager):
    assert manager.ownership_path.parent == manager.cache_dir


def test_inspect_missing_cache(manager, provider):
    info = manager.inspect()

    assert info.directory == manager.cache_dir
    assert not info.exists
    assert info.file_count == 0
    assert info.size_bytes == 0
    assert info.size_megabytes == 0

    assert not manager.cache_dir.exists()
    assert not provider.mock_calls


def test_inspect_empty_cache(manager):
    manager.cache_dir.mkdir()

    info = manager.inspect()

    assert info.exists
    assert info.file_count == 0
    assert info.size_bytes == 0


def test_inspect_single_file(manager):
    create_file(
        manager,
        "sample.bin",
    )

    info = manager.inspect()

    assert info.file_count == 1
    assert info.size_bytes == 5


def test_inspect_nested_files(manager):
    create_file(manager, "root.bin", b"123")
    create_file(manager, "2024/race/laps.bin", b"45678")
    create_file(manager, "2024/race/weather.bin", b"90")

    info = manager.inspect()

    assert info.file_count == 3
    assert info.size_bytes == 10


def test_inspect_megabyte_conversion(manager):
    create_file(
        manager,
        "sample.bin",
        b"x" * (1024 * 1024),
    )

    assert manager.inspect().size_megabytes == 1.0


def test_new_cache_receives_ownership_marker(
    manager,
    provider,
):
    with manager.provider_context():
        assert manager.cache_dir.is_dir()

        assert manager.ownership_path.read_bytes() == CACHE_OWNERSHIP_CONTENT


def test_existing_cache_is_not_automatically_claimed(
    manager,
    provider,
):
    file = create_file(
        manager,
        "existing.bin",
        b"existing data",
    )

    with manager.provider_context():
        assert not manager.ownership_path.exists()

    assert file.read_bytes() == b"existing data"


def test_ownership_marker_excluded_from_statistics(
    owned_cache,
):
    info = owned_cache.inspect()

    assert owned_cache.ownership_path.exists()
    assert info.file_count == 0
    assert info.size_bytes == 0


def test_owned_cache_statistics(owned_cache):
    create_file(
        owned_cache,
        "sample.bin",
    )

    info = owned_cache.inspect()

    assert info.file_count == 1
    assert info.size_bytes == 5


def test_provider_configuration(manager, provider):
    with manager.provider_context():
        pass

    provider.configure.assert_called_once_with(
        cache_dir=str(manager.cache_dir),
        force_renew=False,
        ignore_version=False,
        use_requests_cache=True,
    )

    provider.set_enabled.assert_called_once_with()
    provider.offline_mode.assert_called_once_with(False)


def test_custom_provider_configuration(tmp_path, provider):
    manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            force_renew=True,
            ignore_cache_version=True,
        )
    )

    with manager.provider_context():
        pass

    provider.configure.assert_called_once_with(
        cache_dir=str(manager.cache_dir),
        force_renew=False,
        ignore_version=True,
        use_requests_cache=True,
    )

    provider.clear_cache.assert_not_called()


def test_disabled_http_cache(tmp_path, provider):
    manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            use_requests_cache=False,
        )
    )

    with manager.provider_context():
        pass

    provider.configure.assert_called_once_with(
        cache_dir=str(manager.cache_dir),
        force_renew=False,
        ignore_version=False,
        use_requests_cache=False,
    )

    provider.set_enabled.assert_called_once_with()
    provider.offline_mode.assert_not_called()


def test_cache_only_existing_directory(tmp_path, provider):
    cache = tmp_path / "cache"
    cache.mkdir()

    manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            mode=AcquisitionMode.CACHE_ONLY,
            cache_dir=cache,
            raw_dir=tmp_path / "raw",
        )
    )

    with manager.provider_context():
        pass

    provider.offline_mode.assert_called_once_with(True)

    assert not manager.ownership_path.exists()


def test_cache_only_missing_directory(tmp_path, provider):
    manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            mode=AcquisitionMode.CACHE_ONLY,
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )

    with pytest.raises(FastF1CacheError), manager.provider_context():
        pytest.fail("Missing cache must prevent acquisition.")

    assert not manager.cache_dir.exists()
    provider.configure.assert_not_called()


def test_snapshot_only_inspection_is_blocked(
    tmp_path,
    provider,
):
    manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            mode=AcquisitionMode.SNAPSHOT_ONLY,
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )

    with pytest.raises(
        FastF1CacheError,
        match="snapshot-only",
    ):
        manager.inspect()

    assert not provider.mock_calls


def test_snapshot_only_provider_context_is_blocked(
    tmp_path,
    provider,
):
    manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            mode=AcquisitionMode.SNAPSHOT_ONLY,
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )

    with pytest.raises(FastF1CacheError), manager.provider_context():
        pytest.fail("Provider access must be blocked.")

    assert not provider.mock_calls


def test_dry_run_missing_cache(manager, provider):
    report = manager.clear()

    assert report.dry_run
    assert report.before == report.after
    assert report.removed_files == 0
    assert report.reclaimed_bytes == 0
    assert report.planned_removed_files == 0
    assert report.planned_reclaimed_bytes == 0
    assert not report.ownership_verified
    assert report.execution is None

    assert not manager.cache_dir.exists()
    assert not provider.mock_calls


def test_dry_run_preserves_existing_files(manager, provider):
    file = create_file(
        manager,
        "sample.bin",
    )

    report = manager.clear(deep=True)

    assert report.deep
    assert report.dry_run
    assert report.before.file_count == 1
    assert report.before == report.after
    assert report.removed_files == 0
    assert report.reclaimed_bytes == 0
    assert report.planned_removed_files == 0
    assert report.preserved_files == (Path("sample.bin"),)

    assert file.read_bytes() == b"12345"
    assert not provider.mock_calls


def test_destructive_cleanup_requires_confirmation(
    owned_cache,
    provider,
):
    with pytest.raises(
        FastF1CacheError,
        match="requires confirmation",
    ):
        owned_cache.clear(dry_run=False)

    assert not provider.mock_calls


def test_unowned_cache_cleanup_is_blocked(
    manager,
    provider,
):
    file = create_parsed_cache(manager)

    with pytest.raises(
        FastF1CacheError,
        match="ownership",
    ):
        manager.clear(
            dry_run=False,
            confirm=True,
        )

    assert file.read_bytes() == b"12345"
    assert not provider.mock_calls


def test_invalid_ownership_marker_blocks_cleanup(
    owned_cache,
    provider,
):
    owned_cache.ownership_path.write_bytes(b"invalid ownership")

    file = create_parsed_cache(owned_cache)

    with pytest.raises(
        FastF1CacheError,
        match="ownership marker",
    ):
        owned_cache.clear(
            dry_run=False,
            confirm=True,
        )

    assert file.exists()
    assert not provider.mock_calls


def test_missing_ownership_marker_blocks_cleanup(
    owned_cache,
    provider,
):
    owned_cache.ownership_path.unlink()

    file = create_parsed_cache(owned_cache)

    with pytest.raises(
        FastF1CacheError,
        match="ownership",
    ):
        owned_cache.clear(
            dry_run=False,
            confirm=True,
        )

    assert file.exists()
    assert not provider.mock_calls


@pytest.mark.parametrize(
    "field",
    ["deep", "dry_run", "confirm"],
)
@pytest.mark.parametrize(
    "value",
    [None, 0, 1, "true", []],
)
def test_invalid_cleanup_options(
    manager,
    provider,
    field,
    value,
):
    with pytest.raises(
        FastF1CacheError,
        match="must be boolean",
    ):
        manager.clear(**{field: value})

    assert not provider.mock_calls


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.CACHE_ONLY,
        AcquisitionMode.SNAPSHOT_ONLY,
    ],
)
def test_offline_cleanup_is_blocked(
    tmp_path,
    provider,
    mode,
):
    manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            mode=mode,
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )

    with pytest.raises(
        FastF1CacheError,
        match="requires online mode",
    ):
        manager.clear()

    assert not provider.mock_calls


def test_confirmed_cleanup_missing_directory(
    manager,
    provider,
):
    report = manager.clear(
        dry_run=False,
        confirm=True,
    )

    assert not report.dry_run
    assert not report.before.exists
    assert not report.after.exists
    assert report.execution is None

    assert not provider.mock_calls


@pytest.mark.parametrize("deep", [False, True])
def test_confirmed_cleanup_uses_controlled_execution(
    owned_cache,
    provider,
    deep,
):
    file = create_parsed_cache(owned_cache)

    report = owned_cache.clear(
        deep=deep,
        dry_run=False,
        confirm=True,
    )

    assert not file.exists()
    assert report.before.file_count == 1
    assert report.after.file_count == 0
    assert report.removed_files == 1
    assert report.removed_file_bytes == 5
    assert report.reclaimed_bytes == 5
    assert report.storage_change_bytes == -5
    assert report.ownership_verified

    assert report.removed_paths == (SESSION_DIRECTORY / "driver_info.ff1pkl",)

    assert owned_cache.ownership_path.exists()
    assert not provider.mock_calls


def test_cleanup_preserves_ownership_marker(
    owned_cache,
    provider,
):
    original = owned_cache.ownership_path.stat()

    create_parsed_cache(owned_cache)

    owned_cache.clear(
        dry_run=False,
        confirm=True,
    )

    current = owned_cache.ownership_path.stat()

    assert current.st_ino == original.st_ino
    assert current.st_mtime_ns == original.st_mtime_ns

    assert owned_cache.ownership_path.read_bytes() == CACHE_OWNERSHIP_CONTENT

    assert not provider.mock_calls


def test_provider_configuration_failure(manager, provider):
    original = RuntimeError("Configuration failed")

    provider.configure.side_effect = original

    with pytest.raises(FastF1CacheError) as exc_info, manager.provider_context():
        pytest.fail("Provider context must not be entered.")

    assert exc_info.value.__cause__ is original

    provider.set_enabled.assert_not_called()
    provider.offline_mode.assert_not_called()


def test_lock_released_after_configuration_failure(
    manager,
    provider,
):
    provider.configure.side_effect = RuntimeError("Configuration failed")

    with pytest.raises(FastF1CacheError), manager.provider_context():
        pass

    provider.configure.side_effect = None

    with manager.provider_context():
        pass

    assert provider.configure.call_count == 2


def test_lock_released_after_context_failure(
    manager,
    provider,
):
    original = RuntimeError("Acquisition failed")

    with pytest.raises(RuntimeError) as exc_info, manager.provider_context():
        raise original

    assert exc_info.value is original

    assert manager.inspect().exists


def test_lock_released_after_interrupt(manager, provider):
    with pytest.raises(KeyboardInterrupt), manager.provider_context():
        raise KeyboardInterrupt

    assert manager.inspect().exists


def test_cleanup_failure_is_wrapped(
    owned_cache,
    provider,
    monkeypatch,
):
    original = OSError("Cleanup failed")

    create_parsed_cache(owned_cache)

    executor = Mock(side_effect=original)

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_cache.execute_cleanup_plan",
        executor,
    )

    with pytest.raises(
        FastF1CacheError,
        match="Unable to clear",
    ) as exc_info:
        owned_cache.clear(
            dry_run=False,
            confirm=True,
        )

    assert exc_info.value.__cause__ is original
    assert owned_cache.inspect().exists
    assert not provider.mock_calls


def test_owned_dry_run_reports_planned_files(
    owned_cache,
    provider,
):
    first = create_parsed_cache(owned_cache)

    second = create_parsed_cache(
        owned_cache,
        "weather_data.ff1pkl",
        b"1234567",
    )

    report = owned_cache.clear()

    assert report.ownership_verified
    assert report.planned_removed_files == 2
    assert report.planned_reclaimed_bytes == 12

    assert report.removed_files == 0
    assert report.removed_file_bytes == 0
    assert report.reclaimed_bytes == 0
    assert report.storage_change_bytes == 0

    assert first.exists()
    assert second.exists()
    assert not provider.mock_calls


def test_unowned_dry_run_reports_ownership(
    manager,
    provider,
):
    file = create_parsed_cache(manager)

    report = manager.clear()

    assert not report.ownership_verified
    assert report.planned_removed_files == 1
    assert report.planned_reclaimed_bytes == 5
    assert report.removed_files == 0

    assert file.exists()
    assert not provider.mock_calls


def test_invalid_marker_dry_run_reports_ownership(
    owned_cache,
    provider,
):
    owned_cache.ownership_path.write_bytes(b"invalid")

    file = create_parsed_cache(owned_cache)

    report = owned_cache.clear()

    assert not report.ownership_verified
    assert report.planned_removed_files == 1
    assert file.exists()
    assert not provider.mock_calls


def test_cleanup_preserves_unknown_files(
    owned_cache,
    provider,
):
    known = create_parsed_cache(owned_cache)

    unknown = create_parsed_cache(
        owned_cache,
        "custom.ff1pkl",
        b"preserve",
    )

    unrelated = create_file(
        owned_cache,
        "important.txt",
        b"important",
    )

    report = owned_cache.clear(
        dry_run=False,
        confirm=True,
    )

    assert not known.exists()
    assert unknown.read_bytes() == b"preserve"
    assert unrelated.read_bytes() == b"important"

    assert report.removed_files == 1
    assert report.after.file_count == 2
    assert len(report.preserved_files) == 2
    assert not provider.mock_calls


def test_deep_dry_run_excludes_database_size(
    owned_cache,
    provider,
):
    database = create_http_database(owned_cache)

    original = database.read_bytes()

    create_parsed_cache(owned_cache)

    report = owned_cache.clear(deep=True)

    assert report.http_database_planned
    assert not report.http_database_cleared
    assert report.http_records_removed == 0

    assert report.planned_removed_files == 1
    assert report.planned_reclaimed_bytes == 5
    assert report.removed_files == 0

    assert database.read_bytes() == original
    assert count_http_records(database) == 3
    assert not provider.mock_calls


def test_shallow_cleanup_preserves_http_records(
    owned_cache,
    provider,
):
    database = create_http_database(owned_cache)

    original = database.read_bytes()

    parsed = create_parsed_cache(owned_cache)

    report = owned_cache.clear(
        dry_run=False,
        confirm=True,
    )

    assert not parsed.exists()
    assert database.read_bytes() == original
    assert count_http_records(database) == 3

    assert not report.http_database_planned
    assert not report.http_database_cleared
    assert report.http_records_removed == 0

    assert not provider.mock_calls


def test_deep_cleanup_reports_http_records(
    owned_cache,
    provider,
):
    database = create_http_database(owned_cache)

    parsed = create_parsed_cache(owned_cache)

    report = owned_cache.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    assert report.http_database_planned
    assert report.http_database_cleared
    assert report.http_records_removed == 3

    assert report.removed_files == 1
    assert report.removed_file_bytes == 5
    assert report.planned_reclaimed_bytes == 5

    assert database.exists()
    assert count_http_records(database) == 0
    assert not parsed.exists()

    assert Path(HTTP_CACHE_FILENAME) in report.preserved_files

    assert not provider.mock_calls


def test_repeated_cleanup_is_idempotent(
    owned_cache,
    provider,
):
    database = create_http_database(owned_cache)

    create_parsed_cache(owned_cache)

    first = owned_cache.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    second = owned_cache.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    assert first.removed_files == 1
    assert first.http_records_removed == 3

    assert second.removed_files == 0
    assert second.removed_file_bytes == 0
    assert second.http_records_removed == 0
    assert second.planned_removed_files == 0

    assert database.exists()
    assert not provider.mock_calls


def test_invalid_database_blocks_parsed_cleanup(
    owned_cache,
    provider,
):
    database = create_file(
        owned_cache,
        HTTP_CACHE_FILENAME,
        b"invalid database",
    )

    parsed = create_parsed_cache(owned_cache)

    with pytest.raises(
        FastF1CacheError,
        match="Unable to clear",
    ):
        owned_cache.clear(
            deep=True,
            dry_run=False,
            confirm=True,
        )

    assert parsed.exists()
    assert database.read_bytes() == b"invalid database"
    assert not provider.mock_calls


def test_orphaned_sidecar_blocks_deep_cleanup(
    owned_cache,
    provider,
):
    sidecar = create_file(
        owned_cache,
        HTTP_CACHE_FILENAME + "-wal",
    )

    parsed = create_parsed_cache(owned_cache)

    with pytest.raises(
        FastF1CacheError,
        match="Unable to clear",
    ):
        owned_cache.clear(
            deep=True,
            dry_run=False,
            confirm=True,
        )

    assert sidecar.exists()
    assert parsed.exists()
    assert not provider.mock_calls


def test_shallow_cleanup_preserves_sidecar(
    owned_cache,
    provider,
):
    sidecar = create_file(
        owned_cache,
        HTTP_CACHE_FILENAME + "-wal",
    )

    parsed = create_parsed_cache(owned_cache)

    report = owned_cache.clear(
        dry_run=False,
        confirm=True,
    )

    assert not parsed.exists()
    assert sidecar.read_bytes() == b"12345"
    assert report.removed_files == 1
    assert not provider.mock_calls


@pytest.mark.parametrize(
    "failure",
    [
        OSError("Deletion interrupted"),
        KeyboardInterrupt(),
    ],
)
def test_cleanup_recovers_after_partial_execution(
    owned_cache,
    provider,
    monkeypatch,
    failure,
):
    first = create_parsed_cache(owned_cache)

    second = create_parsed_cache(
        owned_cache,
        "weather_data.ff1pkl",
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

    expected_error = (
        KeyboardInterrupt if isinstance(failure, KeyboardInterrupt) else FastF1CacheError
    )

    with monkeypatch.context() as patch:
        patch.setattr(
            Path,
            "unlink",
            interrupted_unlink,
        )

        with pytest.raises(expected_error):
            owned_cache.clear(
                dry_run=False,
                confirm=True,
            )

    assert not first.exists()
    assert second.exists()
    assert owned_cache.ownership_path.exists()

    preview = owned_cache.clear()

    assert preview.planned_removed_files == 1

    recovered = owned_cache.clear(
        dry_run=False,
        confirm=True,
    )

    assert recovered.removed_files == 1
    assert not second.exists()
    assert not provider.mock_calls


def test_force_renew_unowned_cache_is_blocked(
    tmp_path,
    provider,
):
    manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            force_renew=True,
        )
    )

    parsed = create_parsed_cache(manager)

    database = create_http_database(manager)

    with (
        pytest.raises(
            FastF1CacheError,
            match="ownership",
        ),
        manager.provider_context(),
    ):
        pytest.fail("Unowned renewal must be blocked.")

    assert parsed.exists()
    assert count_http_records(database) == 3
    assert not provider.mock_calls


def test_force_renew_owned_cache_is_controlled(
    owned_cache,
    provider,
):
    parsed = create_parsed_cache(owned_cache)

    database = create_http_database(owned_cache)

    unknown = create_file(
        owned_cache,
        "important.txt",
        b"preserve",
    )

    renewal = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=owned_cache.cache_dir,
            raw_dir=owned_cache.config.raw_dir,
            force_renew=True,
        )
    )

    with renewal.provider_context():
        assert not parsed.exists()
        assert count_http_records(database) == 0

    assert unknown.read_bytes() == b"preserve"

    provider.configure.assert_called_once_with(
        cache_dir=str(owned_cache.cache_dir),
        force_renew=False,
        ignore_version=False,
        use_requests_cache=True,
    )

    provider.clear_cache.assert_not_called()


def test_force_renew_invalid_marker_is_blocked(
    owned_cache,
    provider,
):
    owned_cache.ownership_path.write_bytes(b"invalid")

    parsed = create_parsed_cache(owned_cache)

    renewal = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=owned_cache.cache_dir,
            raw_dir=owned_cache.config.raw_dir,
            force_renew=True,
        )
    )

    with (
        pytest.raises(
            FastF1CacheError,
            match="ownership marker",
        ),
        renewal.provider_context(),
    ):
        pytest.fail("Invalid ownership must block renewal.")

    assert parsed.exists()
    assert not provider.mock_calls


def test_expandable_provider_path_is_rejected(
    tmp_path,
    provider,
    monkeypatch,
):
    monkeypatch.setenv(
        "F1_RSAI_TEST_CACHE",
        "different-cache",
    )

    manager = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "$F1_RSAI_TEST_CACHE",
            raw_dir=tmp_path / "raw",
        )
    )

    with (
        pytest.raises(
            FastF1CacheError,
            match="expandable environment variables",
        ),
        manager.provider_context(),
    ):
        pytest.fail("Expandable paths must be rejected.")

    assert not manager.cache_dir.exists()
    assert not provider.mock_calls


def test_excessive_lock_timeout_is_rejected(tmp_path):
    from f1_rsai.data.fastf1_config import FastF1ConfigurationError

    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
            lock_timeout_seconds=TIMEOUT_MAX * 2,
        )
