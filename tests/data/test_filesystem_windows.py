import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_cache import (
    FastF1CacheError,
    FastF1CacheManager,
)
from f1_rsai.data.fastf1_config import (
    FastF1AcquisitionConfig,
    FastF1ConfigurationError,
)
from f1_rsai.data.filesystem_safety import (
    FilesystemSafetyError,
    ensure_regular_file,
    ensure_safe_ancestry,
    is_link_or_reparse_point,
    normalize_directory_path,
)

REPARSE_POINT_FLAG = 0x0400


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
def create_junction():
    if os.name != "nt":
        pytest.skip("Windows junction test.")

    junctions = []

    def create(link, target):
        result = subprocess.run(
            [
                "cmd.exe",
                "/d",
                "/c",
                "mklink",
                "/J",
                str(link),
                str(target),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )

        if result.returncode != 0:
            pytest.fail("Unable to create Windows junction: " f"{result.stdout} {result.stderr}")

        junctions.append(link)

        return link

    try:
        yield create

    finally:
        for junction in reversed(junctions):
            if junction.exists() or junction.is_symlink():
                os.rmdir(junction)


def simulate_reparse_point(monkeypatch, target):
    original_lstat = Path.lstat

    def simulated_lstat(path, *args, **kwargs):
        metadata = original_lstat(
            path,
            *args,
            **kwargs,
        )

        if path == target:
            return SimpleNamespace(
                st_mode=metadata.st_mode,
                st_file_attributes=REPARSE_POINT_FLAG,
                st_nlink=metadata.st_nlink,
            )

        return metadata

    monkeypatch.setattr(
        Path,
        "lstat",
        simulated_lstat,
    )


@pytest.mark.parametrize(
    ("mode", "attributes", "expected"),
    [
        (stat.S_IFREG, 0, False),
        (stat.S_IFDIR, 0, False),
        (stat.S_IFLNK, 0, True),
        (stat.S_IFREG, REPARSE_POINT_FLAG, True),
        (stat.S_IFDIR, REPARSE_POINT_FLAG, True),
        (stat.S_IFDIR, 0x0410, True),
        (stat.S_IFREG, 0x0020, False),
        (stat.S_IFDIR, 0x0010, False),
    ],
)
def test_simulated_filesystem_attributes(
    monkeypatch,
    tmp_path,
    mode,
    attributes,
    expected,
):
    metadata = SimpleNamespace(
        st_mode=mode,
        st_file_attributes=attributes,
    )

    monkeypatch.setattr(
        Path,
        "lstat",
        Mock(return_value=metadata),
    )

    assert is_link_or_reparse_point(tmp_path) is expected


def test_metadata_without_windows_attributes(
    monkeypatch,
    tmp_path,
):
    metadata = SimpleNamespace(
        st_mode=stat.S_IFDIR,
    )

    monkeypatch.setattr(
        Path,
        "lstat",
        Mock(return_value=metadata),
    )

    assert not is_link_or_reparse_point(tmp_path)


def test_simulated_reparse_directory_rejected(
    tmp_path,
    monkeypatch,
):
    directory = tmp_path / "directory"
    directory.mkdir()

    simulate_reparse_point(
        monkeypatch,
        directory,
    )

    with pytest.raises(FilesystemSafetyError):
        normalize_directory_path(directory)


def test_simulated_reparse_ancestor_rejected(
    tmp_path,
    monkeypatch,
):
    directory = tmp_path / "directory"
    directory.mkdir()

    simulate_reparse_point(
        monkeypatch,
        directory,
    )

    with pytest.raises(FilesystemSafetyError):
        ensure_safe_ancestry(directory / "cache")


def test_simulated_reparse_file_rejected(
    tmp_path,
    monkeypatch,
):
    file = tmp_path / "sample.bin"
    file.write_bytes(b"preserve")

    simulate_reparse_point(
        monkeypatch,
        file,
    )

    with pytest.raises(FilesystemSafetyError):
        ensure_regular_file(file)


def test_simulated_reparse_cache_root_rejected(
    manager,
    monkeypatch,
    provider,
):
    manager.cache_dir.mkdir()

    simulate_reparse_point(
        monkeypatch,
        manager.cache_dir,
    )

    with pytest.raises(
        FastF1CacheError,
        match="Unsafe provider cache directory",
    ):
        manager.inspect()

    assert not provider.mock_calls


def test_simulated_reparse_lock_rejected(
    manager,
    monkeypatch,
    provider,
):
    manager.lock_path.write_bytes(b"preserve")

    simulate_reparse_point(
        monkeypatch,
        manager.lock_path,
    )

    with pytest.raises(
        FastF1CacheError,
        match="Unsafe provider lock path",
    ):
        manager.inspect()

    assert manager.lock_path.read_bytes() == b"preserve"

    assert not provider.mock_calls


def test_hardlinked_lock_rejected(
    manager,
    tmp_path,
    provider,
):
    target = tmp_path / "important.txt"
    target.write_bytes(b"preserve")

    try:
        os.link(
            target,
            manager.lock_path,
        )
    except (OSError, NotImplementedError):
        pytest.skip("Hard links unavailable.")

    with pytest.raises(
        FastF1CacheError,
        match="Unsafe provider lock file",
    ):
        manager.inspect()

    assert target.read_bytes() == b"preserve"

    assert not provider.mock_calls


def test_actual_junction_detection(
    tmp_path,
    create_junction,
):
    target = tmp_path / "target"
    target.mkdir()

    junction = create_junction(
        tmp_path / "junction",
        target,
    )

    assert is_link_or_reparse_point(junction)


def test_actual_junction_normalization_rejected(
    tmp_path,
    create_junction,
):
    target = tmp_path / "target"
    target.mkdir()

    junction = create_junction(
        tmp_path / "junction",
        target,
    )

    with pytest.raises(FilesystemSafetyError):
        normalize_directory_path(junction)


def test_actual_junction_ancestor_rejected(
    tmp_path,
    create_junction,
):
    target = tmp_path / "target"
    target.mkdir()

    junction = create_junction(
        tmp_path / "junction",
        target,
    )

    with pytest.raises(FilesystemSafetyError):
        normalize_directory_path(junction / "nested" / "cache")


@pytest.mark.parametrize(
    "field",
    ["cache_dir", "raw_dir"],
)
def test_configuration_rejects_actual_junction(
    tmp_path,
    create_junction,
    field,
):
    target = tmp_path / "target"
    target.mkdir()

    junction = create_junction(
        tmp_path / "junction",
        target,
    )

    values = {
        "cache_dir": tmp_path / "cache",
        "raw_dir": tmp_path / "raw",
    }

    values[field] = junction

    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(**values)


def test_cache_root_replaced_by_junction(
    manager,
    tmp_path,
    create_junction,
    provider,
):
    target = tmp_path / "target"
    target.mkdir()

    sentinel = target / "important.txt"
    sentinel.write_bytes(b"preserve")

    create_junction(
        manager.cache_dir,
        target,
    )

    with pytest.raises(
        FastF1CacheError,
        match="Unsafe provider cache directory",
    ):
        manager.inspect()

    assert sentinel.read_bytes() == b"preserve"

    assert not provider.mock_calls


def test_nested_cache_junction_rejected(
    manager,
    tmp_path,
    create_junction,
    provider,
):
    manager.cache_dir.mkdir()

    target = tmp_path / "target"
    target.mkdir()

    sentinel = target / "important.txt"
    sentinel.write_bytes(b"preserve")

    create_junction(
        manager.cache_dir / "junction",
        target,
    )

    with pytest.raises(
        FastF1CacheError,
        match="Unsafe cache entry",
    ):
        manager.inspect()

    assert sentinel.read_bytes() == b"preserve"

    assert not provider.mock_calls


def test_provider_configuration_blocked_by_junction(
    manager,
    tmp_path,
    create_junction,
    provider,
):
    manager.cache_dir.mkdir()

    target = tmp_path / "target"
    target.mkdir()

    create_junction(
        manager.cache_dir / "junction",
        target,
    )

    with pytest.raises(FastF1CacheError), manager.provider_context():
        pytest.fail("Unsafe provider context was entered.")

    assert not provider.mock_calls


def test_cleanup_blocked_by_nested_junction(
    manager,
    tmp_path,
    create_junction,
    provider,
):
    with manager.provider_context():
        pass

    target = tmp_path / "target"
    target.mkdir()

    sentinel = target / "important.txt"
    sentinel.write_bytes(b"preserve")

    create_junction(
        manager.cache_dir / "junction",
        target,
    )

    with pytest.raises(
        FastF1CacheError,
        match="Unsafe cache entry",
    ):
        manager.clear(
            deep=True,
            dry_run=False,
            confirm=True,
        )

    assert sentinel.read_bytes() == b"preserve"

    provider.clear_cache.assert_not_called()


def test_dry_run_blocked_by_nested_junction(
    manager,
    tmp_path,
    create_junction,
    provider,
):
    manager.cache_dir.mkdir()

    target = tmp_path / "target"
    target.mkdir()

    create_junction(
        manager.cache_dir / "junction",
        target,
    )

    with pytest.raises(
        FastF1CacheError,
        match="Unsafe cache entry",
    ):
        manager.clear(dry_run=True)

    assert not provider.mock_calls


def test_junction_at_lock_path_rejected(
    manager,
    tmp_path,
    create_junction,
    provider,
):
    target = tmp_path / "target"
    target.mkdir()

    sentinel = target / "important.txt"
    sentinel.write_bytes(b"preserve")

    create_junction(
        manager.lock_path,
        target,
    )

    with pytest.raises(
        FastF1CacheError,
        match="Unsafe provider lock path",
    ):
        manager.inspect()

    assert sentinel.read_bytes() == b"preserve"

    assert not provider.mock_calls
