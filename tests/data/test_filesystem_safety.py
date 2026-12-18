import os
from pathlib import Path

import pytest

from f1_rsai.data.fastf1_config import (
    FastF1AcquisitionConfig,
    FastF1ConfigurationError,
    FastF1RetryConfig,
)
from f1_rsai.data.filesystem_safety import (
    FilesystemSafetyError,
    ensure_regular_file,
    ensure_safe_ancestry,
    is_link_or_reparse_point,
    normalize_directory_path,
)


def create_symlink(link, target, *, directory=False):
    try:
        link.symlink_to(
            target,
            target_is_directory=directory,
        )
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links unavailable on this system.")


def create_hardlink(link, target):
    try:
        os.link(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("Hard links unavailable on this filesystem.")


def test_normalize_absolute_directory(tmp_path):
    directory = tmp_path / "cache"

    assert normalize_directory_path(directory) == directory


def test_normalize_string_directory(tmp_path):
    directory = tmp_path / "cache"

    assert normalize_directory_path(str(directory)) == directory


def test_normalize_relative_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert normalize_directory_path("cache") == tmp_path / "cache"


def test_normalize_nested_directory(tmp_path):
    directory = tmp_path / "data" / "cache" / "fastf1"

    assert normalize_directory_path(directory) == directory


def test_normalization_does_not_create_directory(tmp_path):
    directory = tmp_path / "cache"

    normalize_directory_path(directory)

    assert not directory.exists()


def test_existing_directory_is_accepted(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()

    assert normalize_directory_path(directory) == directory


def test_parent_navigation_is_normalized(tmp_path):
    directory = tmp_path / "intermediate"
    directory.mkdir()

    candidate = directory / ".." / "cache"

    assert normalize_directory_path(candidate) == tmp_path / "cache"


@pytest.mark.parametrize(
    "value",
    [None, 123, True, False, [], {}, b"cache"],
)
def test_invalid_path_type(value):
    with pytest.raises(FilesystemSafetyError):
        normalize_directory_path(value)


@pytest.mark.parametrize(
    "value",
    ["", " ", "\t", "\n"],
)
def test_blank_path(value):
    with pytest.raises(FilesystemSafetyError):
        normalize_directory_path(value)


def test_filesystem_root_is_rejected(tmp_path):
    root = Path(tmp_path.anchor)

    with pytest.raises(
        FilesystemSafetyError,
        match="Filesystem roots",
    ):
        normalize_directory_path(root)


def test_regular_file_is_not_directory(tmp_path):
    file = tmp_path / "file.txt"
    file.write_text("content", encoding="utf-8")

    with pytest.raises(
        FilesystemSafetyError,
        match="not a directory",
    ):
        normalize_directory_path(file)


def test_non_directory_ancestor(tmp_path):
    file = tmp_path / "file.txt"
    file.write_text("content", encoding="utf-8")

    with pytest.raises(
        FilesystemSafetyError,
        match="not a directory",
    ):
        normalize_directory_path(file / "cache")


def test_safe_existing_ancestry(tmp_path):
    directory = tmp_path / "parent"
    directory.mkdir()

    ensure_safe_ancestry(directory / "cache")


def test_safe_missing_ancestry(tmp_path):
    ensure_safe_ancestry(tmp_path / "missing" / "nested" / "cache")


def test_missing_path_is_not_link(tmp_path):
    assert not is_link_or_reparse_point(tmp_path / "missing")


def test_regular_directory_is_not_link(tmp_path):
    assert not is_link_or_reparse_point(tmp_path)


def test_regular_file_is_not_link(tmp_path):
    file = tmp_path / "file.txt"
    file.write_text("content", encoding="utf-8")

    assert not is_link_or_reparse_point(file)


def test_directory_symlink_detection(tmp_path):
    target = tmp_path / "target"
    target.mkdir()

    link = tmp_path / "link"
    create_symlink(link, target, directory=True)

    assert is_link_or_reparse_point(link)


def test_file_symlink_detection(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("content", encoding="utf-8")

    link = tmp_path / "link.txt"
    create_symlink(link, target)

    assert is_link_or_reparse_point(link)


def test_broken_symlink_detection(tmp_path):
    link = tmp_path / "link"

    create_symlink(
        link,
        tmp_path / "missing",
    )

    assert is_link_or_reparse_point(link)


def test_directory_symlink_is_rejected(tmp_path):
    target = tmp_path / "target"
    target.mkdir()

    link = tmp_path / "link"
    create_symlink(link, target, directory=True)

    with pytest.raises(FilesystemSafetyError):
        normalize_directory_path(link)


def test_symlink_ancestor_is_rejected(tmp_path):
    target = tmp_path / "target"
    target.mkdir()

    link = tmp_path / "link"
    create_symlink(link, target, directory=True)

    with pytest.raises(FilesystemSafetyError):
        normalize_directory_path(link / "cache")


def test_symlink_before_parent_navigation_is_rejected(tmp_path):
    target = tmp_path / "target"
    target.mkdir()

    link = tmp_path / "link"
    create_symlink(link, target, directory=True)

    with pytest.raises(FilesystemSafetyError):
        normalize_directory_path(link / ".." / "cache")


def test_broken_symlink_is_rejected(tmp_path):
    link = tmp_path / "link"

    create_symlink(
        link,
        tmp_path / "missing",
    )

    with pytest.raises(FilesystemSafetyError):
        normalize_directory_path(link)


def test_regular_file_validation(tmp_path):
    file = tmp_path / "file.txt"
    file.write_text("content", encoding="utf-8")

    ensure_regular_file(file)


def test_empty_regular_file_validation(tmp_path):
    file = tmp_path / "empty.txt"
    file.touch()

    ensure_regular_file(file)


def test_directory_is_not_regular_file(tmp_path):
    with pytest.raises(
        FilesystemSafetyError,
        match="Expected a regular file",
    ):
        ensure_regular_file(tmp_path)


def test_missing_regular_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        ensure_regular_file(tmp_path / "missing.txt")


def test_symlink_is_not_regular_file(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("content", encoding="utf-8")

    link = tmp_path / "link.txt"
    create_symlink(link, target)

    with pytest.raises(FilesystemSafetyError):
        ensure_regular_file(link)


def test_hard_link_is_rejected(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("content", encoding="utf-8")

    link = tmp_path / "link.txt"
    create_hardlink(link, target)

    with pytest.raises(
        FilesystemSafetyError,
        match="Hard-linked file",
    ):
        ensure_regular_file(link)


def test_original_hard_linked_file_is_rejected(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("content", encoding="utf-8")

    link = tmp_path / "link.txt"
    create_hardlink(link, target)

    with pytest.raises(
        FilesystemSafetyError,
        match="Hard-linked file",
    ):
        ensure_regular_file(target)


def test_single_link_after_removal_is_accepted(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("content", encoding="utf-8")

    link = tmp_path / "link.txt"
    create_hardlink(link, target)

    link.unlink()

    ensure_regular_file(target)


@pytest.mark.parametrize(
    "field",
    ["cache_dir", "raw_dir"],
)
def test_configuration_rejects_symlink(tmp_path, field):
    target = tmp_path / "target"
    target.mkdir()

    link = tmp_path / "link"
    create_symlink(link, target, directory=True)

    values = {
        "cache_dir": tmp_path / "cache",
        "raw_dir": tmp_path / "raw",
    }

    values[field] = link

    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(**values)


@pytest.mark.parametrize(
    "field",
    ["cache_dir", "raw_dir"],
)
def test_configuration_rejects_file_path(tmp_path, field):
    file = tmp_path / "file.txt"
    file.write_text("content", encoding="utf-8")

    values = {
        "cache_dir": tmp_path / "cache",
        "raw_dir": tmp_path / "raw",
    }

    values[field] = file

    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(**values)


@pytest.mark.parametrize(
    "field",
    ["cache_dir", "raw_dir"],
)
def test_configuration_rejects_filesystem_root(tmp_path, field):
    values = {
        "cache_dir": tmp_path / "cache",
        "raw_dir": tmp_path / "raw",
    }

    values[field] = Path(tmp_path.anchor)

    with pytest.raises(FastF1ConfigurationError):
        FastF1AcquisitionConfig(**values)


@pytest.mark.parametrize(
    "field",
    [
        "initial_delay_seconds",
        "backoff_multiplier",
        "maximum_delay_seconds",
    ],
)
def test_retry_configuration_numeric_overflow(field):
    with pytest.raises(
        FastF1ConfigurationError,
        match="supported numeric range",
    ):
        FastF1RetryConfig(**{field: 10**1000})


def test_lock_timeout_numeric_overflow():
    with pytest.raises(
        FastF1ConfigurationError,
        match="supported numeric range",
    ):
        FastF1AcquisitionConfig(
            lock_timeout_seconds=10**1000,
        )


def test_retry_backoff_does_not_overflow():
    retry = FastF1RetryConfig(
        max_attempts=5,
        initial_delay_seconds=1.0,
        backoff_multiplier=1e300,
        maximum_delay_seconds=3600.0,
    )

    assert retry.delay_after_failure(1) == 1.0
    assert retry.delay_after_failure(2) == 3600.0
    assert retry.delay_after_failure(3) == 3600.0
    assert retry.delay_after_failure(4) == 3600.0
