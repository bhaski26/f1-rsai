from __future__ import annotations

import os
import stat
from pathlib import Path


class FilesystemSafetyError(ValueError):
    """Raised when a filesystem path is unsafe."""


def is_link_or_reparse_point(path: Path) -> bool:
    """Detect symbolic links and Windows reparse points."""

    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return False

    if stat.S_ISLNK(metadata.st_mode):
        return True

    attributes = getattr(
        metadata,
        "st_file_attributes",
        0,
    )

    reparse_flag = getattr(
        stat,
        "FILE_ATTRIBUTE_REPARSE_POINT",
        0x0400,
    )

    return bool(attributes & reparse_flag)


def ensure_safe_ancestry(path: Path) -> None:
    """Reject links and non-directory ancestors."""

    for ancestor in reversed(path.parents):
        if is_link_or_reparse_point(ancestor):
            raise FilesystemSafetyError(f"Unsafe filesystem ancestor: {ancestor}")

        if ancestor.exists() and not ancestor.is_dir():
            raise FilesystemSafetyError(f"Filesystem ancestor is not a directory: {ancestor}")

    if is_link_or_reparse_point(path):
        raise FilesystemSafetyError(f"Unsafe filesystem path: {path}")


def normalize_directory_path(
    value: Path | str,
) -> Path:
    """Normalize a directory without silently accepting links."""

    if not isinstance(value, (str, Path)):
        raise FilesystemSafetyError("Directory must be a filesystem path.")

    if isinstance(value, str) and not value.strip():
        raise FilesystemSafetyError("Directory path cannot be empty.")

    expanded = Path(value).expanduser()

    original = expanded if expanded.is_absolute() else Path.cwd() / expanded

    ensure_safe_ancestry(original)

    normalized = Path(os.path.abspath(original))

    ensure_safe_ancestry(normalized)

    if normalized == normalized.parent:
        raise FilesystemSafetyError("Filesystem roots cannot be managed directories.")

    if normalized.exists() and not normalized.is_dir():
        raise FilesystemSafetyError("Managed path is not a directory.")

    return normalized


def ensure_regular_file(path: Path) -> None:
    """Reject links, special files and multiply linked files."""

    if is_link_or_reparse_point(path):
        raise FilesystemSafetyError(f"Unsafe filesystem entry: {path}")

    metadata = path.lstat()

    if not stat.S_ISREG(metadata.st_mode):
        raise FilesystemSafetyError(f"Expected a regular file: {path}")

    if metadata.st_nlink != 1:
        raise FilesystemSafetyError(f"Hard-linked file is not permitted: {path}")
