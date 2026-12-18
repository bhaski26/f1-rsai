from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path

from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
)

STAGE_TWO_FILENAMES = frozenset(
    {
        "_extended_timing_data.ff1pkl",
        "timing_app_data.ff1pkl",
        "car_data.ff1pkl",
        "position_data.ff1pkl",
        "track_status_data.ff1pkl",
        "session_status_data.ff1pkl",
        "race_control_messages.ff1pkl",
        "lap_count.ff1pkl",
        "driver_info.ff1pkl",
        "weather_data.ff1pkl",
        "season_schedule.ff1pkl",
        "session_info.ff1pkl",
    }
)

HTTP_CACHE_FILENAME = "fastf1_http_cache.sqlite"

HTTP_CACHE_SIDECAR_FILENAMES = frozenset(
    {
        "fastf1_http_cache.sqlite-wal",
        "fastf1_http_cache.sqlite-shm",
        "fastf1_http_cache.sqlite-journal",
    }
)

YEAR_PATTERN = re.compile(r"^[0-9]{4}$")

DATED_DIRECTORY_PATTERN = re.compile(r"^([0-9]{4}-[0-9]{2}-[0-9]{2})_(.+)$")


class FastF1CleanupError(RuntimeError):
    """Raised when a cache cleanup plan is unsafe."""


class CacheFileKind(StrEnum):
    """Recognized categories of provider cache files."""

    STAGE_TWO = "stage_two"
    HTTP_DATABASE = "http_database"
    HTTP_SIDECAR = "http_sidecar"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CacheCleanupCandidate:
    """A validated candidate for cache deletion."""

    relative_path: Path
    kind: CacheFileKind
    size_bytes: int
    device: int
    inode: int
    modified_ns: int


@dataclass(frozen=True, slots=True)
class CacheCleanupPlan:
    """Immutable inventory of proposed cache deletions."""

    directory: Path
    deep: bool
    candidates: tuple[CacheCleanupCandidate, ...]
    preserved_files: tuple[Path, ...]

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def candidate_bytes(self) -> int:
        return sum(candidate.size_bytes for candidate in self.candidates)

    @property
    def preserved_count(self) -> int:
        return len(self.preserved_files)


def _valid_year(value: str) -> bool:
    if YEAR_PATTERN.fullmatch(value) is None:
        return False

    return 2018 <= int(value) <= 9999


def _valid_dated_directory(
    value: str,
    year: str,
) -> bool:
    match = DATED_DIRECTORY_PATTERN.fullmatch(value)

    if match is None:
        return False

    try:
        parsed_date = date.fromisoformat(match.group(1))
    except ValueError:
        return False

    if parsed_date.year != int(year):
        return False

    name = match.group(2)

    return bool(name.strip("_ "))


def classify_cache_file(
    relative_path: Path,
) -> CacheFileKind:
    """Recognize supported FastF1 cache layouts."""

    if relative_path.is_absolute():
        return CacheFileKind.UNKNOWN

    parts = relative_path.parts

    if not parts or ".." in parts:
        return CacheFileKind.UNKNOWN

    if len(parts) == 1:
        filename = parts[0]

        if filename == HTTP_CACHE_FILENAME:
            return CacheFileKind.HTTP_DATABASE

        if filename in HTTP_CACHE_SIDECAR_FILENAMES:
            return CacheFileKind.HTTP_SIDECAR

        return CacheFileKind.UNKNOWN

    if len(parts) == 2:
        year, filename = parts

        if _valid_year(year) and filename == "season_schedule.ff1pkl":
            return CacheFileKind.STAGE_TWO

        return CacheFileKind.UNKNOWN

    if len(parts) != 4:
        return CacheFileKind.UNKNOWN

    year, event, session, filename = parts

    if not _valid_year(year):
        return CacheFileKind.UNKNOWN

    if not _valid_dated_directory(event, year):
        return CacheFileKind.UNKNOWN

    if not _valid_dated_directory(session, year):
        return CacheFileKind.UNKNOWN

    if filename not in STAGE_TWO_FILENAMES:
        return CacheFileKind.UNKNOWN

    if filename == "season_schedule.ff1pkl":
        return CacheFileKind.UNKNOWN

    return CacheFileKind.STAGE_TWO


def _capture_candidate(
    directory: Path,
    path: Path,
    kind: CacheFileKind,
) -> CacheCleanupCandidate:
    ensure_safe_ancestry(path)
    ensure_regular_file(path)

    metadata = path.lstat()

    return CacheCleanupCandidate(
        relative_path=path.relative_to(directory),
        kind=kind,
        size_bytes=metadata.st_size,
        device=metadata.st_dev,
        inode=metadata.st_ino,
        modified_ns=metadata.st_mtime_ns,
    )


def build_cleanup_plan(
    directory: Path,
    files: Iterable[Path],
    *,
    deep: bool = False,
) -> CacheCleanupPlan:
    """Build a deletion plan without modifying files."""

    if type(deep) is not bool:
        raise FastF1CleanupError("Deep cleanup option must be boolean.")

    ensure_safe_ancestry(directory)

    candidates: list[CacheCleanupCandidate] = []
    preserved: list[Path] = []
    seen: set[Path] = set()

    for path in sorted(files):
        if not path.is_absolute():
            raise FastF1CleanupError("Cleanup inventory paths must be absolute.")

        if not path.is_relative_to(directory):
            raise FastF1CleanupError("Cleanup inventory escapes the cache directory.")

        relative_path = path.relative_to(directory)

        if ".." in relative_path.parts:
            raise FastF1CleanupError("Unsafe cleanup inventory path.")

        if relative_path in seen:
            raise FastF1CleanupError("Duplicate cleanup inventory entry.")

        seen.add(relative_path)

        ensure_safe_ancestry(path)
        ensure_regular_file(path)

        kind = classify_cache_file(relative_path)

        selected = kind == CacheFileKind.STAGE_TWO or (
            deep
            and kind
            in {
                CacheFileKind.HTTP_DATABASE,
                CacheFileKind.HTTP_SIDECAR,
            }
        )

        if not selected:
            preserved.append(relative_path)
            continue

        candidates.append(
            _capture_candidate(
                directory,
                path,
                kind,
            )
        )

    return CacheCleanupPlan(
        directory=directory,
        deep=deep,
        candidates=tuple(candidates),
        preserved_files=tuple(preserved),
    )


def validate_cleanup_candidate(
    directory: Path,
    candidate: CacheCleanupCandidate,
) -> Path:
    """Revalidate a candidate immediately before deletion."""

    relative_path = candidate.relative_path

    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise FastF1CleanupError("Unsafe cleanup candidate path.")

    path = directory / relative_path

    if not path.is_relative_to(directory):
        raise FastF1CleanupError("Cleanup candidate escapes the cache directory.")

    actual_kind = classify_cache_file(relative_path)

    if actual_kind == CacheFileKind.UNKNOWN or actual_kind != candidate.kind:
        raise FastF1CleanupError("Cleanup candidate classification changed.")

    current = _capture_candidate(
        directory,
        path,
        actual_kind,
    )

    if current != candidate:
        raise FastF1CleanupError("Cleanup candidate changed after planning.")

    return path
