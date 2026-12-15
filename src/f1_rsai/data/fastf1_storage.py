from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

from filelock import FileLock

FASTF1_RAW_SCHEMA_VERSION = "1.0.0"

FASTF1_TABLE_FILES: Mapping[str, str] = MappingProxyType(
    {
        "laps": "laps.parquet",
        "weather": "weather.parquet",
        "race_control_messages": "race_control_messages.parquet",
        "results": "results.parquet",
    }
)

SNAPSHOT_LOCK_TIMEOUT_SECONDS = 60.0

_STAGING_PATTERN = re.compile(r"^\.retrieved_\d{8}T\d{12}Z_[A-Za-z0-9_-]+$")


def calculate_sha256(path: Path) -> str:
    """Calculate a file checksum using bounded memory."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def build_race_key(
    season: int,
    round_number: int,
) -> str:
    """Build the canonical historical race directory name."""

    if type(season) is not int or season < 2018:
        raise ValueError("Invalid season.")

    if type(round_number) is not int or round_number < 1:
        raise ValueError("Invalid race round.")

    return f"{season}_{round_number}_race"


def build_snapshot_name(
    retrieved_at: datetime,
) -> str:
    """Build a deterministic UTC acquisition directory name."""

    if retrieved_at.utcoffset() is None:
        raise ValueError("Retrieval timestamp must be timezone-aware.")

    timestamp = retrieved_at.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    return f"retrieved_{timestamp}"


def create_race_lock(
    race_dir: Path,
) -> FileLock:
    """Create an interprocess lock for a race directory."""

    return FileLock(
        str(race_dir / ".snapshot.lock"),
        timeout=SNAPSHOT_LOCK_TIMEOUT_SECONDS,
    )


def is_staging_directory(
    path: Path,
) -> bool:
    """Identify temporary directories created by ingestion."""

    return (
        not path.is_symlink()
        and path.is_dir()
        and _STAGING_PATTERN.fullmatch(path.name) is not None
    )
