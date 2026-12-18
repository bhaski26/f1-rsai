from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from f1_rsai.data.fastf1_snapshot_errors import (
    FastF1SnapshotCatalogError,
    FastF1SnapshotMissingError,
    FastF1SnapshotSelectionError,
    FastF1SnapshotStorageError,
)
from f1_rsai.data.filesystem_safety import (
    FilesystemSafetyError,
    ensure_regular_file,
    ensure_safe_ancestry,
    normalize_directory_path,
)

__all__ = [
    "FastF1SnapshotCatalog",
    "FastF1SnapshotCatalogError",
    "FastF1SnapshotReference",
    "SnapshotSelection",
    "SnapshotSelectionMode",
    "normalize_timestamp",
    "validate_race_identity",
]

SNAPSHOT_NAME_PATTERN = re.compile(r"retrieved_(\d{8}T\d{12}Z)")

SNAPSHOT_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%S%fZ"


class SnapshotSelectionMode(StrEnum):
    """Supported historical snapshot selection policies."""

    LATEST = "latest"
    EXACT = "exact"
    AS_OF = "as_of"


def normalize_timestamp(value: datetime) -> datetime:
    """Validate and normalize an aware timestamp to UTC."""

    if not isinstance(value, datetime):
        raise FastF1SnapshotSelectionError("Snapshot timestamp must be a datetime.")

    if value.tzinfo is None or value.utcoffset() is None:
        raise FastF1SnapshotSelectionError("Snapshot timestamp must be timezone-aware.")

    return value.astimezone(UTC)


def validate_race_identity(
    season: int,
    round_number: int,
) -> None:
    """Validate the historical race identifier."""

    if type(season) is not int or not 2018 <= season <= 9999:
        raise FastF1SnapshotSelectionError("Invalid FastF1 season.")

    if type(round_number) is not int or round_number < 1:
        raise FastF1SnapshotSelectionError("Invalid race round.")


@dataclass(frozen=True, slots=True)
class SnapshotSelection:
    """Immutable snapshot selection policy."""

    mode: SnapshotSelectionMode = SnapshotSelectionMode.LATEST
    timestamp: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, SnapshotSelectionMode):
            raise FastF1SnapshotSelectionError("Invalid snapshot selection mode.")

        if self.mode is SnapshotSelectionMode.LATEST:
            if self.timestamp is not None:
                raise FastF1SnapshotSelectionError("Latest selection does not accept a timestamp.")

            return

        if self.timestamp is None:
            raise FastF1SnapshotSelectionError("Snapshot selection requires a timestamp.")

        object.__setattr__(
            self,
            "timestamp",
            normalize_timestamp(self.timestamp),
        )


@dataclass(frozen=True, slots=True)
class FastF1SnapshotReference:
    """Filesystem reference to a published race snapshot."""

    season: int
    round_number: int
    retrieved_at: datetime
    directory: Path

    @property
    def race_key(self) -> str:
        return f"{self.season}_{self.round_number}_race"

    @property
    def snapshot_name(self) -> str:
        return self.directory.name

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"


class FastF1SnapshotCatalog:
    """Discover and select published historical snapshots."""

    def __init__(
        self,
        raw_dir: str | Path,
    ) -> None:
        try:
            self.raw_dir = normalize_directory_path(raw_dir)

        except (
            FilesystemSafetyError,
            OSError,
            RuntimeError,
        ) as exc:
            raise FastF1SnapshotStorageError("Invalid snapshot catalog directory.") from exc

    def race_directory(
        self,
        season: int,
        round_number: int,
    ) -> Path:
        validate_race_identity(
            season,
            round_number,
        )

        return self.raw_dir / f"{season}_{round_number}_race"

    @staticmethod
    def _parse_timestamp(name: str) -> datetime | None:
        match = SNAPSHOT_NAME_PATTERN.fullmatch(name)

        if match is None:
            return None

        try:
            return datetime.strptime(
                match.group(1),
                SNAPSHOT_TIMESTAMP_FORMAT,
            ).replace(tzinfo=UTC)

        except ValueError as exc:
            raise FastF1SnapshotStorageError("Invalid published snapshot timestamp.") from exc

    def discover(
        self,
        season: int,
        round_number: int,
    ) -> tuple[FastF1SnapshotReference, ...]:
        """Return published snapshots in chronological order."""

        race_dir = self.race_directory(
            season,
            round_number,
        )

        try:
            ensure_safe_ancestry(race_dir)

            if not race_dir.exists():
                return ()

            if not race_dir.is_dir():
                raise FastF1SnapshotStorageError("Race snapshot path is not a directory.")

            references = []

            for entry in sorted(
                race_dir.iterdir(),
                key=lambda path: path.name,
            ):
                retrieved_at = self._parse_timestamp(entry.name)

                if retrieved_at is None:
                    continue

                ensure_safe_ancestry(entry)

                if not entry.is_dir():
                    raise FastF1SnapshotStorageError("Published snapshot is not a directory.")

                ensure_regular_file(entry / "manifest.json")

                references.append(
                    FastF1SnapshotReference(
                        season=season,
                        round_number=round_number,
                        retrieved_at=retrieved_at,
                        directory=entry,
                    )
                )

            return tuple(
                sorted(
                    references,
                    key=lambda reference: reference.retrieved_at,
                )
            )

        except (
            FilesystemSafetyError,
            OSError,
        ) as exc:
            raise FastF1SnapshotStorageError("Unable to safely discover race snapshots.") from exc

    def select(
        self,
        season: int,
        round_number: int,
        selection: SnapshotSelection | None = None,
    ) -> FastF1SnapshotReference:
        """Select a snapshot using a deterministic policy."""

        if selection is None:
            selection = SnapshotSelection()

        if not isinstance(selection, SnapshotSelection):
            raise FastF1SnapshotSelectionError("Invalid snapshot selection policy.")

        references = self.discover(
            season,
            round_number,
        )

        if not references:
            raise FastF1SnapshotMissingError("No published snapshots exist for the requested race.")

        if selection.mode is SnapshotSelectionMode.LATEST:
            return references[-1]

        timestamp = selection.timestamp

        if timestamp is None:
            raise FastF1SnapshotSelectionError("Snapshot selection timestamp is unavailable.")

        if selection.mode is SnapshotSelectionMode.EXACT:
            for reference in references:
                if reference.retrieved_at == timestamp:
                    return reference

            raise FastF1SnapshotMissingError(
                "No snapshot matches the requested retrieval timestamp."
            )

        eligible = [reference for reference in references if reference.retrieved_at <= timestamp]

        if not eligible:
            raise FastF1SnapshotMissingError(
                "No snapshot exists at or before the requested cutoff."
            )

        return eligible[-1]
