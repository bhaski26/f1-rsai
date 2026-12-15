from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from f1_rsai.data.fastf1_storage import (
    build_race_key,
    create_race_lock,
    is_staging_directory,
)


class FastF1RecoveryError(RuntimeError):
    """Raised when snapshot recovery fails."""


@dataclass(frozen=True, slots=True)
class FastF1RecoveryReport:
    """Describe temporary snapshot recovery results."""

    season: int
    round: int
    race_directory: Path
    abandoned_directories: tuple[Path, ...]
    removed_directories: tuple[Path, ...]
    dry_run: bool

    @property
    def abandoned_count(self) -> int:
        return len(self.abandoned_directories)

    @property
    def removed_count(self) -> int:
        return len(self.removed_directories)


class FastF1SnapshotRecovery:
    """Inspect and recover abandoned snapshot staging directories."""

    def __init__(
        self,
        raw_dir: Path | str = "data/raw/fastf1",
    ) -> None:
        self.raw_dir = Path(raw_dir).resolve()

    def recover(
        self,
        season: int,
        round_number: int,
        *,
        dry_run: bool = True,
    ) -> FastF1RecoveryReport:
        """Detect or remove abandoned staging directories.

        Recovery must share the same race lock as every
        snapshot writer.
        """

        race_key = build_race_key(
            season,
            round_number,
        )

        race_dir = self.raw_dir / race_key

        if not race_dir.exists():
            return FastF1RecoveryReport(
                season=season,
                round=round_number,
                race_directory=race_dir,
                abandoned_directories=(),
                removed_directories=(),
                dry_run=dry_run,
            )

        if race_dir.is_symlink() or not race_dir.is_dir():
            raise FastF1RecoveryError(f"Unsafe race directory: {race_dir}")

        try:
            with create_race_lock(race_dir):
                abandoned = tuple(
                    sorted(path for path in race_dir.iterdir() if is_staging_directory(path))
                )

                removed: list[Path] = []

                if not dry_run:
                    for path in abandoned:
                        if not is_staging_directory(path):
                            raise FastF1RecoveryError(f"Unsafe recovery target: {path}")

                        shutil.rmtree(path)

                        removed.append(path)

                return FastF1RecoveryReport(
                    season=season,
                    round=round_number,
                    race_directory=race_dir,
                    abandoned_directories=abandoned,
                    removed_directories=tuple(removed),
                    dry_run=dry_run,
                )

        except FastF1RecoveryError:
            raise

        except Exception as exc:
            raise FastF1RecoveryError(f"Snapshot recovery failed: {race_key}") from exc
