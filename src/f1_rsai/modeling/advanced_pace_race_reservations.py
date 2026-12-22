from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from f1_rsai.modeling.advanced_pace_artifact_contract import (
    AdvancedPaceArtifactConflict,
    AdvancedPaceArtifactError,
    validate_digest,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceRaceReservation:
    season: int

    round_number: int

    protocol_fingerprint: str

    reserved_at: str

    @property
    def race_key(self) -> tuple[int, int]:
        return self.season, self.round_number


class AdvancedPaceRaceReservationStore:
    def __init__(
        self,
        path: Path | str,
    ) -> None:
        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with closing(self._connect()) as connection, connection:
            connection.execute("""
                    CREATE TABLE IF NOT EXISTS
                    historical_test_races (
                        season INTEGER NOT NULL,
                        round_number INTEGER NOT NULL,
                        protocol_fingerprint TEXT NOT NULL,
                        reserved_at TEXT NOT NULL,
                        PRIMARY KEY (
                            season,
                            round_number
                        )
                    )
                    """)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(
            self.path,
            timeout=60,
        )

    def reserve(
        self,
        race_keys: tuple[tuple[int, int], ...],
        *,
        protocol_fingerprint: str,
    ) -> tuple[AdvancedPaceRaceReservation, ...]:
        validate_digest(protocol_fingerprint)

        if not race_keys:
            raise AdvancedPaceArtifactError("Historical test race inventory is empty.")

        if len(set(race_keys)) != len(race_keys):
            raise AdvancedPaceArtifactError("Duplicate historical test race.")

        for season, round_number in race_keys:
            if (
                type(season) is not int
                or season < 1950
                or type(round_number) is not int
                or round_number < 1
            ):
                raise AdvancedPaceArtifactError("Invalid historical test race identity.")

        reserved_at = datetime.now(UTC).isoformat()

        reservations = tuple(
            AdvancedPaceRaceReservation(
                season=season,
                round_number=round_number,
                protocol_fingerprint=(protocol_fingerprint),
                reserved_at=reserved_at,
            )
            for season, round_number in sorted(race_keys)
        )

        try:
            with closing(self._connect()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")

                connection.executemany(
                    """
                        INSERT INTO historical_test_races (
                            season,
                            round_number,
                            protocol_fingerprint,
                            reserved_at
                        )
                        VALUES (?, ?, ?, ?)
                        """,
                    [
                        (
                            item.season,
                            item.round_number,
                            item.protocol_fingerprint,
                            item.reserved_at,
                        )
                        for item in reservations
                    ],
                )

        except sqlite3.IntegrityError as exc:
            raise AdvancedPaceArtifactConflict(
                "One or more historical test races " "have already been reserved."
            ) from exc

        return reservations

    def reservations(
        self,
    ) -> tuple[AdvancedPaceRaceReservation, ...]:
        with closing(self._connect()) as connection:
            rows = connection.execute("""
                SELECT
                    season,
                    round_number,
                    protocol_fingerprint,
                    reserved_at
                FROM historical_test_races
                ORDER BY
                    season,
                    round_number
                """).fetchall()

        return tuple(
            AdvancedPaceRaceReservation(
                season=int(row[0]),
                round_number=int(row[1]),
                protocol_fingerprint=str(row[2]),
                reserved_at=str(row[3]),
            )
            for row in rows
        )
