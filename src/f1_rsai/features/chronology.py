from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from f1_rsai.data.canonical import CanonicalLapRecord


@dataclass(frozen=True, slots=True)
class LapObservationGroup:
    """All canonical observations for one logical driver lap."""

    lap_number: int
    observations: tuple[CanonicalLapRecord, ...]


@dataclass(frozen=True, slots=True)
class RaceDriverObservationGroup:
    """Chronologically ordered observations for one race-driver."""

    season: int
    round: int
    driver_id: str
    laps: tuple[LapObservationGroup, ...]


def group_chronological_observations(
    records: Sequence[CanonicalLapRecord],
) -> tuple[RaceDriverObservationGroup, ...]:
    """Group canonical observations by race, driver and lap.

    Race-driver groups are sorted by season, round and driver ID.

    Lap groups are sorted by ascending lap number.

    Duplicate observations are preserved for subsequent eligibility
    evaluation. Missing laps are not synthesized, and observations
    are not filtered according to their quality flags or lap times.

    The original input sequence and canonical records are not modified.
    """

    grouped: dict[
        tuple[int, int, str],
        dict[int, list[CanonicalLapRecord]],
    ] = {}

    for record in records:
        group_key = (
            record.season,
            record.round,
            record.driver_id,
        )

        driver_laps = grouped.setdefault(
            group_key,
            {},
        )

        lap_observations = driver_laps.setdefault(
            record.lap_number,
            [],
        )

        lap_observations.append(record)

    chronological_groups: list[RaceDriverObservationGroup] = []

    for group_key in sorted(grouped):
        season, race_round, driver_id = group_key

        driver_laps = grouped[group_key]

        chronological_laps = tuple(
            LapObservationGroup(
                lap_number=lap_number,
                observations=tuple(driver_laps[lap_number]),
            )
            for lap_number in sorted(driver_laps)
        )

        chronological_groups.append(
            RaceDriverObservationGroup(
                season=season,
                round=race_round,
                driver_id=driver_id,
                laps=chronological_laps,
            )
        )

    return tuple(chronological_groups)
