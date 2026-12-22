from __future__ import annotations

from collections.abc import Hashable, Iterable

from pydantic import model_validator

from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalPitStop,
    CanonicalRaceControlEvent,
    CanonicalRaceLap,
    CanonicalRaceModel,
    CanonicalRaceRecord,
    CanonicalRaceResult,
    CanonicalSessionMetadata,
    CanonicalTyreStint,
    CanonicalWeatherObservation,
    SessionIdentity,
)


def _require_unique(
    values: Iterable[Hashable],
    description: str,
) -> None:
    seen: set[Hashable] = set()

    for value in values:
        if value in seen:
            raise ValueError(f"Duplicate {description}: {value!r}")

        seen.add(value)


class CanonicalRaceDataset(CanonicalRaceModel):
    metadata: CanonicalSessionMetadata

    drivers: tuple[CanonicalDriverEntry, ...] = ()

    laps: tuple[CanonicalRaceLap, ...] = ()

    weather: tuple[CanonicalWeatherObservation, ...] = ()

    race_control_events: tuple[CanonicalRaceControlEvent, ...] = ()

    results: tuple[CanonicalRaceResult, ...] = ()

    tyre_stints: tuple[CanonicalTyreStint, ...] = ()

    pit_stops: tuple[CanonicalPitStop, ...] = ()

    @property
    def session(self) -> SessionIdentity:
        return self.metadata.session

    @property
    def lap_count(self) -> int:
        return len(self.laps)

    @property
    def driver_count(self) -> int:
        return len(self.drivers)

    @property
    def observed_driver_count(self) -> int:
        return len({lap.driver_id for lap in self.laps})

    @property
    def maximum_lap_number(self) -> int:
        return max(
            (lap.lap_number for lap in self.laps),
            default=0,
        )

    @property
    def records(
        self,
    ) -> tuple[CanonicalRaceRecord, ...]:
        return (
            self.metadata,
            *self.drivers,
            *self.laps,
            *self.weather,
            *self.race_control_events,
            *self.results,
            *self.tyre_stints,
            *self.pit_stops,
        )

    @model_validator(mode="after")
    def validate_dataset(
        self,
    ) -> CanonicalRaceDataset:
        for record in self.records:
            if record.session != self.session:
                raise ValueError("Dataset contains a record " "from another session.")

        _require_unique(
            (driver.driver_id for driver in self.drivers),
            "driver identity",
        )

        _require_unique(
            (driver.driver_number for driver in self.drivers),
            "driver number",
        )

        _require_unique(
            (lap.lap_key for lap in self.laps),
            "lap identity",
        )

        _require_unique(
            (observation.observation_seconds for observation in self.weather),
            "weather timestamp",
        )

        _require_unique(
            (event.event_id for event in self.race_control_events),
            "race control event identity",
        )

        _require_unique(
            (result.driver_id for result in self.results),
            "race result identity",
        )

        _require_unique(
            ((stint.driver_id, stint.stint_number) for stint in self.tyre_stints),
            "tyre stint identity",
        )

        _require_unique(
            ((stop.driver_id, stop.stop_number) for stop in self.pit_stops),
            "pit stop identity",
        )

        driver_numbers = {driver.driver_id: driver.driver_number for driver in self.drivers}

        for lap in self.laps:
            expected = driver_numbers.get(lap.driver_id)

            if (
                expected is not None
                and lap.driver_number is not None
                and expected != lap.driver_number
            ):
                raise ValueError("Lap driver number conflicts " "with driver inventory.")

        for result in self.results:
            expected = driver_numbers.get(result.driver_id)

            if (
                expected is not None
                and result.driver_number is not None
                and expected != result.driver_number
            ):
                raise ValueError("Result driver number conflicts " "with driver inventory.")

        return self

    def coverage_summary(
        self,
    ) -> dict[str, int]:
        return {
            "drivers": len(self.drivers),
            "observed_drivers": (self.observed_driver_count),
            "laps": len(self.laps),
            "weather_observations": len(self.weather),
            "race_control_events": len(self.race_control_events),
            "results": len(self.results),
            "tyre_stints": len(self.tyre_stints),
            "pit_stops": len(self.pit_stops),
            "maximum_lap_number": (self.maximum_lap_number),
            "missing_lap_times": sum(lap.lap_time_seconds is None for lap in self.laps),
        }


class CanonicalMultiRaceDataset(CanonicalRaceModel):
    races: tuple[CanonicalRaceDataset, ...]

    @model_validator(mode="after")
    def validate_races(
        self,
    ) -> CanonicalMultiRaceDataset:
        if not self.races:
            raise ValueError("Multi-race dataset cannot be empty.")

        _require_unique(
            (race.session.session_key for race in self.races),
            "session identity",
        )

        return self

    @property
    def race_count(self) -> int:
        return len({race.session.race.race_key for race in self.races})

    @property
    def session_count(self) -> int:
        return len(self.races)

    @property
    def seasons(self) -> tuple[int, ...]:
        return tuple(sorted({race.session.race.season for race in self.races}))

    @property
    def total_laps(self) -> int:
        return sum(race.lap_count for race in self.races)

    def chronological_sessions(
        self,
    ) -> tuple[CanonicalRaceDataset, ...]:
        return tuple(
            sorted(
                self.races,
                key=lambda race: (
                    race.session.race.season,
                    race.session.race.round_number,
                    race.session.session_type.value,
                ),
            )
        )

    def coverage_summary(
        self,
    ) -> dict[str, object]:
        return {
            "races": self.race_count,
            "sessions": self.session_count,
            "seasons": self.seasons,
            "total_laps": self.total_laps,
            "drivers": sum(race.driver_count for race in self.races),
            "weather_observations": sum(len(race.weather) for race in self.races),
            "race_control_events": sum(len(race.race_control_events) for race in self.races),
            "tyre_stints": sum(len(race.tyre_stints) for race in self.races),
            "pit_stops": sum(len(race.pit_stops) for race in self.races),
        }
