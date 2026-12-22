from __future__ import annotations

import math
from collections.abc import Hashable
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalPitStop,
    CanonicalRaceControlEvent,
    CanonicalRaceLap,
    CanonicalRaceResult,
    CanonicalSessionMetadata,
    CanonicalTyreStint,
    CanonicalWeatherObservation,
    RaceControlCategory,
    RaceDataQuality,
    RaceIdentity,
    RaceSourceProvenance,
    SessionIdentity,
    SessionType,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalRaceDataset,
)


class FastF1CanonicalTransformationError(ValueError):
    """Raised when FastF1 data cannot be transformed safely."""


def _missing(value: Any) -> bool:
    if value is None:
        return True

    return bool(pd.isna(value))


def _text(value: Any) -> str | None:
    if _missing(value):
        return None

    result = str(value).strip()
    return result or None


def _number(value: Any) -> float | None:
    if _missing(value):
        return None

    if isinstance(value, bool):
        raise FastF1CanonicalTransformationError("Boolean supplied as a numeric value.")

    result = float(value)

    if not math.isfinite(result):
        raise FastF1CanonicalTransformationError("Non-finite numeric value.")

    return result


def _integer(value: Any) -> int | None:
    number = _number(value)

    if number is None:
        return None

    if not number.is_integer():
        raise FastF1CanonicalTransformationError(f"Expected an integer, received {value!r}.")

    return int(number)


def _required_integer(
    value: Any,
    description: str,
) -> int:
    result = _integer(value)

    if result is None:
        raise FastF1CanonicalTransformationError(f"Missing {description}.")

    return result


def _seconds(value: Any) -> float | None:
    if _missing(value):
        return None

    if isinstance(value, (int, float)):
        return _number(value)

    result = float(pd.Timedelta(value).total_seconds())

    if not math.isfinite(result):
        raise FastF1CanonicalTransformationError("Non-finite duration.")

    return result


def _nonnegative_result_seconds(value: Any) -> float | None:
    result = _seconds(value)

    if result is not None and result < 0:
        return None

    return result


def _positive_seconds(value: Any) -> float | None:
    result = _seconds(value)

    if result is not None and result <= 0:
        return None

    return result


def _boolean(value: Any) -> bool | None:
    if _missing(value):
        return None

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized == "true":
            return True

        if normalized == "false":
            return False

        raise FastF1CanonicalTransformationError(f"Invalid Boolean value: {value!r}.")

    if value == 1:
        return True

    if value == 0:
        return False

    raise FastF1CanonicalTransformationError(f"Invalid Boolean value: {value!r}.")


def _utc_timestamp(value: Any) -> datetime | None:
    if _missing(value):
        return None

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")

    return timestamp.to_pydatetime().astimezone(UTC)


def _compound(value: Any) -> TyreCompound:
    text = _text(value)

    if text is None:
        return TyreCompound.UNKNOWN

    try:
        return TyreCompound(text.lower())
    except ValueError:
        return TyreCompound.UNKNOWN


def _driver_number(value: Any) -> int:
    number = _required_integer(
        value,
        "driver number",
    )

    if number < 0:
        raise FastF1CanonicalTransformationError("Driver number cannot be negative.")

    return number


def _driver_identity(
    row: dict[Hashable, Any],
    number: int,
) -> str:
    return _text(row.get("DriverId")) or _text(row.get("Abbreviation")) or f"number:{number}"


def _category(
    value: Any,
    message: str,
) -> RaceControlCategory:
    category = (_text(value) or "").upper()
    normalized = message.upper()

    if "VIRTUAL SAFETY CAR" in normalized or category == "VSC":
        return RaceControlCategory.VIRTUAL_SAFETY_CAR

    if "SAFETY CAR" in normalized or category == "SAFETYCAR":
        return RaceControlCategory.SAFETY_CAR

    if category == "FLAG":
        return RaceControlCategory.FLAG

    if category == "TRACKSTATUS":
        return RaceControlCategory.TRACK_STATUS

    if "PENALTY" in normalized:
        return RaceControlCategory.PENALTY

    if "INCIDENT" in normalized or "COLLISION" in normalized:
        return RaceControlCategory.INCIDENT

    return RaceControlCategory.OTHER


class FastF1CanonicalTransformer:
    """Transform validated FastF1 tables into canonical records."""

    def __init__(
        self,
        *,
        season: int,
        round_number: int,
        retrieved_at: datetime,
        provider_version: str,
        manifest_sha256: str | None = None,
    ) -> None:
        self.session = SessionIdentity(
            race=RaceIdentity(
                season=season,
                round_number=round_number,
            ),
            session_type=SessionType.RACE,
        )

        self.retrieved_at = retrieved_at
        self.provider_version = provider_version
        self.manifest_sha256 = manifest_sha256

        self._provenance("metadata")

    def _provenance(
        self,
        record_id: str,
    ) -> RaceSourceProvenance:
        return RaceSourceProvenance(
            source="fastf1",
            source_record_id=(f"{self.session.session_key}:{record_id}"),
            retrieved_at=self.retrieved_at,
            provider_version=self.provider_version,
            snapshot_manifest_sha256=self.manifest_sha256,
        )

    def _drivers(
        self,
        results: pd.DataFrame,
        laps: pd.DataFrame,
    ) -> tuple[CanonicalDriverEntry, ...]:
        drivers: dict[int, CanonicalDriverEntry] = {}

        for row in results.to_dict("records"):
            number = _driver_number(row.get("DriverNumber"))

            if number in drivers:
                raise FastF1CanonicalTransformationError(f"Duplicate driver number: {number}.")

            drivers[number] = CanonicalDriverEntry(
                session=self.session,
                provenance=self._provenance(f"driver:{number}"),
                driver_id=_driver_identity(
                    row,
                    number,
                ),
                driver_number=number,
                abbreviation=_text(row.get("Abbreviation")),
                first_name=_text(row.get("FirstName")),
                last_name=_text(row.get("LastName")),
                constructor_id=_text(row.get("TeamId")),
                constructor_name=_text(row.get("TeamName")),
            )

        for row in laps.to_dict("records"):
            number = _driver_number(row.get("DriverNumber"))

            if number in drivers:
                continue

            abbreviation = _text(row.get("Driver"))

            drivers[number] = CanonicalDriverEntry(
                session=self.session,
                provenance=self._provenance(f"driver-from-laps:{number}"),
                quality_flag=RaceDataQuality.DERIVED,
                driver_id=(abbreviation or f"number:{number}"),
                driver_number=number,
                abbreviation=abbreviation,
                constructor_name=_text(row.get("Team")),
            )

        return tuple(drivers[number] for number in sorted(drivers))

    def _laps(
        self,
        frame: pd.DataFrame,
        drivers: dict[int, CanonicalDriverEntry],
    ) -> tuple[CanonicalRaceLap, ...]:
        records: list[CanonicalRaceLap] = []

        for row in frame.to_dict("records"):
            number = _driver_number(row.get("DriverNumber"))

            lap_number = _required_integer(
                row.get("LapNumber"),
                "lap number",
            )

            lap_time = _positive_seconds(row.get("LapTime"))

            accurate = _boolean(row.get("IsAccurate"))

            deleted = _boolean(row.get("Deleted"))

            quality = RaceDataQuality.VALID

            if lap_time is None:
                quality = RaceDataQuality.MISSING
            elif accurate is False or deleted is True:
                quality = RaceDataQuality.SUSPECT

            records.append(
                CanonicalRaceLap(
                    session=self.session,
                    provenance=self._provenance(f"lap:{number}:{lap_number}"),
                    quality_flag=quality,
                    driver_id=drivers[number].driver_id,
                    driver_number=number,
                    lap_number=lap_number,
                    lap_start_seconds=_seconds(row.get("LapStartTime")),
                    lap_end_seconds=_seconds(row.get("Time")),
                    lap_time_seconds=lap_time,
                    sector_1_seconds=_positive_seconds(row.get("Sector1Time")),
                    sector_2_seconds=_positive_seconds(row.get("Sector2Time")),
                    sector_3_seconds=_positive_seconds(row.get("Sector3Time")),
                    position=_integer(row.get("Position")),
                    stint_number=_integer(row.get("Stint")),
                    compound=_compound(row.get("Compound")),
                    tyre_age_laps=_integer(row.get("TyreLife")),
                    fresh_tyre=_boolean(row.get("FreshTyre")),
                    pit_in_seconds=_seconds(row.get("PitInTime")),
                    pit_out_seconds=_seconds(row.get("PitOutTime")),
                    track_status=_text(row.get("TrackStatus")),
                    is_accurate=accurate,
                    is_deleted=deleted,
                    deleted_reason=_text(row.get("DeletedReason")),
                )
            )

        return tuple(
            sorted(
                records,
                key=lambda lap: (
                    lap.driver_id,
                    lap.lap_number,
                ),
            )
        )

    def _weather(
        self,
        frame: pd.DataFrame,
    ) -> tuple[CanonicalWeatherObservation, ...]:
        records: list[CanonicalWeatherObservation] = []

        for index, row in enumerate(frame.to_dict("records")):
            timestamp = _seconds(row.get("Time"))

            if timestamp is None:
                raise FastF1CanonicalTransformationError("Weather observation has no timestamp.")

            records.append(
                CanonicalWeatherObservation(
                    session=self.session,
                    provenance=self._provenance(f"weather:{index}"),
                    observation_seconds=timestamp,
                    air_temperature_celsius=_number(row.get("AirTemp")),
                    track_temperature_celsius=_number(row.get("TrackTemp")),
                    humidity_percent=_number(row.get("Humidity")),
                    pressure_hpa=_number(row.get("Pressure")),
                    rainfall=_boolean(row.get("Rainfall")),
                    wind_direction_degrees=_number(row.get("WindDirection")),
                    wind_speed_mps=_number(row.get("WindSpeed")),
                )
            )

        return tuple(
            sorted(
                records,
                key=lambda record: (record.observation_seconds),
            )
        )

    def _race_control(
        self,
        frame: pd.DataFrame,
    ) -> tuple[CanonicalRaceControlEvent, ...]:
        records: list[CanonicalRaceControlEvent] = []

        for index, row in enumerate(frame.to_dict("records")):
            message = _text(row.get("Message"))

            if message is None:
                raise FastF1CanonicalTransformationError("Race control event has no message.")

            event_at = _utc_timestamp(row.get("Time"))

            if event_at is None:
                raise FastF1CanonicalTransformationError("Race control event has no timestamp.")

            records.append(
                CanonicalRaceControlEvent(
                    session=self.session,
                    provenance=self._provenance(f"race-control:{index}"),
                    event_id=(f"{self.session.session_key}:{index}"),
                    event_at=event_at,
                    category=_category(
                        row.get("Category"),
                        message,
                    ),
                    message=message,
                    flag=_text(row.get("Flag")),
                    scope=_text(row.get("Scope")),
                    sector=_integer(row.get("Sector")),
                    driver_number=_integer(row.get("RacingNumber")),
                    lap_number=_integer(row.get("Lap")),
                )
            )

        return tuple(records)

    def _results(
        self,
        frame: pd.DataFrame,
        drivers: dict[int, CanonicalDriverEntry],
    ) -> tuple[CanonicalRaceResult, ...]:
        records: list[CanonicalRaceResult] = []

        for row in frame.to_dict("records"):
            number = _driver_number(row.get("DriverNumber"))

            records.append(
                CanonicalRaceResult(
                    session=self.session,
                    provenance=self._provenance(f"result:{number}"),
                    driver_id=drivers[number].driver_id,
                    driver_number=number,
                    finishing_position=_integer(row.get("Position")),
                    classified_position=_text(row.get("ClassifiedPosition")),
                    grid_position=_integer(row.get("GridPosition")),
                    completed_laps=_integer(row.get("Laps")),
                    race_time_seconds=(
                        _positive_seconds(row.get("Time"))
                        if _integer(row.get("Position")) == 1
                        else None
                    ),
                    provider_result_time_seconds=(_nonnegative_result_seconds(row.get("Time"))),
                    gap_to_winner_seconds=(
                        _nonnegative_result_seconds(row.get("Time"))
                        if (_integer(row.get("Position")) or 0) > 1
                        and (_text(row.get("Status")) or "").casefold() == "finished"
                        else None
                    ),
                    points=_number(row.get("Points")),
                    status=_text(row.get("Status")),
                )
            )

        return tuple(
            sorted(
                records,
                key=lambda result: result.driver_id,
            )
        )

    def _tyre_stints(
        self,
        laps: tuple[CanonicalRaceLap, ...],
    ) -> tuple[CanonicalTyreStint, ...]:
        groups: dict[
            tuple[str, int],
            list[CanonicalRaceLap],
        ] = {}

        for lap in laps:
            if lap.stint_number is None:
                continue

            key = (
                lap.driver_id,
                lap.stint_number,
            )

            groups.setdefault(key, []).append(lap)

        records: list[CanonicalTyreStint] = []

        for (driver_id, stint_number), group in sorted(groups.items()):
            ordered = sorted(
                group,
                key=lambda lap: lap.lap_number,
            )

            first = ordered[0]
            last = ordered[-1]

            compounds = {
                lap.compound for lap in ordered if lap.compound is not TyreCompound.UNKNOWN
            }

            quality = RaceDataQuality.DERIVED

            if len(compounds) == 1:
                compound: TyreCompound = next(iter(compounds))
            else:
                compound = TyreCompound.UNKNOWN

                if len(compounds) > 1:
                    quality = RaceDataQuality.CONFLICTING

            initial_age = first.tyre_age_laps
            final_age = last.tyre_age_laps

            if initial_age is not None and final_age is not None and final_age < initial_age:
                initial_age = None
                final_age = None
                quality = RaceDataQuality.CONFLICTING

            records.append(
                CanonicalTyreStint(
                    session=self.session,
                    provenance=self._provenance(f"stint:{driver_id}:{stint_number}"),
                    quality_flag=quality,
                    driver_id=driver_id,
                    stint_number=stint_number,
                    compound=compound,
                    first_lap=first.lap_number,
                    last_lap=last.lap_number,
                    initial_tyre_age_laps=initial_age,
                    final_tyre_age_laps=final_age,
                    fresh_tyre=first.fresh_tyre,
                )
            )

        return tuple(records)

    def _pit_stops(
        self,
        laps: tuple[CanonicalRaceLap, ...],
    ) -> tuple[CanonicalPitStop, ...]:
        groups: dict[
            str,
            list[CanonicalRaceLap],
        ] = {}

        for lap in laps:
            groups.setdefault(
                lap.driver_id,
                [],
            ).append(lap)

        records: list[CanonicalPitStop] = []

        for _, group in sorted(groups.items()):
            events: list[tuple[float, str, CanonicalRaceLap]] = []

            for lap in group:
                if lap.pit_in_seconds is not None:
                    events.append(
                        (
                            lap.pit_in_seconds,
                            "in",
                            lap,
                        )
                    )

                if lap.pit_out_seconds is not None:
                    events.append(
                        (
                            lap.pit_out_seconds,
                            "out",
                            lap,
                        )
                    )

            events.sort(key=lambda event: event[0])

            pending: CanonicalRaceLap | None = None
            stop_number = 0

            def append_stop(
                entry: CanonicalRaceLap,
                exit_lap: CanonicalRaceLap | None,
                number: int,
            ) -> None:
                if entry.pit_in_seconds is None:
                    raise FastF1CanonicalTransformationError("Pit entry has no timestamp.")

                records.append(
                    CanonicalPitStop(
                        session=self.session,
                        provenance=self._provenance(f"pit:{entry.driver_id}:{number}"),
                        quality_flag=(
                            RaceDataQuality.DERIVED
                            if exit_lap is not None
                            else RaceDataQuality.MISSING
                        ),
                        driver_id=entry.driver_id,
                        stop_number=number,
                        pit_in_lap=entry.lap_number,
                        pit_out_lap=(exit_lap.lap_number if exit_lap is not None else None),
                        pit_in_seconds=entry.pit_in_seconds,
                        pit_out_seconds=(
                            exit_lap.pit_out_seconds if exit_lap is not None else None
                        ),
                        incoming_compound=entry.compound,
                        outgoing_compound=(
                            exit_lap.compound if exit_lap is not None else TyreCompound.UNKNOWN
                        ),
                    )
                )

            for _, event_type, lap in events:
                if event_type == "in":
                    if pending is not None:
                        stop_number += 1

                        append_stop(
                            pending,
                            None,
                            stop_number,
                        )

                    pending = lap
                    continue

                if pending is None:
                    continue

                if (
                    lap.lap_number < pending.lap_number
                    or lap.pit_out_seconds is None
                    or pending.pit_in_seconds is None
                    or lap.pit_out_seconds <= pending.pit_in_seconds
                ):
                    continue

                stop_number += 1

                append_stop(
                    pending,
                    lap,
                    stop_number,
                )

                pending = None

            if pending is not None:
                stop_number += 1

                append_stop(
                    pending,
                    None,
                    stop_number,
                )

        return tuple(records)

    def transform(
        self,
        *,
        event_name: str,
        session_name: str,
        session_date: datetime | None,
        laps: pd.DataFrame,
        weather: pd.DataFrame,
        race_control_messages: pd.DataFrame,
        results: pd.DataFrame,
    ) -> CanonicalRaceDataset:
        metadata = CanonicalSessionMetadata(
            session=self.session,
            provenance=self._provenance("metadata"),
            event_name=event_name,
            session_name=session_name,
            scheduled_at=_utc_timestamp(session_date),
        )

        drivers = self._drivers(
            results,
            laps,
        )

        driver_lookup = {driver.driver_number: driver for driver in drivers}

        canonical_laps = self._laps(
            laps,
            driver_lookup,
        )

        return CanonicalRaceDataset(
            metadata=metadata,
            drivers=drivers,
            laps=canonical_laps,
            weather=self._weather(weather),
            race_control_events=self._race_control(race_control_messages),
            results=self._results(
                results,
                driver_lookup,
            ),
            tyre_stints=self._tyre_stints(canonical_laps),
            pit_stops=self._pit_stops(canonical_laps),
        )
