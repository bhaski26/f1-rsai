from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyString = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
    ),
]

PositiveInteger = Annotated[
    int,
    Field(strict=True, gt=0),
]

NonNegativeInteger = Annotated[
    int,
    Field(strict=True, ge=0),
]

PositiveSeconds = Annotated[
    float,
    Field(gt=0, allow_inf_nan=False),
]

NonNegativeSeconds = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
]

FiniteNumber = Annotated[
    float,
    Field(allow_inf_nan=False),
]

Percentage = Annotated[
    float,
    Field(ge=0, le=100, allow_inf_nan=False),
]


class SessionType(StrEnum):
    RACE = "race"
    SPRINT = "sprint"
    QUALIFYING = "qualifying"
    PRACTICE = "practice"
    SPRINT_QUALIFYING = "sprint_qualifying"


class TyreCompound(StrEnum):
    SOFT = "soft"
    MEDIUM = "medium"
    HARD = "hard"
    INTERMEDIATE = "intermediate"
    WET = "wet"
    UNKNOWN = "unknown"


class RaceDataQuality(StrEnum):
    VALID = "valid"
    MISSING = "missing"
    SUSPECT = "suspect"
    CONFLICTING = "conflicting"
    DERIVED = "derived"
    INTERPOLATED = "interpolated"
    UNAVAILABLE = "unavailable"


class RaceControlCategory(StrEnum):
    FLAG = "flag"
    SAFETY_CAR = "safety_car"
    VIRTUAL_SAFETY_CAR = "virtual_safety_car"
    TRACK_STATUS = "track_status"
    INCIDENT = "incident"
    PENALTY = "penalty"
    OTHER = "other"


class CanonicalRaceModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_default=True,
        allow_inf_nan=False,
    )


class RaceIdentity(CanonicalRaceModel):
    season: Annotated[
        int,
        Field(strict=True, ge=1950),
    ]

    round_number: PositiveInteger

    @property
    def race_key(self) -> str:
        return f"{self.season}_{self.round_number}"


class SessionIdentity(CanonicalRaceModel):
    race: RaceIdentity

    session_type: SessionType = SessionType.RACE

    @property
    def session_key(self) -> str:
        return f"{self.race.race_key}_" f"{self.session_type.value}"


class RaceSourceProvenance(CanonicalRaceModel):
    source: NonEmptyString

    source_record_id: NonEmptyString

    retrieved_at: datetime

    provider_version: NonEmptyString | None = None

    snapshot_manifest_sha256: (
        Annotated[
            str,
            Field(pattern=r"^[0-9a-f]{64}$"),
        ]
        | None
    ) = None

    @field_validator("retrieved_at")
    @classmethod
    def normalize_retrieval_time(
        cls,
        value: datetime,
    ) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Retrieval timestamp must be timezone-aware.")

        return value.astimezone(UTC)


class CanonicalRaceRecord(CanonicalRaceModel):
    session: SessionIdentity

    provenance: RaceSourceProvenance

    quality_flag: RaceDataQuality = RaceDataQuality.VALID


class CanonicalSessionMetadata(CanonicalRaceRecord):
    event_name: NonEmptyString

    session_name: NonEmptyString

    scheduled_at: datetime | None = None

    country: NonEmptyString | None = None

    circuit_name: NonEmptyString | None = None

    circuit_id: NonEmptyString | None = None

    scheduled_laps: PositiveInteger | None = None

    @field_validator("scheduled_at")
    @classmethod
    def normalize_scheduled_time(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        if value is None:
            return None

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Scheduled timestamp must be timezone-aware.")

        return value.astimezone(UTC)


class CanonicalDriverEntry(CanonicalRaceRecord):
    driver_id: NonEmptyString

    driver_number: NonNegativeInteger

    abbreviation: NonEmptyString | None = None

    first_name: NonEmptyString | None = None

    last_name: NonEmptyString | None = None

    constructor_id: NonEmptyString | None = None

    constructor_name: NonEmptyString | None = None


class CanonicalRaceLap(CanonicalRaceRecord):
    driver_id: NonEmptyString

    driver_number: NonNegativeInteger | None = None

    lap_number: PositiveInteger

    lap_start_seconds: NonNegativeSeconds | None = None

    lap_end_seconds: NonNegativeSeconds | None = None

    lap_time_seconds: PositiveSeconds | None = None

    sector_1_seconds: PositiveSeconds | None = None

    sector_2_seconds: PositiveSeconds | None = None

    sector_3_seconds: PositiveSeconds | None = None

    position: PositiveInteger | None = None

    stint_number: PositiveInteger | None = None

    compound: TyreCompound = TyreCompound.UNKNOWN

    tyre_age_laps: NonNegativeInteger | None = None

    fresh_tyre: bool | None = None

    pit_in_seconds: NonNegativeSeconds | None = None

    pit_out_seconds: NonNegativeSeconds | None = None

    track_status: NonEmptyString | None = None

    is_accurate: bool | None = None

    is_deleted: bool | None = None

    deleted_reason: NonEmptyString | None = None

    @property
    def lap_key(self) -> tuple[str, str, int]:
        return (
            self.session.session_key,
            self.driver_id,
            self.lap_number,
        )

    @property
    def is_pit_lap(self) -> bool:
        return self.pit_in_seconds is not None or self.pit_out_seconds is not None

    @model_validator(mode="after")
    def validate_lap_interval(
        self,
    ) -> CanonicalRaceLap:
        if (
            self.lap_start_seconds is not None
            and self.lap_end_seconds is not None
            and self.lap_end_seconds <= self.lap_start_seconds
        ):
            raise ValueError("Lap end must occur after lap start.")

        return self


class CanonicalWeatherObservation(CanonicalRaceRecord):
    observation_seconds: NonNegativeSeconds

    air_temperature_celsius: FiniteNumber | None = None

    track_temperature_celsius: FiniteNumber | None = None

    humidity_percent: Percentage | None = None

    pressure_hpa: (
        Annotated[
            float,
            Field(gt=0, allow_inf_nan=False),
        ]
        | None
    ) = None

    rainfall: bool | None = None

    wind_direction_degrees: (
        Annotated[
            float,
            Field(
                ge=0,
                le=360,
                allow_inf_nan=False,
            ),
        ]
        | None
    ) = None

    wind_speed_mps: NonNegativeSeconds | None = None


class CanonicalRaceControlEvent(CanonicalRaceRecord):
    event_id: NonEmptyString

    event_at: datetime | None = None

    event_seconds: NonNegativeSeconds | None = None

    category: RaceControlCategory

    message: NonEmptyString

    flag: NonEmptyString | None = None

    scope: NonEmptyString | None = None

    sector: PositiveInteger | None = None

    driver_number: NonNegativeInteger | None = None

    lap_number: PositiveInteger | None = None

    @field_validator("event_at")
    @classmethod
    def normalize_event_time(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        if value is None:
            return None

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Event timestamp must be timezone-aware.")

        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_event_time(
        self,
    ) -> CanonicalRaceControlEvent:
        if self.event_at is None and self.event_seconds is None:
            raise ValueError("Race control event requires a timestamp.")

        return self


class CanonicalRaceResult(CanonicalRaceRecord):
    driver_id: NonEmptyString

    driver_number: NonNegativeInteger | None = None

    finishing_position: PositiveInteger | None = None

    classified_position: NonEmptyString | None = None

    grid_position: NonNegativeInteger | None = None

    completed_laps: NonNegativeInteger | None = None

    race_time_seconds: PositiveSeconds | None = None

    provider_result_time_seconds: (
        Annotated[
            float,
            Field(ge=0, allow_inf_nan=False),
        ]
        | None
    ) = None

    gap_to_winner_seconds: (
        Annotated[
            float,
            Field(ge=0, allow_inf_nan=False),
        ]
        | None
    ) = None

    points: (
        Annotated[
            float,
            Field(ge=0, allow_inf_nan=False),
        ]
        | None
    ) = None

    status: NonEmptyString | None = None


class CanonicalTyreStint(CanonicalRaceRecord):
    driver_id: NonEmptyString

    stint_number: PositiveInteger

    compound: TyreCompound

    first_lap: PositiveInteger

    last_lap: PositiveInteger

    initial_tyre_age_laps: NonNegativeInteger | None = None

    final_tyre_age_laps: NonNegativeInteger | None = None

    fresh_tyre: bool | None = None

    @property
    def lap_count(self) -> int:
        return self.last_lap - self.first_lap + 1

    @model_validator(mode="after")
    def validate_stint(
        self,
    ) -> CanonicalTyreStint:
        if self.last_lap < self.first_lap:
            raise ValueError("Stint end precedes stint start.")

        if (
            self.initial_tyre_age_laps is not None
            and self.final_tyre_age_laps is not None
            and self.final_tyre_age_laps < self.initial_tyre_age_laps
        ):
            raise ValueError("Final tyre age precedes initial tyre age.")

        return self


class CanonicalPitStop(CanonicalRaceRecord):
    driver_id: NonEmptyString

    stop_number: PositiveInteger

    pit_in_lap: PositiveInteger

    pit_out_lap: PositiveInteger | None = None

    pit_in_seconds: NonNegativeSeconds

    pit_out_seconds: NonNegativeSeconds | None = None

    incoming_compound: TyreCompound = TyreCompound.UNKNOWN

    outgoing_compound: TyreCompound = TyreCompound.UNKNOWN

    @property
    def pit_lane_elapsed_seconds(
        self,
    ) -> float | None:
        if self.pit_out_seconds is None:
            return None

        return self.pit_out_seconds - self.pit_in_seconds

    @model_validator(mode="after")
    def validate_pit_stop(
        self,
    ) -> CanonicalPitStop:
        if self.pit_out_lap is not None and self.pit_out_lap < self.pit_in_lap:
            raise ValueError("Pit exit lap precedes pit entry lap.")

        if self.pit_out_seconds is not None and self.pit_out_seconds <= self.pit_in_seconds:
            raise ValueError("Pit exit must occur after pit entry.")

        return self
