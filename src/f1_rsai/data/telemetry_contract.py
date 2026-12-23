"""Provider-neutral, availability-aware telemetry observations."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Annotated, Final, Literal

from pydantic import ConfigDict, Field, StrictBool, model_validator

from f1_rsai.data.canonical_race import (
    CanonicalRaceModel,
    NonEmptyString,
    NonNegativeInteger,
    PositiveInteger,
    RaceDataQuality,
    SessionIdentity,
    TyreCompound,
)

TELEMETRY_SCHEMA_VERSION: Final = "1.0.0"

NonNegativeMeasurement = Annotated[
    float,
    Field(
        strict=True,
        ge=0,
        allow_inf_nan=False,
    ),
]

PositiveMeasurement = Annotated[
    float,
    Field(
        strict=True,
        gt=0,
        allow_inf_nan=False,
    ),
]

FiniteMeasurement = Annotated[
    float,
    Field(
        strict=True,
        allow_inf_nan=False,
    ),
]

PercentageMeasurement = Annotated[
    float,
    Field(
        strict=True,
        ge=0,
        le=100,
        allow_inf_nan=False,
    ),
]

GearNumber = Annotated[
    int,
    Field(
        strict=True,
        ge=-1,
    ),
]

SectorNumber = Annotated[
    int,
    Field(
        strict=True,
        ge=1,
        le=3,
    ),
]

ArtifactDigest = Annotated[
    str,
    Field(
        strict=True,
        pattern=r"^[0-9a-f]{64}$",
    ),
]


class TelemetryModel(CanonicalRaceModel):
    model_config = ConfigDict(revalidate_instances="always")


class TelemetrySourceMode(StrEnum):
    SYNTHETIC = "synthetic"
    HISTORICAL_REPLAY = "historical_replay"
    RECEIVED = "received"


class TelemetrySurface(StrEnum):
    DRY = "dry"
    DAMP = "damp"
    WET = "wet"
    UNKNOWN = "unknown"


class TelemetryTrackCondition(StrEnum):
    GREEN = "green"
    YELLOW = "yellow"
    SAFETY_CAR = "safety_car"
    VIRTUAL_SAFETY_CAR = "virtual_safety_car"
    RED = "red"
    UNKNOWN = "unknown"


class TelemetryControlScope(StrEnum):
    SESSION = "session"
    SECTOR = "sector"
    DRIVER = "driver"


def telemetry_fingerprint(
    payload: dict[str, object],
) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


class TelemetryTiming(TelemetryModel):
    kind: Literal["timing"] = "timing"

    driver_id: NonEmptyString

    completed_laps: NonNegativeInteger

    position: PositiveInteger | None = None

    last_lap_time_seconds: PositiveMeasurement | None = None

    gap_to_leader_seconds: NonNegativeMeasurement | None = None

    laps_down: NonNegativeInteger | None = None

    in_pit_lane: StrictBool | None = None

    retired: StrictBool | None = None

    @model_validator(mode="after")
    def validate_timing(self) -> TelemetryTiming:
        if self.completed_laps == 0 and self.last_lap_time_seconds is not None:
            raise ValueError("A completed lap is required for last-lap time.")

        if self.laps_down and self.gap_to_leader_seconds is not None:
            raise ValueError("A same-lap time gap cannot represent a lap deficit.")

        return self


class TelemetryCarSample(TelemetryModel):
    kind: Literal["car"] = "car"

    driver_id: NonEmptyString

    speed_kph: NonNegativeMeasurement | None = None

    rpm: NonNegativeMeasurement | None = None

    gear: GearNumber | None = None

    throttle_percent: PercentageMeasurement | None = None

    brake: StrictBool | None = None

    drs_code: NonNegativeInteger | None = None

    lap_distance_m: NonNegativeMeasurement | None = None

    @model_validator(mode="after")
    def validate_sample(self) -> TelemetryCarSample:
        if all(
            value is None
            for value in (
                self.speed_kph,
                self.rpm,
                self.gear,
                self.throttle_percent,
                self.brake,
                self.drs_code,
                self.lap_distance_m,
            )
        ):
            raise ValueError("Car telemetry must contain at least one measurement.")

        return self


class TelemetryTyreObservation(TelemetryModel):
    kind: Literal["tyre"] = "tyre"

    driver_id: NonEmptyString

    compound: TyreCompound = TyreCompound.UNKNOWN

    age_laps: NonNegativeInteger | None = None

    stint_number: PositiveInteger | None = None

    tyre_set_id: NonEmptyString | None = None

    fresh_tyre: StrictBool | None = None


class TelemetryWeather(TelemetryModel):
    kind: Literal["weather"] = "weather"

    air_temperature_celsius: FiniteMeasurement | None = None

    track_temperature_celsius: FiniteMeasurement | None = None

    humidity_percent: PercentageMeasurement | None = None

    pressure_hpa: PositiveMeasurement | None = None

    wind_speed_mps: NonNegativeMeasurement | None = None

    rainfall: StrictBool | None = None

    surface: TelemetrySurface | None = None

    @model_validator(mode="after")
    def validate_weather(self) -> TelemetryWeather:
        if all(
            value is None
            for value in (
                self.air_temperature_celsius,
                self.track_temperature_celsius,
                self.humidity_percent,
                self.pressure_hpa,
                self.wind_speed_mps,
                self.rainfall,
                self.surface,
            )
        ):
            raise ValueError("Weather observation must contain at least one measurement.")

        return self


class TelemetryRaceControl(TelemetryModel):
    kind: Literal["race_control"] = "race_control"

    scope: TelemetryControlScope = TelemetryControlScope.SESSION

    sector: SectorNumber | None = None

    driver_id: NonEmptyString | None = None

    condition: TelemetryTrackCondition | None = None

    pit_lane_closed: StrictBool | None = None

    message: NonEmptyString | None = None

    @model_validator(mode="after")
    def validate_control(self) -> TelemetryRaceControl:
        if self.scope == TelemetryControlScope.SECTOR:
            if self.sector is None or self.driver_id is not None:
                raise ValueError("Sector-scoped control requires only a sector.")

        elif self.scope == TelemetryControlScope.DRIVER:
            if self.driver_id is None or self.sector is not None:
                raise ValueError("Driver-scoped control requires only a driver.")

        elif self.sector is not None or self.driver_id is not None:
            raise ValueError("Session-scoped control cannot target a sector or driver.")

        if self.scope != TelemetryControlScope.SESSION and self.pit_lane_closed is not None:
            raise ValueError("Global pit-lane closure requires session scope.")

        if self.condition is None and self.pit_lane_closed is None and self.message is None:
            raise ValueError("Race-control observation requires content.")

        return self


TelemetryPayload = Annotated[
    TelemetryTiming
    | TelemetryCarSample
    | TelemetryTyreObservation
    | TelemetryWeather
    | TelemetryRaceControl,
    Field(discriminator="kind"),
]

TelemetryStreamKey = tuple[str, str]

TelemetryIdentity = tuple[str, str]


class TelemetryEnvelope(TelemetryModel):
    """One immutable observation on a shared session-relative millisecond clock.

    Availability is supplied by an adapter or replay policy, not inferred from
    the observation time. Source mode is declared provenance, not authentication.
    """

    schema_version: Literal["1.0.0"] = TELEMETRY_SCHEMA_VERSION

    session: SessionIdentity

    source: NonEmptyString

    record_id: NonEmptyString

    source_sequence: NonNegativeInteger | None = None

    source_mode: TelemetrySourceMode

    provider_version: NonEmptyString | None = None

    source_artifact_sha256: ArtifactDigest | None = None

    event_time_ms: NonNegativeInteger

    available_time_ms: NonNegativeInteger

    quality_flag: RaceDataQuality = RaceDataQuality.VALID

    observation: TelemetryPayload

    @model_validator(mode="after")
    def validate_availability(self) -> TelemetryEnvelope:
        if self.available_time_ms < self.event_time_ms:
            raise ValueError("Observation cannot be available before its event time.")

        return self

    @property
    def identity(self) -> TelemetryIdentity:
        return (
            self.source,
            self.record_id,
        )

    @property
    def stream_key(self) -> TelemetryStreamKey:
        observation = self.observation

        if isinstance(
            observation,
            TelemetryWeather,
        ):
            return (
                observation.kind,
                "session",
            )

        if isinstance(
            observation,
            TelemetryRaceControl,
        ):
            if observation.scope == TelemetryControlScope.SECTOR:
                subject = f"sector:{observation.sector}"

            elif observation.scope == TelemetryControlScope.DRIVER:
                subject = f"driver:{observation.driver_id}"

            else:
                subject = "session"

            return (
                observation.kind,
                subject,
            )

        return (
            observation.kind,
            observation.driver_id,
        )

    def fingerprint(self) -> str:
        return telemetry_fingerprint(
            self.model_dump(
                mode="json",
            )
        )

    def content_fingerprint(self) -> str:
        """Identity and observed content, excluding receipt time on retransmission."""

        return telemetry_fingerprint(
            self.model_dump(
                mode="json",
                exclude={"available_time_ms"},
            )
        )
