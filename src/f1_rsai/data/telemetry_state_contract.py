"""Evidence-bearing observed race state, distinct from simulated vehicle state."""

from __future__ import annotations

from enum import StrEnum
from typing import Generic, Literal, TypeVar

from pydantic import model_validator

from f1_rsai.data.canonical_race import (
    NonEmptyString,
    NonNegativeInteger,
    PositiveInteger,
    RaceDataQuality,
    SessionIdentity,
)
from f1_rsai.data.telemetry_contract import (
    ArtifactDigest,
    TelemetryCarSample,
    TelemetryEnvelope,
    TelemetryModel,
    TelemetrySourceMode,
    TelemetrySurface,
    TelemetryTiming,
    TelemetryTrackCondition,
    TelemetryTyreObservation,
    telemetry_fingerprint,
)

T = TypeVar("T")


class TelemetryReconstructionError(ValueError):
    """Invalid observed race state or inconsistent reconstruction."""


class ObservationStatus(StrEnum):
    MISSING = "missing"
    CURRENT = "current"
    STALE = "stale"
    CONFLICT = "conflict"
    UNUSABLE = "unusable"
    UNKNOWN = "unknown"


class ObservationReference(TelemetryModel):
    source: NonEmptyString
    record_id: NonEmptyString
    fingerprint: ArtifactDigest
    source_mode: TelemetrySourceMode
    quality_flag: RaceDataQuality
    event_time_ms: NonNegativeInteger
    available_time_ms: NonNegativeInteger

    @model_validator(mode="after")
    def validate_reference(self) -> ObservationReference:
        if self.available_time_ms < self.event_time_ms:
            raise TelemetryReconstructionError("Invalid evidence chronology.")
        return self

    @classmethod
    def from_record(
        cls,
        record: TelemetryEnvelope,
    ) -> ObservationReference:
        return cls(
            source=record.source,
            record_id=record.record_id,
            fingerprint=record.fingerprint(),
            source_mode=record.source_mode,
            quality_flag=record.quality_flag,
            event_time_ms=record.event_time_ms,
            available_time_ms=record.available_time_ms,
        )


class ObservedValue(TelemetryModel, Generic[T]):
    """A value and its evidence; only CURRENT values are usable by default."""

    status: ObservationStatus
    value: T | None = None
    evidence: tuple[ObservationReference, ...] = ()

    @model_validator(mode="after")
    def validate_value(self) -> ObservedValue[T]:
        if self.status == ObservationStatus.MISSING:
            if self.value is not None or self.evidence:
                raise TelemetryReconstructionError("Missing observations cannot contain evidence.")
            return self

        if not self.evidence:
            raise TelemetryReconstructionError("Observed status requires evidence.")

        if len({item.fingerprint for item in self.evidence}) != len(self.evidence):
            raise TelemetryReconstructionError("Duplicate observation evidence.")

        has_value = self.status in (
            ObservationStatus.CURRENT,
            ObservationStatus.STALE,
        )

        if has_value != (self.value is not None):
            raise TelemetryReconstructionError("Observation status and value disagree.")

        return self

    @property
    def current_value(self) -> T | None:
        return self.value if self.status == ObservationStatus.CURRENT else None

    @property
    def event_time_ms(self) -> int | None:
        return max(
            (item.event_time_ms for item in self.evidence),
            default=None,
        )


class ObservedRaceConfiguration(TelemetryModel):
    session: SessionIdentity
    scheduled_laps: PositiveInteger
    driver_ids: tuple[NonEmptyString, ...]

    @model_validator(mode="after")
    def validate_field(self) -> ObservedRaceConfiguration:
        if not self.driver_ids or len(set(self.driver_ids)) != len(self.driver_ids):
            raise TelemetryReconstructionError("A unique nonempty driver roster is required.")

        return self


class ReconstructionPolicy(TelemetryModel):
    """Configurable research freshness limits, not calibrated feed guarantees."""

    timing_max_age_ms: NonNegativeInteger = 120_000
    tyre_max_age_ms: NonNegativeInteger = 180_000
    car_max_age_ms: NonNegativeInteger = 2_000
    weather_max_age_ms: NonNegativeInteger = 120_000
    control_max_age_ms: NonNegativeInteger = 180_000

    accepted_quality: tuple[RaceDataQuality, ...] = (RaceDataQuality.VALID,)

    @model_validator(mode="after")
    def validate_quality(self) -> ReconstructionPolicy:
        allowed = {
            RaceDataQuality.VALID,
            RaceDataQuality.DERIVED,
            RaceDataQuality.INTERPOLATED,
        }

        if (
            not self.accepted_quality
            or len(set(self.accepted_quality)) != len(self.accepted_quality)
            or not set(self.accepted_quality) <= allowed
        ):
            raise TelemetryReconstructionError("Invalid accepted telemetry quality policy.")

        return self


class ObservedDriverState(TelemetryModel):
    driver_id: NonEmptyString
    timing: ObservedValue[TelemetryTiming]
    tyre: ObservedValue[TelemetryTyreObservation]
    car: ObservedValue[TelemetryCarSample]
    retirement: ObservedValue[bool]

    @model_validator(mode="after")
    def validate_identity(self) -> ObservedDriverState:
        packets: tuple[
            TelemetryTiming | TelemetryTyreObservation | TelemetryCarSample | None,
            ...,
        ] = (
            self.timing.value,
            self.tyre.value,
            self.car.value,
        )

        for packet in packets:
            if packet is not None and packet.driver_id != self.driver_id:
                raise TelemetryReconstructionError("Observed driver packet identity mismatch.")

        return self


class ObservedWeatherState(TelemetryModel):
    air_temperature_celsius: ObservedValue[float]
    track_temperature_celsius: ObservedValue[float]
    humidity_percent: ObservedValue[float]
    pressure_hpa: ObservedValue[float]
    wind_speed_mps: ObservedValue[float]
    rainfall: ObservedValue[bool]
    surface: ObservedValue[TelemetrySurface]


class ObservedControlState(TelemetryModel):
    subject: NonEmptyString
    condition: ObservedValue[TelemetryTrackCondition]
    pit_lane_closed: ObservedValue[bool]
    message: ObservedValue[str]


class ReconciliationIssue(TelemetryModel):
    code: NonEmptyString
    subject: NonEmptyString
    detail: NonEmptyString
    evidence: tuple[ObservationReference, ...] = ()


class ObservedRaceState(TelemetryModel):
    """A causal evidence snapshot, not a physical simulation checkpoint."""

    schema_version: Literal["1.0.0"] = "1.0.0"

    configuration: ObservedRaceConfiguration
    policy: ReconstructionPolicy

    cutoff_ms: NonNegativeInteger
    view_fingerprint: ArtifactDigest

    drivers: tuple[ObservedDriverState, ...]
    weather: ObservedWeatherState
    controls: tuple[ObservedControlState, ...]

    issues: tuple[ReconciliationIssue, ...] = ()

    deployment_authorized: Literal[False] = False

    @model_validator(mode="after")
    def validate_snapshot(self) -> ObservedRaceState:
        if tuple(driver.driver_id for driver in self.drivers) != self.configuration.driver_ids:
            raise TelemetryReconstructionError("Observed race roster mismatch.")

        subjects = tuple(control.subject for control in self.controls)

        if "session" not in subjects or len(subjects) != len(set(subjects)):
            raise TelemetryReconstructionError("Invalid observed control subjects.")

        def check(model: TelemetryModel) -> None:
            if isinstance(model, ObservationReference):
                if model.available_time_ms > self.cutoff_ms:
                    raise TelemetryReconstructionError("Future evidence in observed state.")
                return

            for value in model.__dict__.values():
                if isinstance(value, TelemetryModel):
                    check(value)
                elif isinstance(value, tuple):
                    for entry in value:
                        if isinstance(entry, TelemetryModel):
                            check(entry)

        for model in (
            *self.drivers,
            self.weather,
            *self.controls,
            *self.issues,
        ):
            check(model)

        return self

    def driver_for(self, driver_id: str) -> ObservedDriverState:
        for driver in self.drivers:
            if driver.driver_id == driver_id:
                return driver

        raise TelemetryReconstructionError(f"Unknown observed driver: {driver_id}")

    def control_for(
        self,
        subject: str,
    ) -> ObservedControlState | None:
        return next(
            (control for control in self.controls if control.subject == subject),
            None,
        )

    @property
    def observed_leader_completed_laps(self) -> int | None:
        laps = [
            packet.completed_laps
            for driver in self.drivers
            if (packet := driver.timing.current_value) is not None
        ]

        return max(laps, default=None)

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))
