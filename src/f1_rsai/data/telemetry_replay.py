"""Conservative historical replay of existing canonical race observations."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from typing import Literal

from pydantic import field_validator, model_validator

from f1_rsai.data.canonical_race import (
    CanonicalRaceControlEvent,
    CanonicalRaceRecord,
    NonEmptyString,
    NonNegativeInteger,
)
from f1_rsai.data.canonical_race_dataset import CanonicalRaceDataset
from f1_rsai.data.telemetry_contract import (
    ArtifactDigest,
    TelemetryControlScope,
    TelemetryEnvelope,
    TelemetryModel,
    TelemetryPayload,
    TelemetryRaceControl,
    TelemetrySourceMode,
    TelemetryTiming,
    TelemetryTrackCondition,
    TelemetryTyreObservation,
    TelemetryWeather,
    telemetry_fingerprint,
)
from f1_rsai.data.telemetry_stream import (
    DEFAULT_MAXIMUM_RECORDS,
    TelemetryJournal,
)


class TelemetryReplayError(ValueError):
    """Historical replay cannot be constructed or verified."""


class HistoricalReplayPolicy(TelemetryModel):
    """Explicit hypothetical delays; never measured historical feed latency."""

    lap_delay_ms: NonNegativeInteger
    tyre_delay_ms: NonNegativeInteger
    weather_delay_ms: NonNegativeInteger
    control_delay_ms: NonNegativeInteger

    session_origin_utc: datetime | None = None

    @field_validator("session_origin_utc")
    @classmethod
    def validate_origin(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        if value is None:
            return None

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Replay clock origin must be timezone-aware.")

        return value.astimezone(UTC)

    def delay_for(self, kind: str) -> int:
        delays = {
            "timing": self.lap_delay_ms,
            "tyre": self.tyre_delay_ms,
            "weather": self.weather_delay_ms,
            "race_control": self.control_delay_ms,
        }

        if kind not in delays:
            raise TelemetryReplayError("Unsupported historical observation kind.")

        return delays[kind]

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))


class ReplayOmission(TelemetryModel):
    record_kind: Literal["lap", "weather", "race_control"]
    source: NonEmptyString
    source_record_id: NonEmptyString
    reason: NonEmptyString


class HistoricalReplayMetadata(TelemetryModel):
    adapter_version: Literal["1.0.0"] = "1.0.0"

    dataset_fingerprint: ArtifactDigest

    policy: HistoricalReplayPolicy

    journal_fingerprint: ArtifactDigest

    omissions: tuple[ReplayOmission, ...] = ()

    historical_availability_measured: Literal[False] = False

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))


class HistoricalTelemetryReplay(TelemetryModel):
    journal: TelemetryJournal
    metadata: HistoricalReplayMetadata

    @model_validator(mode="after")
    def validate_replay(self) -> HistoricalTelemetryReplay:
        if self.metadata.journal_fingerprint != self.journal.fingerprint():
            raise TelemetryReplayError("Replay metadata journal fingerprint mismatch.")

        for record in self.journal.records:
            if record.source_mode != TelemetrySourceMode.HISTORICAL_REPLAY:
                raise TelemetryReplayError("Replay contains nonhistorical source mode.")

            if record.source_artifact_sha256 is None:
                raise TelemetryReplayError("Replay observation lacks source provenance.")

            expected = record.event_time_ms + self.metadata.policy.delay_for(
                record.observation.kind
            )

            if record.available_time_ms != expected:
                raise TelemetryReplayError("Replay availability contradicts its policy.")

        return self

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))


def milliseconds(seconds: float) -> int:
    """Round up to avoid exposing a sub-millisecond observation early."""

    return int((Decimal(str(seconds)) * 1000).to_integral_value(rounding=ROUND_CEILING))


def canonical_replay_input_fingerprint(
    dataset: CanonicalRaceDataset,
) -> str:
    """Hash the logical canonical input, not an external file or manifest."""

    return telemetry_fingerprint(
        {
            "adapter_input_version": 1,
            "dataset": dataset.model_dump(mode="json"),
        }
    )


def control_clock(
    event: CanonicalRaceControlEvent,
    policy: HistoricalReplayPolicy,
) -> tuple[int | None, str | None]:
    relative = None if event.event_seconds is None else milliseconds(event.event_seconds)

    absolute = None

    if event.event_at is not None and policy.session_origin_utc is not None:
        delta = event.event_at - policy.session_origin_utc

        micros = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds

        if micros < 0:
            return None, "control_before_session_origin"

        absolute = (micros + 999) // 1000

    if relative is not None and absolute is not None and abs(relative - absolute) > 1:
        return None, "conflicting_control_clocks"

    if relative is not None:
        return (
            max(relative, absolute) if absolute is not None else relative,
            None,
        )

    if absolute is not None:
        return absolute, None

    return None, "missing_control_clock_origin"


def control_payload(
    event: CanonicalRaceControlEvent,
    drivers: dict[int, str],
) -> TelemetryRaceControl | None:
    scope = (event.scope or "").strip().casefold()

    flag = (event.flag or "").strip().upper()

    condition = {
        "GREEN": TelemetryTrackCondition.GREEN,
        "YELLOW": TelemetryTrackCondition.YELLOW,
        "DOUBLE YELLOW": TelemetryTrackCondition.YELLOW,
        "RED": TelemetryTrackCondition.RED,
        "SAFETY CAR": TelemetryTrackCondition.SAFETY_CAR,
        "VIRTUAL SAFETY CAR": (TelemetryTrackCondition.VIRTUAL_SAFETY_CAR),
        "VSC": TelemetryTrackCondition.VIRTUAL_SAFETY_CAR,
    }.get(flag)

    # Scope and flag must be structured evidence; free text does not establish
    # a global condition, a retirement, or pit-lane availability.

    if scope in {"track", "session", "global"}:
        if event.sector is not None or event.driver_number is not None:
            return None

        return TelemetryRaceControl(
            condition=condition,
            message=event.message,
        )

    if scope == "sector":
        if event.sector not in (1, 2, 3) or event.driver_number is not None:
            return None

        return TelemetryRaceControl(
            scope=TelemetryControlScope.SECTOR,
            sector=event.sector,
            condition=condition,
            message=event.message,
        )

    if scope in {"driver", "car"}:
        if event.driver_number is None or event.sector is not None:
            return None

        identity = drivers.get(event.driver_number)

        if identity is None:
            return None

        return TelemetryRaceControl(
            scope=TelemetryControlScope.DRIVER,
            driver_id=identity,
            condition=condition,
            message=event.message,
        )

    return None


def build_canonical_replay(
    dataset: CanonicalRaceDataset,
    policy: HistoricalReplayPolicy,
    *,
    maximum_records: int = DEFAULT_MAXIMUM_RECORDS,
) -> HistoricalTelemetryReplay:
    """Adapt canonical laps, tyres, weather and structured control observations.

    Final results, completed stint summaries and derived pit-stop histories are
    deliberately excluded. Lap and tyre rows are released only at lap end plus
    the explicit delay. Retrospective source quality remains labeled as such.
    """

    if type(maximum_records) is not int or maximum_records < 1:
        raise TelemetryReplayError("Invalid replay record budget.")

    records: list[TelemetryEnvelope] = []

    omissions: list[ReplayOmission] = []

    def omit(
        kind: Literal["lap", "weather", "race_control"],
        record: CanonicalRaceRecord,
        reason: str,
    ) -> None:
        omissions.append(
            ReplayOmission(
                record_kind=kind,
                source=record.provenance.source,
                source_record_id=(record.provenance.source_record_id),
                reason=reason,
            )
        )

    def add(
        record: CanonicalRaceRecord,
        event_ms: int,
        payload: TelemetryPayload,
    ) -> None:
        if len(records) >= maximum_records:
            raise TelemetryReplayError("Historical replay record budget exceeded.")

        provenance = record.provenance

        records.append(
            TelemetryEnvelope(
                session=record.session,
                source=f"canonical_replay:{provenance.source}",
                record_id=(f"{provenance.source_record_id}:{payload.kind}"),
                source_mode=(TelemetrySourceMode.HISTORICAL_REPLAY),
                provider_version=provenance.provider_version,
                source_artifact_sha256=(
                    provenance.snapshot_manifest_sha256
                    or telemetry_fingerprint(record.model_dump(mode="json"))
                ),
                event_time_ms=event_ms,
                available_time_ms=(event_ms + policy.delay_for(payload.kind)),
                quality_flag=record.quality_flag,
                observation=payload,
            )
        )

    for lap in dataset.laps:
        if lap.lap_end_seconds is None:
            omit(
                "lap",
                lap,
                "missing_lap_end",
            )

            continue

        event_ms = milliseconds(lap.lap_end_seconds)

        add(
            lap,
            event_ms,
            TelemetryTiming(
                driver_id=lap.driver_id,
                completed_laps=lap.lap_number,
                position=lap.position,
                last_lap_time_seconds=(lap.lap_time_seconds),
            ),
        )

        add(
            lap,
            event_ms,
            TelemetryTyreObservation(
                driver_id=lap.driver_id,
                compound=lap.compound,
                age_laps=lap.tyre_age_laps,
                stint_number=lap.stint_number,
                fresh_tyre=lap.fresh_tyre,
            ),
        )

    for weather in dataset.weather:
        if all(
            value is None
            for value in (
                weather.air_temperature_celsius,
                weather.track_temperature_celsius,
                weather.humidity_percent,
                weather.pressure_hpa,
                weather.wind_speed_mps,
                weather.rainfall,
            )
        ):
            omit(
                "weather",
                weather,
                "no_supported_measurements",
            )

            continue

        add(
            weather,
            milliseconds(weather.observation_seconds),
            TelemetryWeather(
                air_temperature_celsius=(weather.air_temperature_celsius),
                track_temperature_celsius=(weather.track_temperature_celsius),
                humidity_percent=weather.humidity_percent,
                pressure_hpa=weather.pressure_hpa,
                wind_speed_mps=weather.wind_speed_mps,
                rainfall=weather.rainfall,
            ),
        )

    drivers = {driver.driver_number: driver.driver_id for driver in dataset.drivers}

    for control in dataset.race_control_events:
        clock, reason = control_clock(
            control,
            policy,
        )

        if clock is None:
            omit(
                "race_control",
                control,
                reason or "unresolved_control_clock",
            )

            continue

        payload = control_payload(
            control,
            drivers,
        )

        if payload is None:
            omit(
                "race_control",
                control,
                "unresolved_control_scope",
            )

            continue

        add(
            control,
            clock,
            payload,
        )

    # Historical replay constructs a hypothetical receipt order. Live ingestion
    # never reorders received events.

    records.sort(
        key=lambda item: (
            item.available_time_ms,
            item.event_time_ms,
            item.source,
            item.record_id,
        )
    )

    journal = TelemetryJournal(
        session=dataset.session,
        maximum_records=maximum_records,
    ).ingest(tuple(records))

    return HistoricalTelemetryReplay(
        journal=journal,
        metadata=HistoricalReplayMetadata(
            dataset_fingerprint=(canonical_replay_input_fingerprint(dataset)),
            policy=policy,
            journal_fingerprint=journal.fingerprint(),
            omissions=tuple(
                sorted(
                    omissions,
                    key=lambda item: (
                        item.record_kind,
                        item.source,
                        item.source_record_id,
                        item.reason,
                    ),
                )
            ),
        ),
    )


def verify_canonical_replay(
    dataset: CanonicalRaceDataset,
    replay: HistoricalTelemetryReplay,
) -> None:
    expected = build_canonical_replay(
        dataset,
        replay.metadata.policy,
        maximum_records=replay.journal.maximum_records,
    )

    if expected != replay:
        raise TelemetryReplayError("Historical telemetry replay verification failed.")
