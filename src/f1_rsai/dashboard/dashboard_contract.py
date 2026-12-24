"""Versioned dashboard artifacts and observation-only presentation models."""

from __future__ import annotations

from typing import Literal

from pydantic import StrictBool, model_validator

from f1_rsai.data.canonical_race import (
    NonEmptyString,
    NonNegativeInteger,
    PositiveInteger,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.telemetry_contract import (
    ArtifactDigest,
    FiniteMeasurement,
    NonNegativeMeasurement,
    PositiveMeasurement,
    TelemetryModel,
    TelemetrySourceMode,
    TelemetrySurface,
    TelemetryTrackCondition,
    telemetry_fingerprint,
)
from f1_rsai.data.telemetry_state_contract import (
    ObservationStatus,
    ObservedRaceState,
)
from f1_rsai.modeling.race_strategy_history import (
    StrategyDecisionHistory,
    StrategyHistoryRecord,
)

MAXIMUM_DASHBOARD_DRIVERS = 32
MAXIMUM_DASHBOARD_JSON_BYTES = 64 * 1024 * 1024


class DashboardError(ValueError):
    """Invalid dashboard evidence, selection, resource budget or provenance."""


class DashboardArtifact(TelemetryModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    deployment_authorized: Literal[False] = False

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))


class DashboardHistory(TelemetryModel):
    history: StrategyDecisionHistory
    trusted_history_fingerprint: ArtifactDigest

    @model_validator(mode="after")
    def validate_anchor(self) -> DashboardHistory:
        if not self.history.records:
            raise DashboardError("An empty decision history cannot be displayed.")

        if self.history.fingerprint() != self.trusted_history_fingerprint:
            raise DashboardError("Dashboard history fingerprint mismatch.")

        return self


class DashboardDataset(DashboardArtifact):
    session: SessionIdentity
    circuit_id: NonEmptyString
    latest_view_cutoff_ms: NonNegativeInteger
    latest_view_fingerprint: ArtifactDigest
    histories: tuple[DashboardHistory, ...]

    @model_validator(mode="after")
    def validate_dataset(self) -> DashboardDataset:
        identities = tuple(item.history.driver_id for item in self.histories)

        if not 1 <= len(identities) <= MAXIMUM_DASHBOARD_DRIVERS or identities != tuple(
            sorted(set(identities))
        ):
            raise DashboardError("Dashboard requires a unique, sorted, bounded driver set.")

        configuration = (
            self.histories[0].history.records[0].report.explanation.features.observed.configuration
        )

        for item in self.histories:
            history = item.history

            if history.session != self.session or history.circuit_id != self.circuit_id:
                raise DashboardError("Dashboard history session or circuit mismatch.")

            if any(
                record.report.explanation.features.observed.configuration != configuration
                for record in history.records
            ):
                raise DashboardError("Dashboard race configuration changed across histories.")

            if (
                history.records[-1].report.explanation.features.observed.cutoff_ms
                > self.latest_view_cutoff_ms
            ):
                raise DashboardError("Dashboard history extends beyond the telemetry view.")

        return self

    def history_for(
        self,
        driver_id: str,
    ) -> DashboardHistory:
        for item in self.histories:
            if item.history.driver_id == driver_id:
                return item

        raise DashboardError("Unknown dashboard driver.")


class DashboardDriverRow(TelemetryModel):
    driver_id: NonEmptyString

    timing_status: ObservationStatus
    completed_laps: NonNegativeInteger | None
    position: PositiveInteger | None
    last_lap_time_seconds: PositiveMeasurement | None
    gap_to_leader_seconds: NonNegativeMeasurement | None
    laps_down: NonNegativeInteger | None
    in_pit_lane: StrictBool | None

    tyre_status: ObservationStatus
    compound: TyreCompound | None
    tyre_age_laps: NonNegativeInteger | None
    tyre_set_id: NonEmptyString | None

    retirement_status: ObservationStatus
    retired: StrictBool | None


class DashboardConditions(TelemetryModel):
    surface_status: ObservationStatus
    surface: TelemetrySurface | None

    rainfall_status: ObservationStatus
    rainfall: StrictBool | None

    track_temperature_status: ObservationStatus
    track_temperature_celsius: FiniteMeasurement | None

    control_status: ObservationStatus
    condition: TelemetryTrackCondition | None

    pit_lane_status: ObservationStatus
    pit_lane_closed: StrictBool | None


class DashboardObservations(TelemetryModel):
    cutoff_ms: NonNegativeInteger
    scheduled_laps: PositiveInteger
    view_fingerprint: ArtifactDigest

    drivers: tuple[DashboardDriverRow, ...]
    conditions: DashboardConditions

    evidence_source_modes: tuple[TelemetrySourceMode, ...]


def project_observations(
    observed: ObservedRaceState,
) -> DashboardObservations:
    """Project current observations only.

    Missing or stale telemetry is never replaced with a simulated
    value.
    """

    rows = []
    modes: set[TelemetrySourceMode] = set()

    for driver in observed.drivers:
        timing = driver.timing.current_value
        tyre = driver.tyre.current_value

        for field in (
            driver.timing,
            driver.tyre,
            driver.retirement,
        ):
            modes.update(ref.source_mode for ref in field.evidence)

        rows.append(
            DashboardDriverRow(
                driver_id=driver.driver_id,
                timing_status=driver.timing.status,
                completed_laps=(None if timing is None else timing.completed_laps),
                position=(None if timing is None else timing.position),
                last_lap_time_seconds=(None if timing is None else timing.last_lap_time_seconds),
                gap_to_leader_seconds=(None if timing is None else timing.gap_to_leader_seconds),
                laps_down=(None if timing is None else timing.laps_down),
                in_pit_lane=(None if timing is None else timing.in_pit_lane),
                tyre_status=driver.tyre.status,
                compound=(None if tyre is None else tyre.compound),
                tyre_age_laps=(None if tyre is None else tyre.age_laps),
                tyre_set_id=(None if tyre is None else tyre.tyre_set_id),
                retirement_status=driver.retirement.status,
                retired=driver.retirement.current_value,
            )
        )

    weather = observed.weather

    control = observed.control_for("session")

    if control is None:
        raise DashboardError("Observed session control is missing.")

    for condition_field in (
        weather.surface,
        weather.rainfall,
        weather.track_temperature_celsius,
        control.condition,
        control.pit_lane_closed,
    ):
        modes.update(ref.source_mode for ref in condition_field.evidence)

    return DashboardObservations(
        cutoff_ms=observed.cutoff_ms,
        scheduled_laps=observed.configuration.scheduled_laps,
        view_fingerprint=observed.view_fingerprint,
        drivers=tuple(rows),
        conditions=DashboardConditions(
            surface_status=weather.surface.status,
            surface=weather.surface.current_value,
            rainfall_status=weather.rainfall.status,
            rainfall=weather.rainfall.current_value,
            track_temperature_status=(weather.track_temperature_celsius.status),
            track_temperature_celsius=(weather.track_temperature_celsius.current_value),
            control_status=control.condition.status,
            condition=control.condition.current_value,
            pit_lane_status=control.pit_lane_closed.status,
            pit_lane_closed=control.pit_lane_closed.current_value,
        ),
        evidence_source_modes=tuple(sorted(modes)),
    )


class DashboardDecisionPoint(TelemetryModel):
    sequence: PositiveInteger
    cutoff_ms: NonNegativeInteger
    report_fingerprint: ArtifactDigest

    reference_recommendation_id: NonEmptyString
    robust_recommendation_id: NonEmptyString | None


class DashboardDriverIndex(TelemetryModel):
    driver_id: NonEmptyString
    history_fingerprint: ArtifactDigest
    decisions: tuple[DashboardDecisionPoint, ...]


class DashboardCatalog(DashboardArtifact):
    session: SessionIdentity
    circuit_id: NonEmptyString
    dataset_fingerprint: ArtifactDigest

    latest_view_cutoff_ms: NonNegativeInteger
    latest_view_fingerprint: ArtifactDigest

    drivers: tuple[DashboardDriverIndex, ...]


class DashboardFrame(DashboardArtifact):
    dataset_fingerprint: ArtifactDigest

    session: SessionIdentity
    circuit_id: NonEmptyString
    driver_id: NonEmptyString

    requested_cutoff_ms: NonNegativeInteger
    latest_view_cutoff_ms: NonNegativeInteger
    decision_cutoff_ms: NonNegativeInteger
    decision_age_ms: NonNegativeInteger

    history_fingerprint: ArtifactDigest
    record_fingerprint: ArtifactDigest
    history_record_count: PositiveInteger

    record: StrategyHistoryRecord
    observations: DashboardObservations

    @model_validator(mode="after")
    def validate_frame(self) -> DashboardFrame:
        explanation = self.record.report.explanation

        observed = explanation.features.observed

        if (
            observed.configuration.session != self.session
            or explanation.features.circuit_id != self.circuit_id
            or explanation.driver_id != self.driver_id
            or self.record.sequence > self.history_record_count
            or self.record.fingerprint() != self.record_fingerprint
            or self.decision_cutoff_ms != observed.cutoff_ms
            or not (
                self.decision_cutoff_ms <= self.requested_cutoff_ms <= self.latest_view_cutoff_ms
            )
            or self.decision_age_ms != self.requested_cutoff_ms - self.decision_cutoff_ms
            or self.observations != project_observations(observed)
        ):
            raise DashboardError("Dashboard frame does not match its decision evidence.")

        return self
