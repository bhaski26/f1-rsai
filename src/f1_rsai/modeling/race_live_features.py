"""Availability-aware live features and optional fitted dry-tyre inference."""

from __future__ import annotations

from statistics import fmean
from typing import Literal

from pydantic import model_validator

from f1_rsai.data.canonical_race import (
    NonEmptyString,
    PositiveInteger,
)
from f1_rsai.data.telemetry_contract import (
    ArtifactDigest,
    FiniteMeasurement,
    PositiveMeasurement,
    TelemetryEnvelope,
    TelemetryModel,
    TelemetrySurface,
    TelemetryTiming,
    TelemetryTrackCondition,
    telemetry_fingerprint,
)
from f1_rsai.data.telemetry_state_contract import (
    ObservationReference,
    ObservationStatus,
    ObservedDriverState,
    ObservedRaceConfiguration,
    ObservedRaceState,
    ReconstructionPolicy,
)
from f1_rsai.data.telemetry_state_reconstruction import (
    reconstruct_observed_state,
)
from f1_rsai.data.telemetry_stream import TelemetryView
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    require_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    validate_integer,
)

InferenceStatus = Literal[
    "predicted",
    "model_unavailable",
    "timing_unavailable",
    "tyre_unavailable",
    "unsupported_age_or_compound",
    "dry_green_not_established",
    "driver_retired",
    "retirement_unusable",
]


class LiveLapSample(TelemetryModel):
    completed_lap: PositiveInteger
    lap_time_seconds: PositiveMeasurement
    evidence: tuple[ObservationReference, ...]


class LiveDriverFeatures(TelemetryModel):
    driver_id: NonEmptyString

    reported_laps: tuple[LiveLapSample, ...]

    inference_status: InferenceStatus

    next_lap_degradation_change_seconds: FiniteMeasurement | None = None

    @model_validator(mode="after")
    def validate_driver_features(self) -> LiveDriverFeatures:
        laps = tuple(sample.completed_lap for sample in self.reported_laps)

        if laps != tuple(sorted(set(laps))):
            raise RaceSimulationError("Reported lap samples are not unique and ordered.")

        if (self.inference_status == "predicted") != (
            self.next_lap_degradation_change_seconds is not None
        ):
            raise RaceSimulationError("Live inference status and prediction disagree.")

        return self

    @property
    def mean_reported_lap_time_seconds(self) -> float | None:
        if not self.reported_laps:
            return None

        return fmean(sample.lap_time_seconds for sample in self.reported_laps)

    @property
    def latest_reported_pace_change_seconds(self) -> float | None:
        if len(self.reported_laps) < 2:
            return None

        previous, latest = self.reported_laps[-2:]

        if latest.completed_lap != previous.completed_lap + 1:
            return None

        return latest.lap_time_seconds - previous.lap_time_seconds


class LiveFeatureSnapshot(TelemetryModel):
    schema_version: Literal["1.0.0"] = "1.0.0"

    observed: ObservedRaceState

    circuit_id: NonEmptyString

    pace_window_laps: PositiveInteger

    inference_fingerprint: ArtifactDigest | None

    drivers: tuple[LiveDriverFeatures, ...]

    deployment_authorized: Literal[False] = False

    @model_validator(mode="after")
    def validate_snapshot(self) -> LiveFeatureSnapshot:
        if (
            tuple(driver.driver_id for driver in self.drivers)
            != self.observed.configuration.driver_ids
        ):
            raise RaceSimulationError("Live feature roster mismatch.")

        for driver in self.drivers:
            if driver.inference_status == "predicted" and self.inference_fingerprint is None:
                raise RaceSimulationError("Model prediction lacks inference provenance.")

            if any(not sample.evidence for sample in driver.reported_laps):
                raise RaceSimulationError("Reported lap sample lacks evidence.")

            if any(
                ref.available_time_ms > self.observed.cutoff_ms
                for sample in driver.reported_laps
                for ref in sample.evidence
            ):
                raise RaceSimulationError("Live features contain future evidence.")

        return self

    def driver_for(
        self,
        driver_id: str,
    ) -> LiveDriverFeatures:
        for driver in self.drivers:
            if driver.driver_id == driver_id:
                return driver

        raise RaceSimulationError("Unknown live feature driver.")

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))


def _reported_laps(
    records: list[TelemetryEnvelope],
    driver: ObservedDriverState,
    policy: ReconstructionPolicy,
    window: int,
) -> tuple[LiveLapSample, ...]:
    current = driver.timing.current_value

    if current is None or current.completed_laps == 0:
        return ()

    minimum = max(
        1,
        current.completed_laps - window + 1,
    )

    groups: dict[int, list[TelemetryEnvelope]] = {}

    for record in records:
        packet = record.observation

        if (
            isinstance(packet, TelemetryTiming)
            and minimum <= packet.completed_laps <= current.completed_laps
        ):
            groups.setdefault(
                packet.completed_laps,
                [],
            ).append(record)

    samples = []

    for lap, candidates in sorted(groups.items()):
        newest = max(record.event_time_ms for record in candidates)

        latest = tuple(record for record in candidates if record.event_time_ms == newest)

        first = latest[0].observation

        if not isinstance(first, TelemetryTiming) or first.last_lap_time_seconds is None:
            continue

        if any(
            record.observation != first or record.quality_flag not in policy.accepted_quality
            for record in latest
        ):
            continue

        samples.append(
            LiveLapSample(
                completed_lap=lap,
                lap_time_seconds=first.last_lap_time_seconds,
                evidence=tuple(ObservationReference.from_record(record) for record in latest),
            )
        )

    return tuple(samples)


def _predict(
    observed: ObservedRaceState,
    driver: ObservedDriverState,
    circuit_id: str,
    inference: HierarchicalRaceInferenceAdapter | None,
) -> tuple[InferenceStatus, float | None]:
    if inference is None:
        return "model_unavailable", None

    if driver.retirement.status in (
        ObservationStatus.CONFLICT,
        ObservationStatus.UNUSABLE,
    ):
        return "retirement_unusable", None

    if driver.retirement.current_value is True:
        return "driver_retired", None

    if driver.timing.current_value is None:
        return "timing_unavailable", None

    tyre = driver.tyre.current_value

    if tyre is None:
        return "tyre_unavailable", None

    compound = TyreDegradationCompound(tyre.compound.value)

    if tyre.age_laps is None or tyre.age_laps < 1 or compound not in DRY_TYRE_COMPOUNDS:
        return "unsupported_age_or_compound", None

    control = observed.control_for("session")

    if (
        observed.weather.surface.current_value != TelemetrySurface.DRY
        or control is None
        or control.condition.current_value != TelemetryTrackCondition.GREEN
        or observed.weather.rainfall.current_value is True
    ):
        return "dry_green_not_established", None

    age = float(tyre.age_laps)

    prediction = inference.predict_change(
        compound,
        driver.driver_id,
        circuit_id,
        age + 1.0,
        age,
    )

    return "predicted", prediction


def build_live_features(
    view: TelemetryView,
    configuration: ObservedRaceConfiguration,
    circuit_id: str,
    *,
    policy: ReconstructionPolicy | None = None,
    inference: HierarchicalRaceInferenceAdapter | None = None,
    pace_window_laps: int = 5,
) -> LiveFeatureSnapshot:
    """Keep descriptive lap pace separate from fitted incremental degradation."""

    require_identifier(
        "circuit_id",
        circuit_id,
    )

    validate_integer(
        "pace_window_laps",
        pace_window_laps,
        minimum=1,
    )

    if pace_window_laps > 100:
        raise RaceSimulationError("Live pace window exceeds 100 laps.")

    view = TelemetryView.model_validate(view)

    observed = reconstruct_observed_state(
        view,
        configuration,
        policy,
    )

    timing: dict[str, list[TelemetryEnvelope]] = {}

    for record in view.records:
        if isinstance(record.observation, TelemetryTiming):
            timing.setdefault(
                record.observation.driver_id,
                [],
            ).append(record)

    drivers = []

    for driver in observed.drivers:
        status, prediction = _predict(
            observed,
            driver,
            circuit_id,
            inference,
        )

        drivers.append(
            LiveDriverFeatures(
                driver_id=driver.driver_id,
                reported_laps=_reported_laps(
                    timing.get(driver.driver_id, []),
                    driver,
                    observed.policy,
                    pace_window_laps,
                ),
                inference_status=status,
                next_lap_degradation_change_seconds=prediction,
            )
        )

    return LiveFeatureSnapshot(
        observed=observed,
        circuit_id=circuit_id,
        pace_window_laps=pace_window_laps,
        inference_fingerprint=(None if inference is None else inference.fingerprint()),
        drivers=tuple(drivers),
    )


def verify_live_features(
    view: TelemetryView,
    snapshot: LiveFeatureSnapshot,
    inference: HierarchicalRaceInferenceAdapter | None = None,
    *,
    expected_fingerprint: str | None = None,
) -> None:
    expected = build_live_features(
        view,
        snapshot.observed.configuration,
        snapshot.circuit_id,
        policy=snapshot.observed.policy,
        inference=inference,
        pace_window_laps=snapshot.pace_window_laps,
    )

    if expected != snapshot:
        raise RaceSimulationError("Live feature snapshot cannot be reproduced.")

    if expected_fingerprint is not None and expected_fingerprint != snapshot.fingerprint():
        raise RaceSimulationError("Live feature fingerprint mismatch.")
