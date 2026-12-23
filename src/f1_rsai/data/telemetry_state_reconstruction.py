"""Causal race-state reconstruction and append-only decision snapshots."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar

from pydantic import model_validator

from f1_rsai.data.canonical_race_dataset import CanonicalRaceDataset
from f1_rsai.data.telemetry_contract import (
    TelemetryCarSample,
    TelemetryEnvelope,
    TelemetryModel,
    TelemetryRaceControl,
    TelemetryStreamKey,
    TelemetrySurface,
    TelemetryTiming,
    TelemetryTrackCondition,
    TelemetryTyreObservation,
    TelemetryWeather,
)
from f1_rsai.data.telemetry_state_contract import (
    ObservationReference,
    ObservationStatus,
    ObservedControlState,
    ObservedDriverState,
    ObservedRaceConfiguration,
    ObservedRaceState,
    ObservedValue,
    ObservedWeatherState,
    ReconciliationIssue,
    ReconstructionPolicy,
    TelemetryReconstructionError,
)
from f1_rsai.data.telemetry_stream import (
    DEFAULT_MAXIMUM_RECORDS,
    TelemetryJournal,
    TelemetryView,
    validate_clock,
)

P = TypeVar("P", bound=TelemetryModel)
T = TypeVar("T")


def configuration_from_canonical(
    dataset: CanonicalRaceDataset,
    scheduled_laps: int | None = None,
) -> ObservedRaceConfiguration:
    """Use declared race length, never a maximum lap or final classification."""

    declared = dataset.metadata.scheduled_laps

    if declared is not None and scheduled_laps is not None and declared != scheduled_laps:
        raise TelemetryReconstructionError("Scheduled race lengths disagree.")

    length = declared if scheduled_laps is None else scheduled_laps

    if length is None:
        raise TelemetryReconstructionError("Scheduled race length must be supplied.")

    return ObservedRaceConfiguration(
        session=dataset.session,
        scheduled_laps=length,
        driver_ids=tuple(driver.driver_id for driver in dataset.drivers),
    )


def _references(
    records: Iterable[TelemetryEnvelope],
) -> tuple[ObservationReference, ...]:
    return tuple(ObservationReference.from_record(record) for record in records)


def _resolve(
    records: list[TelemetryEnvelope],
    packet_type: type[P],
    getter: Callable[[P], T | None],
    cutoff: int,
    max_age: int,
    policy: ReconstructionPolicy,
) -> ObservedValue[T]:
    candidates: list[tuple[TelemetryEnvelope, T]] = []
    latest = -1

    for record in records:
        packet = record.observation

        if not isinstance(packet, packet_type):
            continue

        value = getter(packet)

        if value is None or record.event_time_ms < latest:
            continue

        if record.event_time_ms > latest:
            latest = record.event_time_ms
            candidates.clear()

        candidates.append((record, value))

    if not candidates:
        return ObservedValue(status=ObservationStatus.MISSING)

    evidence = _references(record for record, _ in candidates)

    first = candidates[0][1]

    if any(value != first for _, value in candidates):
        return ObservedValue(
            status=ObservationStatus.CONFLICT,
            evidence=evidence,
        )

    if any(record.quality_flag not in policy.accepted_quality for record, _ in candidates):
        return ObservedValue(
            status=ObservationStatus.UNUSABLE,
            evidence=evidence,
        )

    if (
        isinstance(
            first,
            (TelemetrySurface, TelemetryTrackCondition),
        )
        and first.value == "unknown"
    ):
        return ObservedValue(
            status=ObservationStatus.UNKNOWN,
            evidence=evidence,
        )

    status = ObservationStatus.CURRENT if cutoff - latest <= max_age else ObservationStatus.STALE

    return ObservedValue(
        status=status,
        value=first,
        evidence=evidence,
    )


def _earlier(
    records: list[TelemetryEnvelope],
    packet_type: type[P],
    event_time: int | None,
    policy: ReconstructionPolicy,
) -> Iterable[tuple[TelemetryEnvelope, P]]:
    if event_time is None:
        return

    for record in records:
        if (
            record.event_time_ms < event_time
            and record.quality_flag in policy.accepted_quality
            and isinstance(record.observation, packet_type)
        ):
            yield record, record.observation


def _conflict(
    value: ObservedValue[T],
    earlier: Iterable[TelemetryEnvelope] = (),
) -> ObservedValue[T]:
    evidence = {
        ref.fingerprint: ref
        for ref in (
            *value.evidence,
            *_references(earlier),
        )
    }

    return ObservedValue(
        status=ObservationStatus.CONFLICT,
        evidence=tuple(evidence.values()),
    )


def _issue(
    issues: list[ReconciliationIssue],
    code: str,
    subject: str,
    detail: str,
    evidence: tuple[ObservationReference, ...],
) -> None:
    issues.append(
        ReconciliationIssue(
            code=code,
            subject=subject,
            detail=detail,
            evidence=evidence,
        )
    )


def _driver_state(
    driver_id: str,
    groups: dict[TelemetryStreamKey, list[TelemetryEnvelope]],
    configuration: ObservedRaceConfiguration,
    policy: ReconstructionPolicy,
    cutoff: int,
    issues: list[ReconciliationIssue],
) -> ObservedDriverState:
    timing_history = groups.get(("timing", driver_id), [])
    tyre_history = groups.get(("tyre", driver_id), [])

    timing = _resolve(
        timing_history,
        TelemetryTiming,
        lambda p: p,
        cutoff,
        policy.timing_max_age_ms,
        policy,
    )

    tyre = _resolve(
        tyre_history,
        TelemetryTyreObservation,
        lambda p: p,
        cutoff,
        policy.tyre_max_age_ms,
        policy,
    )

    car = _resolve(
        groups.get(("car", driver_id), []),
        TelemetryCarSample,
        lambda p: p,
        cutoff,
        policy.car_max_age_ms,
        policy,
    )

    retirement = _resolve(
        timing_history,
        TelemetryTiming,
        lambda p: p.retired,
        cutoff,
        policy.timing_max_age_ms,
        policy,
    )

    packet = timing.value

    if packet is not None:
        if packet.completed_laps > configuration.scheduled_laps or (
            packet.position is not None and packet.position > len(configuration.driver_ids)
        ):
            timing = _conflict(timing)

            _issue(
                issues,
                "race_bounds",
                driver_id,
                "Timing outside declared race bounds.",
                timing.evidence,
            )
        else:
            contradictions = [
                record
                for record, old in _earlier(
                    timing_history,
                    TelemetryTiming,
                    timing.event_time_ms,
                    policy,
                )
                if old.completed_laps > packet.completed_laps
                or (old.retired is True and old.completed_laps < packet.completed_laps)
            ]

            if contradictions:
                timing = _conflict(timing, contradictions)

                _issue(
                    issues,
                    "timing_progress_conflict",
                    driver_id,
                    "Lap regression or progress after observed retirement.",
                    timing.evidence,
                )

    if retirement.value is False:
        retired = [
            record
            for record, old in _earlier(
                timing_history,
                TelemetryTiming,
                retirement.event_time_ms,
                policy,
            )
            if old.retired is True
        ]

        if retired:
            retirement = _conflict(retirement, retired)

            _issue(
                issues,
                "retirement_reversal",
                driver_id,
                "Retired status reversed without an explicit correction protocol.",
                retirement.evidence,
            )

    tyre_packet = tyre.value

    if tyre_packet is not None:
        contradictory_tyres: list[TelemetryEnvelope] = []

        for record, old_tyre in _earlier(
            tyre_history,
            TelemetryTyreObservation,
            tyre.event_time_ms,
            policy,
        ):
            same_set_regression = (
                tyre_packet.tyre_set_id is not None
                and tyre_packet.tyre_set_id == old_tyre.tyre_set_id
                and tyre_packet.age_laps is not None
                and old_tyre.age_laps is not None
                and tyre_packet.age_laps < old_tyre.age_laps
            )

            stint_regression = (
                tyre_packet.stint_number is not None
                and old_tyre.stint_number is not None
                and tyre_packet.stint_number < old_tyre.stint_number
            )

            if same_set_regression or stint_regression:
                contradictory_tyres.append(record)

        if contradictory_tyres:
            tyre = _conflict(tyre, contradictory_tyres)

            _issue(
                issues,
                "tyre_progress_conflict",
                driver_id,
                "Physical set age or stint number regressed.",
                tyre.evidence,
            )

    return ObservedDriverState(
        driver_id=driver_id,
        timing=timing,
        tyre=tyre,
        car=car,
        retirement=retirement,
    )


def _weather_state(
    records: list[TelemetryEnvelope],
    cutoff: int,
    policy: ReconstructionPolicy,
) -> ObservedWeatherState:
    def field(
        getter: Callable[[TelemetryWeather], T | None],
    ) -> ObservedValue[T]:
        return _resolve(
            records,
            TelemetryWeather,
            getter,
            cutoff,
            policy.weather_max_age_ms,
            policy,
        )

    return ObservedWeatherState(
        air_temperature_celsius=field(lambda p: p.air_temperature_celsius),
        track_temperature_celsius=field(lambda p: p.track_temperature_celsius),
        humidity_percent=field(lambda p: p.humidity_percent),
        pressure_hpa=field(lambda p: p.pressure_hpa),
        wind_speed_mps=field(lambda p: p.wind_speed_mps),
        rainfall=field(lambda p: p.rainfall),
        surface=field(lambda p: p.surface),
    )


def _control_state(
    subject: str,
    records: list[TelemetryEnvelope],
    cutoff: int,
    policy: ReconstructionPolicy,
) -> ObservedControlState:
    def field(
        getter: Callable[[TelemetryRaceControl], T | None],
    ) -> ObservedValue[T]:
        return _resolve(
            records,
            TelemetryRaceControl,
            getter,
            cutoff,
            policy.control_max_age_ms,
            policy,
        )

    return ObservedControlState(
        subject=subject,
        condition=field(lambda p: p.condition),
        pit_lane_closed=field(lambda p: p.pit_lane_closed),
        message=field(lambda p: p.message),
    )


def reconstruct_observed_state(
    view: TelemetryView,
    configuration: ObservedRaceConfiguration,
    policy: ReconstructionPolicy | None = None,
) -> ObservedRaceState:
    """Reconstruct only observations available at the supplied decision cutoff."""

    view = TelemetryView.model_validate(view)

    configuration = ObservedRaceConfiguration.model_validate(configuration)

    policy = ReconstructionPolicy.model_validate(policy or ReconstructionPolicy())

    if view.session != configuration.session:
        raise TelemetryReconstructionError("Observed-state session mismatch.")

    groups: dict[
        TelemetryStreamKey,
        list[TelemetryEnvelope],
    ] = {}

    for record in view.records:
        groups.setdefault(
            record.stream_key,
            [],
        ).append(record)

    issues: list[ReconciliationIssue] = []

    for (kind, subject), records in sorted(groups.items()):
        if kind in ("timing", "tyre", "car") and subject not in configuration.driver_ids:
            _issue(
                issues,
                "unknown_driver",
                subject,
                f"Unrostered {kind} stream.",
                _references(records),
            )

        elif (
            kind == "race_control"
            and subject.startswith("driver:")
            and subject.removeprefix("driver:") not in configuration.driver_ids
        ):
            _issue(
                issues,
                "unknown_driver",
                subject,
                "Unrostered driver control.",
                _references(records),
            )

    drivers = tuple(
        _driver_state(
            driver_id,
            groups,
            configuration,
            policy,
            view.cutoff_ms,
            issues,
        )
        for driver_id in configuration.driver_ids
    )

    positions: dict[
        int,
        list[ObservationReference],
    ] = {}

    counts: dict[int, int] = {}

    for driver in drivers:
        packet = driver.timing.current_value

        if packet is not None and packet.position is not None:
            positions.setdefault(
                packet.position,
                [],
            ).extend(driver.timing.evidence)

            counts[packet.position] = counts.get(packet.position, 0) + 1

    for position, count in sorted(counts.items()):
        if count > 1:
            _issue(
                issues,
                "position_collision",
                f"position:{position}",
                "Asynchronous timing positions overlap; " "classification is not inferred.",
                tuple(positions[position]),
            )

    subjects = {
        "session",
        *(subject for kind, subject in groups if kind == "race_control"),
    }

    controls = tuple(
        _control_state(
            subject,
            groups.get(("race_control", subject), []),
            view.cutoff_ms,
            policy,
        )
        for subject in sorted(subjects)
        if not subject.startswith("driver:")
        or subject.removeprefix("driver:") in configuration.driver_ids
    )

    return ObservedRaceState(
        configuration=configuration,
        policy=policy,
        cutoff_ms=view.cutoff_ms,
        view_fingerprint=view.fingerprint(),
        drivers=drivers,
        weather=_weather_state(
            groups.get(("weather", "session"), []),
            view.cutoff_ms,
            policy,
        ),
        controls=controls,
        issues=tuple(issues),
    )


def verify_observed_state(
    view: TelemetryView,
    state: ObservedRaceState,
) -> None:
    """Reject a snapshot that cannot be reproduced from its claimed evidence."""

    state = ObservedRaceState.model_validate(state)

    expected = reconstruct_observed_state(
        view,
        state.configuration,
        state.policy,
    )

    if expected != state:
        raise TelemetryReconstructionError("Observed state does not match telemetry evidence.")


class TelemetryRaceStateTracker(TelemetryModel):
    """Immutable decision prefix; updates commit only if the whole batch is valid."""

    configuration: ObservedRaceConfiguration
    policy: ReconstructionPolicy
    journal: TelemetryJournal
    state: ObservedRaceState | None = None

    @model_validator(mode="after")
    def validate_tracker(self) -> TelemetryRaceStateTracker:
        if self.journal.session != self.configuration.session:
            raise TelemetryReconstructionError("Tracker session mismatch.")

        if self.state is None:
            if self.journal.records:
                raise TelemetryReconstructionError("Nonempty tracker requires a snapshot.")

            return self

        if self.state.configuration != self.configuration or self.state.policy != self.policy:
            raise TelemetryReconstructionError("Tracker snapshot configuration mismatch.")

        last = self.journal.last_available_time_ms

        if last is not None and last > self.state.cutoff_ms:
            raise TelemetryReconstructionError("Tracker contains future receipts.")

        verify_observed_state(
            self.journal.as_of(self.state.cutoff_ms),
            self.state,
        )

        return self

    @classmethod
    def start(
        cls,
        configuration: ObservedRaceConfiguration,
        policy: ReconstructionPolicy | None = None,
        *,
        maximum_records: int = DEFAULT_MAXIMUM_RECORDS,
    ) -> TelemetryRaceStateTracker:
        return cls(
            configuration=configuration,
            policy=policy or ReconstructionPolicy(),
            journal=TelemetryJournal(
                session=configuration.session,
                maximum_records=maximum_records,
            ),
        )

    @classmethod
    def resume(
        cls,
        journal: TelemetryJournal,
        configuration: ObservedRaceConfiguration,
        cutoff_ms: int,
        policy: ReconstructionPolicy | None = None,
    ) -> TelemetryRaceStateTracker:
        policy = policy or ReconstructionPolicy()

        last = journal.last_available_time_ms

        if last is not None and last > cutoff_ms:
            raise TelemetryReconstructionError("Resume requires only the received prefix.")

        state = reconstruct_observed_state(
            journal.as_of(cutoff_ms),
            configuration,
            policy,
        )

        return cls(
            configuration=configuration,
            policy=policy,
            journal=journal,
            state=state,
        )

    def advance(
        self,
        incoming: tuple[TelemetryEnvelope, ...],
        cutoff_ms: int,
    ) -> TelemetryRaceStateTracker:
        validate_clock(cutoff_ms)

        if self.state is not None and cutoff_ms < self.state.cutoff_ms:
            raise TelemetryReconstructionError("Decision clock cannot move backwards.")

        journal = self.journal.ingest(incoming)

        for record in journal.records[len(self.journal.records) :]:
            if record.available_time_ms > cutoff_ms:
                raise TelemetryReconstructionError("Receipt lies after the new decision cutoff.")

            if self.state is not None and record.available_time_ms <= self.state.cutoff_ms:
                raise TelemetryReconstructionError(
                    "Receipt would change a published decision prefix."
                )

        return self.resume(
            journal,
            self.configuration,
            cutoff_ms,
            self.policy,
        )
