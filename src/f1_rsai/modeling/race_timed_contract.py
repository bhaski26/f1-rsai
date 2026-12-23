"""Contracts and replay operations for opt-in chronological lap crossings."""

from dataclasses import dataclass, replace
from enum import StrEnum
from math import floor

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_adaptive_strategy import SimulationStrategyDecision
from f1_rsai.modeling.race_event_simulation import SimulationEventLapAdjustment
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventSchedule,
    SimulationRaceEvent,
)
from f1_rsai.modeling.race_timed_traffic import (
    TimedTrackSample,
    TimedTrafficExposure,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationLap,
    VehicleSimulationState,
    advance_vehicle_entry,
    execute_vehicle_stop,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


class RestartMode(StrEnum):
    STANDING = "standing"
    ROLLING = "rolling"


@dataclass(frozen=True, slots=True)
class RedFlagDirective:
    """Suspend before the specified leader lap and restart at the same distance."""

    race_lap: int
    suspension_seconds: float
    restart_mode: RestartMode = RestartMode.STANDING
    release_interval_seconds: float | None = None
    restart_delay_seconds: float | None = None

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        validate_finite_number(
            "suspension_seconds",
            self.suspension_seconds,
            minimum=0.001,
        )

        if not isinstance(self.restart_mode, RestartMode):
            raise RaceSimulationError("Invalid restart mode.")

        for name, value in (
            ("release_interval_seconds", self.release_interval_seconds),
            ("restart_delay_seconds", self.restart_delay_seconds),
        ):
            if value is not None:
                validate_finite_number(
                    name,
                    value,
                    minimum=0.0,
                    maximum=120.0,
                )

    @property
    def release_interval(self) -> float:
        if self.release_interval_seconds is not None:
            return self.release_interval_seconds

        return 0.15 if self.restart_mode == RestartMode.STANDING else 0.8

    @property
    def restart_delay(self) -> float:
        if self.restart_delay_seconds is not None:
            return self.restart_delay_seconds

        return 2.0 if self.restart_mode == RestartMode.STANDING else 0.5

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "suspension_seconds": self.suspension_seconds,
            "restart_mode": self.restart_mode.value,
            "release_interval_seconds": self.release_interval,
            "restart_delay_seconds": self.restart_delay,
        }


@dataclass(frozen=True, slots=True)
class TimedRaceSchedule:
    events: SimulationEventSchedule
    red_flags: tuple[RedFlagDirective, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.events, SimulationEventSchedule):
            raise RaceSimulationError("Invalid timed event schedule.")

        if not isinstance(self.red_flags, tuple) or any(
            not isinstance(flag, RedFlagDirective) for flag in self.red_flags
        ):
            raise RaceSimulationError("Red-flag schedule must be immutable.")

        laps = tuple(flag.race_lap for flag in self.red_flags)

        if laps != tuple(sorted(set(laps))):
            raise RaceSimulationError("Red flags must be unique and chronological.")

        if any(lap > self.events.scheduled_laps for lap in laps):
            raise RaceSimulationError("Red flag exceeds scheduled distance.")

    def flag_for(self, race_lap: int) -> RedFlagDirective | None:
        return next(
            (flag for flag in self.red_flags if flag.race_lap == race_lap),
            None,
        )

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "events": self.events.fingerprint(),
                "red_flags": [flag.payload() for flag in self.red_flags],
                "historically_calibrated": False,
                "deployment_authorized": False,
            }
        )


@dataclass(frozen=True, slots=True)
class TimedLapProposal:
    lap: VehicleSimulationLap
    event: SimulationRaceEvent
    start_seconds: float
    adjustment: SimulationEventLapAdjustment
    traffic: TimedTrafficExposure

    def __post_init__(self) -> None:
        validate_finite_number(
            "start_seconds",
            self.start_seconds,
            minimum=0.0,
        )

        if (
            self.adjustment.driver_id != self.lap.driver_id
            or self.traffic.driver_id != self.lap.driver_id
        ):
            raise RaceSimulationError("Timed lap identity mismatch.")

        if self.event.pit_lane_closed and self.lap.executed_stop is not None:
            raise RaceSimulationError("Timed lap uses a closed pit lane at launch.")

        if self.lap.traffic_loss_seconds != self.traffic.loss_seconds:
            raise RaceSimulationError("Timed traffic accounting mismatch.")

    @property
    def driver_id(self) -> str:
        return self.lap.driver_id

    @property
    def duration_seconds(self) -> float:
        return self.lap.total_time_seconds + self.adjustment.total_seconds

    @property
    def finish_seconds(self) -> float:
        return self.start_seconds + self.duration_seconds

    @property
    def sample(self) -> TimedTrackSample:
        return TimedTrackSample(
            self.driver_id,
            self.lap.race_lap - 1,
            self.start_seconds,
            self.finish_seconds,
        )

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "lap": self.lap.payload(),
                "event": self.event.fingerprint(),
                "start_seconds": self.start_seconds,
                "adjustment": self.adjustment.payload(),
                "traffic": self.traffic.payload(),
            }
        )


@dataclass(frozen=True, slots=True)
class TimedRaceState:
    vehicle: VehicleSimulationState
    clock_seconds: float = 0.0
    suspension_seconds: float = 0.0
    pending: tuple[TimedLapProposal, ...] = ()
    active_event: SimulationRaceEvent | None = None
    suspended_flag: RedFlagDirective | None = None
    served_red_flags: tuple[int, ...] = ()
    release_times: tuple[tuple[str, float], ...] = ()
    incident_delays: tuple[tuple[str, float], ...] = ()
    restart_losses: tuple[tuple[str, float], ...] = ()
    forced_reviews: tuple[str, ...] = ()
    review_count: int = 0

    def __post_init__(self) -> None:
        race = self.vehicle.race

        if not race.configuration.allow_lapped_finishes:
            raise RaceSimulationError("Timed progression requires allow_lapped_finishes=True.")

        validate_finite_number(
            "clock_seconds",
            self.clock_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "suspension_seconds",
            self.suspension_seconds,
            minimum=0.0,
        )

        validate_integer("review_count", self.review_count)

        if any(driver.elapsed_time_seconds > self.clock_seconds + 1e-9 for driver in race.drivers):
            raise RaceSimulationError("Driver crossing lies beyond the race clock.")

        active_ids = {driver.driver_id for driver in race.running_drivers}

        if not isinstance(self.pending, tuple):
            raise RaceSimulationError("Pending laps must be immutable.")

        identities = tuple(proposal.driver_id for proposal in self.pending)

        if len(identities) != len(set(identities)) or not set(identities) <= active_ids:
            raise RaceSimulationError("Invalid pending lap field.")

        for proposal in self.pending:
            driver = race.driver_for(proposal.driver_id)
            entry = self.vehicle.entry_for(proposal.driver_id)
            lap = proposal.lap

            if lap.race_lap != driver.completed_laps + 1 or lap.dynamics.before != entry.vehicle:
                raise RaceSimulationError("Timed lap origin mismatch.")

            if (
                proposal.start_seconds < driver.elapsed_time_seconds
                or proposal.finish_seconds < self.clock_seconds - 1e-9
            ):
                raise RaceSimulationError("Timed lap chronology mismatch.")

            due = (
                entry.planned_stops[0]
                if entry.planned_stops and entry.planned_stops[0].pit_lap == lap.race_lap
                else None
            )

            if lap.executed_stop != due:
                raise RaceSimulationError("Timed pit allocation mismatch.")

            validate_finite_number(
                "timed_lap_duration",
                proposal.duration_seconds,
                minimum=race.configuration.minimum_lap_time_seconds,
                maximum=race.configuration.maximum_lap_time_seconds,
            )

        for records in (
            self.release_times,
            self.incident_delays,
            self.restart_losses,
        ):
            if not isinstance(records, tuple):
                raise RaceSimulationError("Timed controls must be immutable.")

            ids = tuple(identity for identity, _ in records)

            if len(ids) != len(set(ids)) or not set(ids) <= active_ids:
                raise RaceSimulationError("Invalid timed control field.")

            for _, value in records:
                validate_finite_number(
                    "timed_control",
                    value,
                    minimum=0.0,
                )

        if (
            not isinstance(self.forced_reviews, tuple)
            or len(set(self.forced_reviews)) != len(self.forced_reviews)
            or not set(self.forced_reviews) <= active_ids
        ):
            raise RaceSimulationError("Invalid forced strategy reviews.")

        if not isinstance(self.served_red_flags, tuple) or self.served_red_flags != tuple(
            sorted(set(self.served_red_flags))
        ):
            raise RaceSimulationError("Invalid served red-flag history.")

        if self.suspended_flag is not None:
            if race.track_condition != PitTrackCondition.RED or self.pending:
                raise RaceSimulationError("Suspended race cannot have progressing laps.")

            if self.suspended_flag.race_lap not in self.served_red_flags:
                raise RaceSimulationError("Suspension missing from red-flag history.")

        elif race.track_condition == PitTrackCondition.RED:
            raise RaceSimulationError("Red track condition requires a suspension.")

        elif self.active_event is not None and race.track_condition != self.active_event.condition:
            raise RaceSimulationError("Active event condition mismatch.")

        if self.winner_id is not None and set(identities) != active_ids:
            raise RaceSimulationError(
                "Drivers must cross on existing laps after the chequered flag."
            )

    @property
    def race_lap(self) -> int:
        race = self.vehicle.race

        return min(
            race.configuration.scheduled_laps,
            max(driver.completed_laps for driver in race.drivers) + 1,
        )

    @property
    def winner_id(self) -> str | None:
        race = self.vehicle.race

        return next(
            (
                driver.driver_id
                for driver in race.classification
                if driver.status == SimulationDriverStatus.FINISHED
                and driver.completed_laps == race.configuration.scheduled_laps
            ),
            None,
        )

    @property
    def race_finished(self) -> bool:
        return self.vehicle.race.race_finished

    @property
    def wall_clock_seconds(self) -> float:
        return self.clock_seconds + self.suspension_seconds

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "vehicle": self.vehicle.fingerprint(),
                "clock_seconds": self.clock_seconds,
                "suspension_seconds": self.suspension_seconds,
                "pending": [proposal.fingerprint() for proposal in self.pending],
                "active_event": (
                    None if self.active_event is None else self.active_event.fingerprint()
                ),
                "suspended_flag": (
                    None if self.suspended_flag is None else self.suspended_flag.payload()
                ),
                "served_red_flags": self.served_red_flags,
                "release_times": self.release_times,
                "incident_delays": self.incident_delays,
                "restart_losses": self.restart_losses,
                "forced_reviews": self.forced_reviews,
                "review_count": self.review_count,
            }
        )


def next_crossing(state: TimedRaceState) -> TimedLapProposal:
    if not state.pending:
        raise RaceSimulationError("No pending timed laps.")

    return min(
        state.pending,
        key=lambda proposal: (
            proposal.finish_seconds,
            state.vehicle.race.driver_for(proposal.driver_id).grid_position,
            proposal.driver_id,
        ),
    )


def complete_crossing(state: TimedRaceState) -> TimedRaceState:
    """Commit exactly one chronological crossing and its physical lap effects."""

    proposal = next_crossing(state)
    race = state.vehicle.race
    driver = race.driver_for(proposal.driver_id)
    entry = state.vehicle.entry_for(proposal.driver_id)
    lap = proposal.lap

    updated = advance_vehicle_entry(
        entry,
        lap.dynamics.after,
    )

    if lap.executed_stop is not None:
        updated = execute_vehicle_stop(
            updated,
            lap.executed_stop,
        )

    finished = state.winner_id is not None or lap.race_lap == race.configuration.scheduled_laps

    if finished:
        updated = replace(
            updated,
            planned_stops=(),
        )

    next_driver = replace(
        driver,
        completed_laps=lap.race_lap,
        elapsed_time_seconds=proposal.finish_seconds,
        status=(SimulationDriverStatus.FINISHED if finished else SimulationDriverStatus.RUNNING),
    )

    vehicle = replace(
        state.vehicle,
        race=replace(
            race,
            drivers=tuple(
                next_driver if item.driver_id == driver.driver_id else item for item in race.drivers
            ),
            revision=race.revision + 1,
        ),
        entries=tuple(
            updated if item.vehicle.driver_id == driver.driver_id else item
            for item in state.vehicle.entries
        ),
    )

    identity = driver.driver_id

    return replace(
        state,
        vehicle=vehicle,
        clock_seconds=proposal.finish_seconds,
        pending=tuple(item for item in state.pending if item.driver_id != identity),
        release_times=tuple(item for item in state.release_times if item[0] != identity),
        incident_delays=tuple(
            item for item in state.incident_delays if not finished or item[0] != identity
        ),
        restart_losses=tuple(
            item for item in state.restart_losses if not finished or item[0] != identity
        ),
        forced_reviews=tuple(
            item for item in state.forced_reviews if not finished or item != identity
        ),
    )


def suspend_race(
    state: TimedRaceState,
    flag: RedFlagDirective,
) -> TimedRaceState:
    if (
        state.suspended_flag is not None
        or state.winner_id is not None
        or state.race_finished
        or flag.race_lap != state.race_lap
        or flag.race_lap in state.served_red_flags
    ):
        raise RaceSimulationError("Invalid red-flag boundary.")

    race = state.vehicle.race

    return replace(
        state,
        vehicle=replace(
            state.vehicle,
            race=replace(
                race,
                track_condition=PitTrackCondition.RED,
                revision=race.revision + 1,
            ),
        ),
        suspension_seconds=(state.suspension_seconds + flag.suspension_seconds),
        suspended_flag=flag,
        served_red_flags=(
            *state.served_red_flags,
            flag.race_lap,
        ),
        pending=(),
        release_times=(),
        incident_delays=(),
        restart_losses=(),
        forced_reviews=(),
    )


def restart_race(state: TimedRaceState) -> TimedRaceState:
    flag = state.suspended_flag

    if flag is None:
        raise RaceSimulationError("Race is not suspended.")

    race = state.vehicle.race

    running = tuple(
        driver for driver in race.classification if driver.status == SimulationDriverStatus.RUNNING
    )

    return replace(
        state,
        vehicle=replace(
            state.vehicle,
            race=replace(
                race,
                track_condition=PitTrackCondition.GREEN,
                revision=race.revision + 1,
            ),
        ),
        active_event=None,
        suspended_flag=None,
        release_times=tuple(
            (
                driver.driver_id,
                state.clock_seconds + flag.restart_delay + index * flag.release_interval,
            )
            for index, driver in enumerate(running)
        ),
        forced_reviews=tuple(sorted(driver.driver_id for driver in running)),
    )


class TimedTransitionKind(StrEnum):
    EVENT = "event"
    CROSSING = "crossing"
    RED_FLAG = "red_flag"
    RESTART = "restart"


@dataclass(frozen=True, slots=True)
class TimedRaceTransition:
    before: TimedRaceState
    after: TimedRaceState
    kind: TimedTransitionKind
    prepared: TimedRaceState | None = None
    decisions: tuple[SimulationStrategyDecision, ...] = ()
    red_flag: RedFlagDirective | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TimedTransitionKind):
            raise RaceSimulationError("Invalid timed transition kind.")

        if self.kind != TimedTransitionKind.RED_FLAG and self.red_flag is not None:
            raise RaceSimulationError("Unexpected red-flag directive.")

        if not isinstance(self.decisions, tuple):
            raise RaceSimulationError("Timed decisions must be immutable.")

        if self.before.race_finished:
            raise RaceSimulationError("Cannot transition a finished timed race.")

        if self.before.vehicle.race.configuration != self.after.vehicle.race.configuration:
            raise RaceSimulationError("Timed race configuration changed.")

        if self.kind == TimedTransitionKind.CROSSING:
            if self.prepared is None:
                raise RaceSimulationError("Missing prepared timed crossing.")

            if (
                self.prepared.vehicle.race != self.before.vehicle.race
                or self.prepared.clock_seconds != self.before.clock_seconds
            ):
                raise RaceSimulationError("Preparation advanced race time.")

            if self.prepared.review_count != self.before.review_count + len(self.decisions):
                raise RaceSimulationError("Timed review accounting mismatch.")

            if self.after != complete_crossing(self.prepared):
                raise RaceSimulationError("Timed crossing replay mismatch.")

            return

        if self.prepared is not None or self.decisions:
            raise RaceSimulationError("Non-crossing transition cannot launch laps.")

        if self.kind == TimedTransitionKind.RED_FLAG:
            if self.red_flag is None or self.after != suspend_race(
                self.before,
                self.red_flag,
            ):
                raise RaceSimulationError("Red-flag replay mismatch.")

        elif self.kind == TimedTransitionKind.RESTART:
            if self.after != restart_race(self.before):
                raise RaceSimulationError("Restart replay mismatch.")

        elif self.kind == TimedTransitionKind.EVENT:
            if (
                self.after.clock_seconds != self.before.clock_seconds
                or self.after.suspension_seconds != self.before.suspension_seconds
            ):
                raise RaceSimulationError("Event activation changed race time.")

            for driver in self.before.vehicle.race.drivers:
                current = self.after.vehicle.race.driver_for(driver.driver_id)

                if (
                    current.completed_laps != driver.completed_laps
                    or current.elapsed_time_seconds != driver.elapsed_time_seconds
                ):
                    raise RaceSimulationError("Event activation advanced a driver.")

        else:
            raise RaceSimulationError("Invalid timed transition kind.")

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "before": self.before.fingerprint(),
                "after": self.after.fingerprint(),
                "kind": self.kind.value,
                "prepared": (None if self.prepared is None else self.prepared.fingerprint()),
                "decisions": [decision.fingerprint() for decision in self.decisions],
                "red_flag": (None if self.red_flag is None else self.red_flag.payload()),
            }
        )


@dataclass(frozen=True, slots=True)
class TimedClassificationEntry:
    position: int
    driver_id: str
    completed_laps: int
    laps_down: int
    elapsed_time_seconds: float
    status: SimulationDriverStatus
    classified: bool
    gap_seconds: float | None


def timed_classification(
    state: TimedRaceState,
    minimum_distance_fraction: float = 0.9,
) -> tuple[TimedClassificationEntry, ...]:
    """Report explicit lap deficits and an assumption-based distance threshold."""

    validate_finite_number(
        "minimum_distance_fraction",
        minimum_distance_fraction,
        minimum=0.0,
        maximum=1.0,
    )

    race = state.vehicle.race

    winner = None if state.winner_id is None else race.driver_for(state.winner_id)

    lead_laps = max(driver.completed_laps for driver in race.drivers)

    threshold = max(
        1,
        floor(lead_laps * minimum_distance_fraction),
    )

    return tuple(
        TimedClassificationEntry(
            position=index,
            driver_id=driver.driver_id,
            completed_laps=driver.completed_laps,
            laps_down=lead_laps - driver.completed_laps,
            elapsed_time_seconds=driver.elapsed_time_seconds,
            status=driver.status,
            classified=(
                state.race_finished and winner is not None and driver.completed_laps >= threshold
            ),
            gap_seconds=(
                max(
                    0.0,
                    driver.elapsed_time_seconds - winner.elapsed_time_seconds,
                )
                if winner is not None and driver.completed_laps == winner.completed_laps
                else None
            ),
        )
        for index, driver in enumerate(
            race.classification,
            1,
        )
    )


@dataclass(frozen=True, slots=True)
class TimedRaceResult:
    initial_state: TimedRaceState
    schedule: TimedRaceSchedule
    transitions: tuple[TimedRaceTransition, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.transitions, tuple):
            raise RaceSimulationError("Timed history must be immutable.")

        if (
            self.schedule.events.scheduled_laps
            != self.initial_state.vehicle.race.configuration.scheduled_laps
        ):
            raise RaceSimulationError("Timed result schedule distance mismatch.")

        previous = self.initial_state

        for transition in self.transitions:
            if transition.before != previous:
                raise RaceSimulationError("Discontinuous timed race history.")

            if (
                transition.kind == TimedTransitionKind.EVENT
                and transition.after.active_event
                != self.schedule.events.event_for(previous.race_lap)
            ):
                raise RaceSimulationError("Timed history event differs from schedule.")

            if (
                transition.kind == TimedTransitionKind.RED_FLAG
                and transition.red_flag != self.schedule.flag_for(previous.race_lap)
            ):
                raise RaceSimulationError("Timed history red flag differs from schedule.")

            previous = transition.after

    @property
    def final_state(self) -> TimedRaceState:
        return self.transitions[-1].after if self.transitions else self.initial_state

    @property
    def race_finished(self) -> bool:
        return self.final_state.race_finished

    @property
    def classification(self) -> tuple[TimedClassificationEntry, ...]:
        return timed_classification(self.final_state)

    @property
    def deployment_authorized(self) -> bool:
        return False

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "initial_state": self.initial_state.fingerprint(),
                "schedule": self.schedule.fingerprint(),
                "transitions": [transition.fingerprint() for transition in self.transitions],
                "deployment_authorized": False,
            }
        )
