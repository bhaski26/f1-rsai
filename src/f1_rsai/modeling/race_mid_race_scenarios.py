"""Observed-prefix checkpoints and conditional future race-event scenarios."""

from dataclasses import asdict, dataclass, field

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventConfig,
    SimulationEventSchedule,
    SimulationIncident,
    SimulationIncidentKind,
    SimulationRaceEvent,
    SimulationWeather,
    event_random,
)
from f1_rsai.modeling.race_timed_contract import (
    RedFlagDirective,
    RestartMode,
    TimedRaceResult,
    TimedRaceSchedule,
    TimedRaceState,
    TimedTransitionKind,
)
from f1_rsai.modeling.race_timed_simulation import TimedRaceEngine
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)

MID_RACE_SCENARIO_VERSION = "1.0.0"


def verify_timed_history(
    engine: TimedRaceEngine,
    history: TimedRaceResult,
) -> None:
    """Recompute every transition, including model outputs and strategy decisions."""

    state = history.initial_state

    for transition in history.transitions:
        expected = engine.step(
            state,
            history.schedule,
        )

        if expected != transition:
            raise RaceSimulationError("Timed history failed deterministic replay.")

        state = expected.after


def observed_schedule(
    history: TimedRaceResult,
) -> TimedRaceSchedule:
    """Extract only events already encountered, never unobserved schedule entries."""

    initial = history.initial_state

    events = {proposal.event.race_lap: proposal.event for proposal in initial.pending}

    if initial.active_event is not None:
        events[initial.active_event.race_lap] = initial.active_event

    flags: dict[int, RedFlagDirective] = {}

    for lap in initial.served_red_flags:
        flag = history.schedule.flag_for(lap)

        if flag is None:
            raise RaceSimulationError("Missing observed red-flag directive.")

        flags[lap] = flag

    for transition in history.transitions:
        if transition.kind == TimedTransitionKind.EVENT:
            event = transition.after.active_event

            if event is None:
                raise RaceSimulationError("Observed activation lacks an event.")

            events[event.race_lap] = event

        if transition.red_flag is not None:
            flags[transition.red_flag.race_lap] = transition.red_flag

    if any(history.schedule.events.event_for(lap) != event for lap, event in events.items()):
        raise RaceSimulationError("Observed events disagree with supplied history.")

    if any(history.schedule.flag_for(lap) != flag for lap, flag in flags.items()):
        raise RaceSimulationError("Observed flags disagree with supplied history.")

    return TimedRaceSchedule(
        SimulationEventSchedule(
            history.schedule.events.scheduled_laps,
            tuple(events[lap] for lap in sorted(events)),
        ),
        tuple(flags[lap] for lap in sorted(flags)),
    )


@dataclass(frozen=True, slots=True)
class MidRaceCheckpoint:
    """A replayable prefix; supplied initial snapshots are trust boundaries."""

    history: TimedRaceResult

    def __post_init__(self) -> None:
        if self.history.race_finished:
            raise RaceSimulationError("Cannot branch a completed race.")

        if self.history.schedule != observed_schedule(self.history):
            raise RaceSimulationError("Checkpoint contains unobserved future events.")

    @classmethod
    def from_history(
        cls,
        history: TimedRaceResult,
    ) -> "MidRaceCheckpoint":
        return cls(
            TimedRaceResult(
                history.initial_state,
                observed_schedule(history),
                history.transitions,
            )
        )

    @property
    def state(self) -> TimedRaceState:
        return self.history.final_state

    @property
    def schedule(self) -> TimedRaceSchedule:
        return self.history.schedule

    @property
    def first_future_lap(self) -> int:
        if self.state.winner_id is not None:
            return self.schedule.events.scheduled_laps + 1

        latest = max(
            (event.race_lap for event in self.schedule.events.events),
            default=0,
        )

        return max(
            self.state.race_lap,
            latest + 1,
        )

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "version": MID_RACE_SCENARIO_VERSION,
                "history": self.history.fingerprint(),
                "state": self.state.fingerprint(),
                "first_future_lap": self.first_future_lap,
                "origin": "supplied_simulation_snapshot",
                "deployment_authorized": False,
            }
        )


@dataclass(frozen=True, slots=True)
class MidRaceScenarioConfig:
    event_configuration: SimulationEventConfig = field(default_factory=SimulationEventConfig)

    red_flag_probability: float = 0.001
    red_flag_suspension_seconds: float = 600.0
    rolling_restart_probability: float = 0.5
    pit_closure_probability: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(
            self.event_configuration,
            SimulationEventConfig,
        ):
            raise RaceSimulationError("Invalid conditional event configuration.")

        for name, value in (
            (
                "red_flag_probability",
                self.red_flag_probability,
            ),
            (
                "rolling_restart_probability",
                self.rolling_restart_probability,
            ),
            (
                "pit_closure_probability",
                self.pit_closure_probability,
            ),
        ):
            validate_finite_number(
                name,
                value,
                minimum=0.0,
                maximum=1.0,
            )

        validate_finite_number(
            "red_flag_suspension_seconds",
            self.red_flag_suspension_seconds,
            minimum=0.001,
        )

    def payload(self) -> dict[str, object]:
        return {
            "version": MID_RACE_SCENARIO_VERSION,
            "event_configuration": asdict(self.event_configuration),
            "red_flag_probability": self.red_flag_probability,
            "red_flag_suspension_seconds": (self.red_flag_suspension_seconds),
            "rolling_restart_probability": (self.rolling_restart_probability),
            "pit_closure_probability": self.pit_closure_probability,
            "historically_calibrated": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def conditional_schedule(
    checkpoint: MidRaceCheckpoint,
    configuration: MidRaceScenarioConfig,
    seed: int,
) -> TimedRaceSchedule:
    """Sample only future leader-lap events, conditional on observed weather and SC."""

    validate_integer(
        "seed",
        seed,
    )

    observed = checkpoint.schedule

    events = list(observed.events.events)

    flags = list(observed.red_flags)

    start = checkpoint.first_future_lap
    distance = observed.events.scheduled_laps

    if start > distance:
        return observed

    config = configuration.event_configuration

    previous = events[-1] if events else None

    weather = SimulationWeather.DRY if previous is None else previous.weather

    condition = PitTrackCondition.GREEN if previous is None else previous.condition

    remaining = 0

    if condition in (
        PitTrackCondition.SAFETY_CAR,
        PitTrackCondition.VIRTUAL_SAFETY_CAR,
    ):
        duration = (
            config.safety_car_duration_laps
            if condition == PitTrackCondition.SAFETY_CAR
            else config.virtual_safety_car_duration_laps
        )

        streak = 0
        expected_lap = start - 1

        for event in reversed(events):
            if event.condition != condition or event.race_lap != expected_lap:
                break

            streak += 1
            expected_lap -= 1

        remaining = max(0, duration - streak) if streak else 0

    if checkpoint.state.suspended_flag is not None or checkpoint.state.release_times:
        remaining = 0

        condition = PitTrackCondition.GREEN

    active = {driver.driver_id for driver in checkpoint.state.vehicle.race.running_drivers}

    already_flagged = {flag.race_lap for flag in flags}

    for lap in range(
        start,
        distance + 1,
    ):
        draw = event_random(
            seed,
            lap,
            "weather",
        ).random()

        if weather == SimulationWeather.DRY:
            if draw < config.rain_start_probability:
                weather = SimulationWeather.DAMP

        elif draw < config.rain_end_probability:
            weather = SimulationWeather.DRY

        elif weather == SimulationWeather.DAMP:
            weather = SimulationWeather.WET

        incidents = []

        for identity in sorted(active):
            draw = event_random(
                seed,
                lap,
                f"incident:{identity}",
            ).random()

            major = config.major_incident_probability

            mechanical = config.mechanical_retirement_probability

            minor = config.minor_incident_probability

            if draw < major:
                incidents.append(
                    SimulationIncident(
                        identity,
                        SimulationIncidentKind.MAJOR,
                        retirement=True,
                    )
                )

                active.remove(identity)

            elif draw < major + mechanical:
                incidents.append(
                    SimulationIncident(
                        identity,
                        SimulationIncidentKind.MECHANICAL,
                        retirement=True,
                    )
                )

                active.remove(identity)

            elif draw < major + mechanical + minor:
                incidents.append(
                    SimulationIncident(
                        identity,
                        SimulationIncidentKind.MINOR,
                        delay_seconds=(config.minor_incident_delay_seconds),
                    )
                )

        if (
            lap not in already_flagged
            and event_random(
                seed,
                lap,
                "red_flag",
            ).random()
            < configuration.red_flag_probability
        ):
            rolling = (
                event_random(
                    seed,
                    lap,
                    "restart",
                ).random()
                < configuration.rolling_restart_probability
            )

            flags.append(
                RedFlagDirective(
                    lap,
                    configuration.red_flag_suspension_seconds,
                    (RestartMode.ROLLING if rolling else RestartMode.STANDING),
                )
            )

            remaining = 0
            condition = PitTrackCondition.GREEN

        if remaining == 0:
            condition = PitTrackCondition.GREEN

            draw = event_random(
                seed,
                lap,
                "neutralization",
            ).random()

            if (
                any(incident.kind == SimulationIncidentKind.MAJOR for incident in incidents)
                or draw < config.safety_car_probability
            ):
                condition = PitTrackCondition.SAFETY_CAR

                remaining = config.safety_car_duration_laps

            elif draw < (config.safety_car_probability + config.virtual_safety_car_probability):
                condition = PitTrackCondition.VIRTUAL_SAFETY_CAR

                remaining = config.virtual_safety_car_duration_laps

        events.append(
            SimulationRaceEvent(
                lap,
                condition=condition,
                weather=weather,
                incidents=tuple(incidents),
                pit_lane_closed=(
                    event_random(
                        seed,
                        lap,
                        "pit_closure",
                    ).random()
                    < configuration.pit_closure_probability
                ),
            )
        )

        remaining = max(
            0,
            remaining - 1,
        )

    return TimedRaceSchedule(
        SimulationEventSchedule(
            distance,
            tuple(events),
        ),
        tuple(
            sorted(
                flags,
                key=lambda flag: flag.race_lap,
            )
        ),
    )
