"""Deterministic and seeded stochastic race-event generation."""

from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from random import Random

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    require_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


class SimulationWeather(StrEnum):
    DRY = "dry"
    DAMP = "damp"
    WET = "wet"


class SimulationIncidentKind(StrEnum):
    MINOR = "minor"
    MAJOR = "major"
    MECHANICAL = "mechanical"


@dataclass(frozen=True, slots=True)
class SimulationIncident:
    driver_id: str
    kind: SimulationIncidentKind
    delay_seconds: float = 0.0
    retirement: bool = False

    def __post_init__(self) -> None:
        require_identifier("driver_id", self.driver_id)

        if not isinstance(self.kind, SimulationIncidentKind):
            raise RaceSimulationError("Invalid incident kind.")

        validate_finite_number(
            "delay_seconds",
            self.delay_seconds,
            minimum=0.0,
            maximum=300.0,
        )

        if type(self.retirement) is not bool:
            raise RaceSimulationError("Invalid retirement flag.")

        if self.retirement and self.delay_seconds != 0.0:
            raise RaceSimulationError("Retirement cannot include a completed-lap delay.")

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "kind": self.kind.value,
            "delay_seconds": self.delay_seconds,
            "retirement": self.retirement,
        }


@dataclass(frozen=True, slots=True)
class SimulationRaceEvent:
    race_lap: int
    condition: PitTrackCondition = PitTrackCondition.GREEN
    weather: SimulationWeather = SimulationWeather.DRY
    incidents: tuple[SimulationIncident, ...] = ()
    pit_lane_closed: bool = False

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        if self.condition not in (
            PitTrackCondition.GREEN,
            PitTrackCondition.YELLOW,
            PitTrackCondition.SAFETY_CAR,
            PitTrackCondition.VIRTUAL_SAFETY_CAR,
        ):
            raise RaceSimulationError("Unsupported simulation track condition.")

        if not isinstance(self.weather, SimulationWeather):
            raise RaceSimulationError("Invalid weather.")

        if type(self.pit_lane_closed) is not bool:
            raise RaceSimulationError("Invalid pit-lane closure flag.")

        if not isinstance(self.incidents, tuple):
            raise RaceSimulationError("Incidents must be immutable.")

        identities = tuple(incident.driver_id for incident in self.incidents)

        if len(identities) != len(set(identities)):
            raise RaceSimulationError("Duplicate driver incidents.")

    def incident_for(
        self,
        driver_id: str,
    ) -> SimulationIncident | None:
        return next(
            (incident for incident in self.incidents if incident.driver_id == driver_id),
            None,
        )

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "condition": self.condition.value,
            "weather": self.weather.value,
            "incidents": [
                incident.payload()
                for incident in sorted(
                    self.incidents,
                    key=lambda item: item.driver_id,
                )
            ],
            "pit_lane_closed": self.pit_lane_closed,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SimulationEventSchedule:
    scheduled_laps: int
    events: tuple[SimulationRaceEvent, ...] = ()

    def __post_init__(self) -> None:
        validate_integer(
            "scheduled_laps",
            self.scheduled_laps,
            minimum=1,
        )

        if not isinstance(self.events, tuple):
            raise RaceSimulationError("Events must be immutable.")

        laps = tuple(event.race_lap for event in self.events)

        if laps != tuple(sorted(set(laps))):
            raise RaceSimulationError("Events must be unique and chronological.")

        if any(lap > self.scheduled_laps for lap in laps):
            raise RaceSimulationError("Event exceeds scheduled race distance.")

    def event_for(self, race_lap: int) -> SimulationRaceEvent:
        validate_integer(
            "race_lap",
            race_lap,
            minimum=1,
        )

        if race_lap > self.scheduled_laps:
            raise RaceSimulationError("Requested event exceeds race distance.")

        return next(
            (event for event in self.events if event.race_lap == race_lap),
            SimulationRaceEvent(race_lap),
        )

    def payload(self) -> dict[str, object]:
        return {
            "scheduled_laps": self.scheduled_laps,
            "events": [event.payload() for event in self.events],
            "historically_calibrated": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SimulationEventConfig:
    minor_incident_probability: float = 0.002
    major_incident_probability: float = 0.0005
    mechanical_retirement_probability: float = 0.0005
    safety_car_probability: float = 0.005
    virtual_safety_car_probability: float = 0.005
    rain_start_probability: float = 0.005
    rain_end_probability: float = 0.1
    safety_car_duration_laps: int = 3
    virtual_safety_car_duration_laps: int = 2
    minor_incident_delay_seconds: float = 3.0

    def __post_init__(self) -> None:
        probabilities = (
            self.minor_incident_probability,
            self.major_incident_probability,
            self.mechanical_retirement_probability,
            self.safety_car_probability,
            self.virtual_safety_car_probability,
            self.rain_start_probability,
            self.rain_end_probability,
        )

        for probability in probabilities:
            validate_finite_number(
                "event_probability",
                probability,
                minimum=0.0,
                maximum=1.0,
            )

        if sum(probabilities[:3]) > 1.0:
            raise RaceSimulationError("Combined incident probability exceeds one.")

        if sum(probabilities[3:5]) > 1.0:
            raise RaceSimulationError("Combined neutralization probability exceeds one.")

        validate_integer(
            "safety_car_duration_laps",
            self.safety_car_duration_laps,
            minimum=1,
        )

        validate_integer(
            "virtual_safety_car_duration_laps",
            self.virtual_safety_car_duration_laps,
            minimum=1,
        )

        validate_finite_number(
            "minor_incident_delay_seconds",
            self.minor_incident_delay_seconds,
            minimum=0.0,
            maximum=300.0,
        )


def event_random(
    seed: int,
    race_lap: int,
    channel: str,
) -> Random:
    material = f"{seed}:{race_lap}:{channel}".encode()

    derived_seed = int.from_bytes(
        sha256(material).digest(),
        byteorder="big",
    )

    return Random(derived_seed)


class SimulationEventGenerator:
    """Generate reproducible events without shared RNG state."""

    def __init__(
        self,
        configuration: SimulationEventConfig | None = None,
    ) -> None:
        self.configuration = configuration or SimulationEventConfig()

    def generate(
        self,
        scheduled_laps: int,
        driver_ids: tuple[str, ...],
        *,
        seed: int = 42,
    ) -> SimulationEventSchedule:
        validate_integer(
            "scheduled_laps",
            scheduled_laps,
            minimum=1,
        )

        validate_integer("seed", seed)

        if not driver_ids or len(set(driver_ids)) != len(driver_ids):
            raise RaceSimulationError("Unique driver identities required.")

        for driver_id in driver_ids:
            require_identifier("driver_id", driver_id)

        config = self.configuration

        events = []
        retired: set[str] = set()

        condition = PitTrackCondition.GREEN
        weather = SimulationWeather.DRY
        neutralization_remaining = 0

        for race_lap in range(1, scheduled_laps + 1):
            weather_draw = event_random(
                seed,
                race_lap,
                "weather",
            ).random()

            if weather == SimulationWeather.DRY:
                if weather_draw < config.rain_start_probability:
                    weather = SimulationWeather.DAMP

            elif weather_draw < config.rain_end_probability:
                weather = SimulationWeather.DRY

            elif weather == SimulationWeather.DAMP:
                weather = SimulationWeather.WET

            incidents = []

            for driver_id in sorted(driver_ids):
                if driver_id in retired:
                    continue

                draw = event_random(
                    seed,
                    race_lap,
                    f"incident:{driver_id}",
                ).random()

                major = config.major_incident_probability
                mechanical = config.mechanical_retirement_probability
                minor = config.minor_incident_probability

                if draw < major:
                    incidents.append(
                        SimulationIncident(
                            driver_id,
                            SimulationIncidentKind.MAJOR,
                            retirement=True,
                        )
                    )

                    retired.add(driver_id)

                elif draw < major + mechanical:
                    incidents.append(
                        SimulationIncident(
                            driver_id,
                            SimulationIncidentKind.MECHANICAL,
                            retirement=True,
                        )
                    )

                    retired.add(driver_id)

                elif draw < major + mechanical + minor:
                    incidents.append(
                        SimulationIncident(
                            driver_id,
                            SimulationIncidentKind.MINOR,
                            delay_seconds=(config.minor_incident_delay_seconds),
                        )
                    )

            if neutralization_remaining == 0:
                condition = PitTrackCondition.GREEN

                draw = event_random(
                    seed,
                    race_lap,
                    "neutralization",
                ).random()

                major_incident = any(
                    incident.kind == SimulationIncidentKind.MAJOR for incident in incidents
                )

                if major_incident or draw < config.safety_car_probability:
                    condition = PitTrackCondition.SAFETY_CAR
                    neutralization_remaining = config.safety_car_duration_laps

                elif draw < (config.safety_car_probability + config.virtual_safety_car_probability):
                    condition = PitTrackCondition.VIRTUAL_SAFETY_CAR
                    neutralization_remaining = config.virtual_safety_car_duration_laps

            events.append(
                SimulationRaceEvent(
                    race_lap=race_lap,
                    condition=condition,
                    weather=weather,
                    incidents=tuple(incidents),
                )
            )

            neutralization_remaining = max(
                0,
                neutralization_remaining - 1,
            )

        return SimulationEventSchedule(
            scheduled_laps,
            tuple(events),
        )
