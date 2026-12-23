"""Condition-dependent pace and simultaneous overtaking constraints."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    RaceSimulationState,
)
from f1_rsai.modeling.race_simulation_events import SimulationWeather
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class SimulationConditionConfig:
    yellow_multiplier: float = 1.05
    safety_car_multiplier: float = 1.5
    virtual_safety_car_multiplier: float = 1.3
    damp_multiplier: float = 1.08
    wet_multiplier: float = 1.2
    safety_car_restart_loss_seconds: float = 1.0
    virtual_safety_car_restart_loss_seconds: float = 0.3
    minimum_following_gap_seconds: float = 0.2
    overtaking_advantage_seconds: float = 0.5

    def __post_init__(self) -> None:
        for value in (
            self.yellow_multiplier,
            self.safety_car_multiplier,
            self.virtual_safety_car_multiplier,
            self.damp_multiplier,
            self.wet_multiplier,
        ):
            validate_finite_number(
                "condition_multiplier",
                value,
                minimum=1.0,
                maximum=5.0,
            )

        for value in (
            self.safety_car_restart_loss_seconds,
            self.virtual_safety_car_restart_loss_seconds,
            self.minimum_following_gap_seconds,
            self.overtaking_advantage_seconds,
        ):
            validate_finite_number(
                "condition_adjustment",
                value,
                minimum=0.0,
                maximum=30.0,
            )

    def condition_multiplier(
        self,
        condition: PitTrackCondition,
    ) -> float:
        multipliers = {
            PitTrackCondition.GREEN: 1.0,
            PitTrackCondition.YELLOW: self.yellow_multiplier,
            PitTrackCondition.SAFETY_CAR: self.safety_car_multiplier,
            PitTrackCondition.VIRTUAL_SAFETY_CAR: (self.virtual_safety_car_multiplier),
        }

        if condition not in multipliers:
            raise RaceSimulationError("Unsupported simulation condition.")

        return multipliers[condition]

    def weather_multiplier(
        self,
        weather: SimulationWeather,
    ) -> float:
        return {
            SimulationWeather.DRY: 1.0,
            SimulationWeather.DAMP: self.damp_multiplier,
            SimulationWeather.WET: self.wet_multiplier,
        }[weather]

    def restart_loss(
        self,
        previous: PitTrackCondition,
        current: PitTrackCondition,
    ) -> float:
        if current != PitTrackCondition.GREEN:
            return 0.0

        if previous == PitTrackCondition.SAFETY_CAR:
            return self.safety_car_restart_loss_seconds

        if previous == PitTrackCondition.VIRTUAL_SAFETY_CAR:
            return self.virtual_safety_car_restart_loss_seconds

        return 0.0

    def payload(self) -> dict[str, object]:
        return {
            "yellow_multiplier": self.yellow_multiplier,
            "safety_car_multiplier": self.safety_car_multiplier,
            "virtual_safety_car_multiplier": (self.virtual_safety_car_multiplier),
            "damp_multiplier": self.damp_multiplier,
            "wet_multiplier": self.wet_multiplier,
            "safety_car_restart_loss_seconds": (self.safety_car_restart_loss_seconds),
            "virtual_safety_car_restart_loss_seconds": (
                self.virtual_safety_car_restart_loss_seconds
            ),
            "minimum_following_gap_seconds": (self.minimum_following_gap_seconds),
            "overtaking_advantage_seconds": (self.overtaking_advantage_seconds),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SimulationConditionAdjustment:
    driving_time_seconds: float
    condition: PitTrackCondition
    weather: SimulationWeather
    previous_condition: PitTrackCondition
    configuration: SimulationConditionConfig
    tyre_weather_penalty_seconds: float = 0.0

    def __post_init__(self) -> None:
        validate_finite_number(
            "driving_time_seconds",
            self.driving_time_seconds,
            minimum=0.001,
        )

        validate_finite_number(
            "tyre_weather_penalty_seconds",
            self.tyre_weather_penalty_seconds,
            minimum=0.0,
        )

    @property
    def weather_adjusted_seconds(self) -> float:
        return (
            self.driving_time_seconds * self.configuration.weather_multiplier(self.weather)
            + self.tyre_weather_penalty_seconds
        )

    @property
    def weather_delay_seconds(self) -> float:
        """Common surface slowdown, excluding the separate tyre mismatch loss."""
        return (
            self.driving_time_seconds * self.configuration.weather_multiplier(self.weather)
            - self.driving_time_seconds
        )

    @property
    def neutralization_delay_seconds(self) -> float:
        return self.weather_adjusted_seconds * (
            self.configuration.condition_multiplier(self.condition) - 1.0
        )

    @property
    def restart_loss_seconds(self) -> float:
        return self.configuration.restart_loss(
            self.previous_condition,
            self.condition,
        )

    @property
    def adjusted_driving_time_seconds(self) -> float:
        return (
            self.driving_time_seconds
            + self.weather_delay_seconds
            + self.tyre_weather_penalty_seconds
            + self.neutralization_delay_seconds
            + self.restart_loss_seconds
        )


@dataclass(frozen=True, slots=True)
class SimulationOvertakingResult:
    driver_id: str
    proposed_lap_time_seconds: float
    restriction_loss_seconds: float

    @property
    def adjusted_lap_time_seconds(self) -> float:
        return self.proposed_lap_time_seconds + self.restriction_loss_seconds


class SimulationOvertakingModel:
    """Apply same-lap passing restrictions using predicted arrival times."""

    def __init__(
        self,
        configuration: SimulationConditionConfig | None = None,
    ) -> None:
        self.configuration = configuration or SimulationConditionConfig()

    def evaluate(
        self,
        state: RaceSimulationState,
        proposed_lap_times: dict[str, float],
        *,
        condition: PitTrackCondition,
        pitting_drivers: tuple[str, ...] = (),
        incident_drivers: tuple[str, ...] = (),
    ) -> tuple[SimulationOvertakingResult, ...]:
        running_ids = {driver.driver_id for driver in state.running_drivers}

        if set(proposed_lap_times) != running_ids:
            raise RaceSimulationError("Incomplete overtaking lap-time proposals.")

        exempt = set(pitting_drivers) | set(incident_drivers)

        if not exempt <= running_ids:
            raise RaceSimulationError("Unknown overtaking exemption.")

        for lap_time in proposed_lap_times.values():
            validate_finite_number(
                "proposed_lap_time",
                lap_time,
                minimum=0.001,
            )

        results = []
        previous_arrival: float | None = None
        previous_lap: int | None = None

        for driver in state.classification:
            if driver.driver_id not in running_ids:
                continue

            proposed = proposed_lap_times[driver.driver_id]

            arrival = driver.elapsed_time_seconds + proposed
            adjusted_arrival = arrival

            if driver.completed_laps != previous_lap:
                previous_arrival = None

            if driver.driver_id not in exempt:
                if previous_arrival is not None and arrival < previous_arrival:
                    advantage = previous_arrival - arrival

                    passing_allowed = condition == PitTrackCondition.GREEN and advantage >= (
                        self.configuration.overtaking_advantage_seconds
                    )

                    if not passing_allowed:
                        adjusted_arrival = (
                            previous_arrival + self.configuration.minimum_following_gap_seconds
                        )

                previous_arrival = adjusted_arrival

            previous_lap = driver.completed_laps

            results.append(
                SimulationOvertakingResult(
                    driver_id=driver.driver_id,
                    proposed_lap_time_seconds=proposed,
                    restriction_loss_seconds=max(
                        0.0,
                        adjusted_arrival - arrival,
                    ),
                )
            )

        return tuple(
            sorted(
                results,
                key=lambda item: item.driver_id,
            )
        )
