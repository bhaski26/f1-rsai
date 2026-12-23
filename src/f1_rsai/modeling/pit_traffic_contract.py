"""Contracts for deterministic pit-exit and traffic forecasting."""

from dataclasses import dataclass
from enum import Enum

from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
    validate_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)

PIT_TRAFFIC_VERSION = "1.0.0"


class PitTrafficError(PitStrategyError):
    """Invalid traffic model input or result."""


class PitTrafficEvidence(str, Enum):
    ASSUMED = "assumed"
    SYNTHETIC = "synthetic"
    HISTORICAL_EXPLORATORY = "historical_exploratory"


class PitTrafficExposure(str, Enum):
    CLEAN_AIR = "clean_air"
    FOLLOWING = "following"
    CLOSE_FOLLOWING = "close_following"


@dataclass(frozen=True, slots=True)
class PitTrafficConfig:
    """Configurable traffic assumptions, not calibrated physical laws."""

    following_threshold_seconds: float = 2.0
    close_following_threshold_seconds: float = 1.0
    maximum_following_loss_seconds: float = 0.4
    maximum_close_following_loss_seconds: float = 0.8
    maximum_forecast_laps: int = 100

    def __post_init__(self) -> None:
        validate_finite_number(
            "following_threshold_seconds",
            self.following_threshold_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "close_following_threshold_seconds",
            self.close_following_threshold_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "maximum_following_loss_seconds",
            self.maximum_following_loss_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "maximum_close_following_loss_seconds",
            self.maximum_close_following_loss_seconds,
            minimum=0.0,
        )

        validate_integer(
            "maximum_forecast_laps",
            self.maximum_forecast_laps,
            minimum=1,
        )

        if self.close_following_threshold_seconds <= 0:
            raise PitTrafficError("Close-following threshold must be positive.")

        if self.following_threshold_seconds <= self.close_following_threshold_seconds:
            raise PitTrafficError("Following threshold must exceed close-following threshold.")

        if self.maximum_close_following_loss_seconds < self.maximum_following_loss_seconds:
            raise PitTrafficError("Close-following loss cannot be smaller than following loss.")

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_TRAFFIC_VERSION,
            "following_threshold_seconds": (self.following_threshold_seconds),
            "close_following_threshold_seconds": (self.close_following_threshold_seconds),
            "maximum_following_loss_seconds": (self.maximum_following_loss_seconds),
            "maximum_close_following_loss_seconds": (self.maximum_close_following_loss_seconds),
            "maximum_forecast_laps": self.maximum_forecast_laps,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitOpponentForecast:
    """Opponent passage times at successive race-lap timing boundaries."""

    driver_id: str
    first_lap: int
    passage_times_seconds: tuple[float, ...]
    pit_laps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        validate_identifier("driver_id", self.driver_id)

        validate_integer(
            "first_lap",
            self.first_lap,
            minimum=1,
        )

        if not isinstance(self.passage_times_seconds, tuple):
            raise PitTrafficError("Opponent passage times must be a tuple.")

        if not self.passage_times_seconds:
            raise PitTrafficError("Opponent forecast cannot be empty.")

        for value in self.passage_times_seconds:
            validate_finite_number(
                "passage_time_seconds",
                value,
                minimum=0.0,
            )

        for previous, current in zip(
            self.passage_times_seconds,
            self.passage_times_seconds[1:],
            strict=False,
        ):
            if current <= previous:
                raise PitTrafficError("Opponent passage times must increase strictly.")

        if not isinstance(self.pit_laps, tuple):
            raise PitTrafficError("Opponent pit laps must be a tuple.")

        for race_lap in self.pit_laps:
            validate_integer("opponent_pit_lap", race_lap, minimum=1)

            if not self.first_lap < race_lap <= self.last_lap:
                raise PitTrafficError("Opponent pit event is outside the forecast horizon.")

        if self.pit_laps != tuple(sorted(set(self.pit_laps))):
            raise PitTrafficError("Opponent pit laps must be unique and ordered.")

    def pits_on(self, race_lap: int) -> bool:
        validate_integer("race_lap", race_lap, minimum=1)
        self.passage_at(race_lap)
        return race_lap in self.pit_laps

    @property
    def last_lap(self) -> int:
        return self.first_lap + len(self.passage_times_seconds) - 1

    def passage_at(self, race_lap: int) -> float:
        validate_integer("race_lap", race_lap, minimum=1)

        if not self.first_lap <= race_lap <= self.last_lap:
            raise PitTrafficError("Requested lap is outside the opponent forecast.")

        return self.passage_times_seconds[race_lap - self.first_lap]

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "first_lap": self.first_lap,
            "pit_laps": list(self.pit_laps),
            "passage_times_seconds": list(self.passage_times_seconds),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitTrafficContext:
    """A common timing origin and explicit opponent forecasts."""

    driver_id: str
    circuit_id: str
    completed_laps: int
    elapsed_time_seconds: float
    opponents: tuple[PitOpponentForecast, ...]
    evidence: PitTrafficEvidence = PitTrafficEvidence.ASSUMED

    def __post_init__(self) -> None:
        validate_identifier("driver_id", self.driver_id)
        validate_identifier("circuit_id", self.circuit_id)

        validate_integer(
            "completed_laps",
            self.completed_laps,
            minimum=1,
        )

        validate_finite_number(
            "elapsed_time_seconds",
            self.elapsed_time_seconds,
            minimum=0.0,
        )

        if not isinstance(self.evidence, PitTrafficEvidence):
            raise PitTrafficError("Invalid traffic evidence.")

        if not isinstance(self.opponents, tuple):
            raise PitTrafficError("Opponents must be a tuple.")

        seen: set[str] = set()

        for opponent in self.opponents:
            if not isinstance(opponent, PitOpponentForecast):
                raise PitTrafficError("Invalid opponent forecast.")

            if opponent.driver_id == self.driver_id:
                raise PitTrafficError("The subject driver cannot be an opponent.")

            if opponent.driver_id in seen:
                raise PitTrafficError("Duplicate opponent driver.")

            if not (opponent.first_lap <= self.completed_laps <= opponent.last_lap):
                raise PitTrafficError("Opponent forecast does not cover the timing origin.")

            seen.add(opponent.driver_id)

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "circuit_id": self.circuit_id,
            "completed_laps": self.completed_laps,
            "elapsed_time_seconds": self.elapsed_time_seconds,
            "opponents": [
                opponent.payload()
                for opponent in sorted(
                    self.opponents,
                    key=lambda item: item.driver_id,
                )
            ],
            "evidence": self.evidence.value,
            "complete_field_verified": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
