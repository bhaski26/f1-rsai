"""Explicit race-neutralization scenarios for pit strategy forecasting."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyError,
    PitTrackCondition,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)

PIT_NEUTRALIZATION_VERSION = "1.0.0"

SUPPORTED_CONDITIONS = (
    PitTrackCondition.GREEN,
    PitTrackCondition.YELLOW,
    PitTrackCondition.SAFETY_CAR,
    PitTrackCondition.VIRTUAL_SAFETY_CAR,
)


class PitNeutralizationError(PitStrategyError):
    """Invalid race-neutralization scenario or forecast."""


@dataclass(frozen=True, slots=True)
class PitConditionPace:
    """Assumed condition-specific driving-time multiplier."""

    condition: PitTrackCondition
    driving_time_multiplier: float

    def __post_init__(self) -> None:
        if not isinstance(self.condition, PitTrackCondition):
            raise PitNeutralizationError("Invalid track condition.")

        if self.condition not in SUPPORTED_CONDITIONS:
            raise PitNeutralizationError("Unsupported track condition.")

        validate_finite_number(
            "driving_time_multiplier",
            self.driving_time_multiplier,
            minimum=1.0,
        )

        if self.condition == PitTrackCondition.GREEN and self.driving_time_multiplier != 1.0:
            raise PitNeutralizationError("Green-flag multiplier must equal one.")

    def payload(self) -> dict[str, object]:
        return {
            "condition": self.condition.value,
            "driving_time_multiplier": self.driving_time_multiplier,
        }


@dataclass(frozen=True, slots=True)
class PitNeutralizationConfig:
    """Explicit assumptions for neutralized race pace."""

    profiles: tuple[PitConditionPace, ...] = (
        PitConditionPace(PitTrackCondition.GREEN, 1.0),
        PitConditionPace(PitTrackCondition.YELLOW, 1.05),
        PitConditionPace(PitTrackCondition.SAFETY_CAR, 1.50),
        PitConditionPace(PitTrackCondition.VIRTUAL_SAFETY_CAR, 1.30),
    )

    def __post_init__(self) -> None:
        if not isinstance(self.profiles, tuple):
            raise PitNeutralizationError("Condition profiles must be a tuple.")

        seen: set[PitTrackCondition] = set()

        for profile in self.profiles:
            if not isinstance(profile, PitConditionPace):
                raise PitNeutralizationError("Invalid condition pace profile.")

            if profile.condition in seen:
                raise PitNeutralizationError("Duplicate condition pace profile.")

            seen.add(profile.condition)

        if seen != set(SUPPORTED_CONDITIONS):
            raise PitNeutralizationError("Every supported condition requires a pace profile.")

    def multiplier_for(
        self,
        condition: PitTrackCondition,
    ) -> float:
        for profile in self.profiles:
            if profile.condition == condition:
                return profile.driving_time_multiplier

        raise PitNeutralizationError("No pace profile for requested condition.")

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_NEUTRALIZATION_VERSION,
            "profiles": [
                profile.payload()
                for profile in sorted(
                    self.profiles,
                    key=lambda item: item.condition.value,
                )
            ],
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitConditionInterval:
    """Inclusive race-lap interval with a declared condition."""

    first_lap: int
    last_lap: int
    condition: PitTrackCondition

    def __post_init__(self) -> None:
        validate_integer(
            "first_lap",
            self.first_lap,
            minimum=1,
        )

        validate_integer(
            "last_lap",
            self.last_lap,
            minimum=1,
        )

        if self.last_lap < self.first_lap:
            raise PitNeutralizationError("Condition interval has reversed boundaries.")

        if not isinstance(self.condition, PitTrackCondition):
            raise PitNeutralizationError("Invalid interval condition.")

        if self.condition not in SUPPORTED_CONDITIONS:
            raise PitNeutralizationError("Unsupported interval condition.")

    def contains(self, race_lap: int) -> bool:
        return self.first_lap <= race_lap <= self.last_lap

    def payload(self) -> dict[str, object]:
        return {
            "first_lap": self.first_lap,
            "last_lap": self.last_lap,
            "condition": self.condition.value,
        }


@dataclass(frozen=True, slots=True)
class PitConditionScenario:
    """Deterministic future condition schedule.

    Unspecified future laps use the explicitly selected default condition.
    """

    race_state: PitRaceState
    intervals: tuple[PitConditionInterval, ...] = ()
    default_condition: PitTrackCondition = PitTrackCondition.GREEN

    def __post_init__(self) -> None:
        if not isinstance(self.race_state, PitRaceState):
            raise PitNeutralizationError("Invalid race state.")

        if self.race_state.track_condition not in SUPPORTED_CONDITIONS:
            raise PitNeutralizationError("Current race condition is unsupported.")

        if not isinstance(
            self.default_condition,
            PitTrackCondition,
        ):
            raise PitNeutralizationError("Invalid default condition.")

        if self.default_condition not in SUPPORTED_CONDITIONS:
            raise PitNeutralizationError("Unsupported default condition.")

        if not isinstance(self.intervals, tuple):
            raise PitNeutralizationError("Condition intervals must be a tuple.")

        previous_end = self.race_state.completed_laps

        for interval in self.intervals:
            if not isinstance(interval, PitConditionInterval):
                raise PitNeutralizationError("Invalid condition interval.")

            if interval.first_lap <= previous_end:
                raise PitNeutralizationError("Condition intervals overlap or are unordered.")

            if interval.last_lap > self.race_state.scheduled_laps:
                raise PitNeutralizationError("Condition interval exceeds race horizon.")

            previous_end = interval.last_lap

    def condition_at(
        self,
        race_lap: int,
    ) -> PitTrackCondition:
        validate_integer(
            "race_lap",
            race_lap,
            minimum=1,
        )

        if not (self.race_state.completed_laps < race_lap <= self.race_state.scheduled_laps):
            raise PitNeutralizationError("Requested lap is outside the scenario horizon.")

        for interval in self.intervals:
            if interval.contains(race_lap):
                return interval.condition

        return self.default_condition

    @property
    def neutralized_laps(self) -> int:
        return sum(
            self.condition_at(race_lap) != PitTrackCondition.GREEN
            for race_lap in range(
                self.race_state.completed_laps + 1,
                self.race_state.scheduled_laps + 1,
            )
        )

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_NEUTRALIZATION_VERSION,
            "race_state_fingerprint": self.race_state.fingerprint(),
            "intervals": [interval.payload() for interval in self.intervals],
            "default_condition": self.default_condition.value,
            "neutralized_laps": self.neutralized_laps,
            "future_conditions_known": False,
            "event_probability_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
