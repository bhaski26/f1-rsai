"""Deterministic undercut and overcut timing comparisons."""

from dataclasses import dataclass
from enum import Enum
from math import fsum

from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)


class PitStopTimingError(PitStrategyError):
    """Invalid pit-stop timing comparison."""


class PitTimingPreference(str, Enum):
    EARLIER_STOP = "earlier_stop"
    LATER_STOP = "later_stop"
    NEUTRAL = "neutral"


@dataclass(frozen=True, slots=True)
class PitTimingLap:
    """One future lap with explicitly separated time components."""

    race_lap: int
    driving_time_seconds: float
    pit_loss_seconds: float = 0.0
    warmup_loss_seconds: float = 0.0
    traffic_loss_seconds: float = 0.0

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        validate_finite_number(
            "driving_time_seconds",
            self.driving_time_seconds,
            minimum=1e-9,
        )

        validate_finite_number(
            "pit_loss_seconds",
            self.pit_loss_seconds,
        )

        for name, value in (
            ("warmup_loss_seconds", self.warmup_loss_seconds),
            ("traffic_loss_seconds", self.traffic_loss_seconds),
        ):
            validate_finite_number(
                name,
                value,
                minimum=0.0,
            )

        validate_finite_number(
            "total_time_seconds",
            self.total_time_seconds,
            minimum=1e-9,
        )

    @property
    def total_time_seconds(self) -> float:
        return fsum(
            (
                self.driving_time_seconds,
                self.pit_loss_seconds,
                self.warmup_loss_seconds,
                self.traffic_loss_seconds,
            )
        )

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "driving_time_seconds": self.driving_time_seconds,
            "pit_loss_seconds": self.pit_loss_seconds,
            "warmup_loss_seconds": self.warmup_loss_seconds,
            "traffic_loss_seconds": self.traffic_loss_seconds,
            "total_time_seconds": self.total_time_seconds,
        }


@dataclass(frozen=True, slots=True)
class PitTimingScenario:
    """A single-stop timing scenario over a common comparison horizon."""

    strategy_fingerprint: str
    pit_lap: int
    laps: tuple[PitTimingLap, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "strategy_fingerprint",
            self.strategy_fingerprint,
        )

        validate_integer(
            "pit_lap",
            self.pit_lap,
            minimum=1,
        )

        if not isinstance(self.laps, tuple) or not self.laps:
            raise PitStopTimingError("Scenario requires a nonempty tuple of laps.")

        if any(not isinstance(lap, PitTimingLap) for lap in self.laps):
            raise PitStopTimingError("Invalid timing lap.")

        lap_numbers = tuple(lap.race_lap for lap in self.laps)

        expected = tuple(
            range(
                lap_numbers[0],
                lap_numbers[-1] + 1,
            )
        )

        if lap_numbers != expected:
            raise PitStopTimingError("Scenario laps must be consecutive.")

        if not (self.start_lap <= self.pit_lap < self.end_lap):
            raise PitStopTimingError("Comparison must include a post-stop lap.")

        for lap in self.laps:
            if lap.race_lap != self.pit_lap and lap.pit_loss_seconds != 0.0:
                raise PitStopTimingError("Pit loss assigned to a non-stop lap.")

            if lap.race_lap <= self.pit_lap and lap.warmup_loss_seconds != 0.0:
                raise PitStopTimingError("Warm-up loss precedes tyre installation.")

        validate_finite_number(
            "total_time_seconds",
            self.total_time_seconds,
            minimum=1e-9,
        )

    @property
    def start_lap(self) -> int:
        return self.laps[0].race_lap

    @property
    def end_lap(self) -> int:
        return self.laps[-1].race_lap

    @property
    def total_time_seconds(self) -> float:
        return fsum(lap.total_time_seconds for lap in self.laps)

    def payload(self) -> dict[str, object]:
        return {
            "strategy_fingerprint": self.strategy_fingerprint,
            "pit_lap": self.pit_lap,
            "laps": [lap.payload() for lap in self.laps],
            "total_time_seconds": self.total_time_seconds,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitStopTimingResult:
    """Relative time advantage after both scenarios have stopped."""

    earlier: PitTimingScenario
    later: PitTimingScenario
    tolerance_seconds: float = 0.1

    def __post_init__(self) -> None:
        if not isinstance(self.earlier, PitTimingScenario):
            raise PitStopTimingError("Invalid earlier scenario.")

        if not isinstance(self.later, PitTimingScenario):
            raise PitStopTimingError("Invalid later scenario.")

        validate_finite_number(
            "tolerance_seconds",
            self.tolerance_seconds,
            minimum=0.0,
        )

        if self.earlier.pit_lap >= self.later.pit_lap:
            raise PitStopTimingError("Earlier stop must precede later stop.")

        if (
            self.earlier.start_lap != self.later.start_lap
            or self.earlier.end_lap != self.later.end_lap
        ):
            raise PitStopTimingError("Comparison horizons must match.")

        if self.earlier.strategy_fingerprint == self.later.strategy_fingerprint:
            raise PitStopTimingError("Compared strategies must be distinct.")

    @property
    def earlier_advantage_seconds(self) -> float:
        return self.later.total_time_seconds - self.earlier.total_time_seconds

    @property
    def later_advantage_seconds(self) -> float:
        return -self.earlier_advantage_seconds

    @property
    def preference(self) -> PitTimingPreference:
        advantage = self.earlier_advantage_seconds

        if advantage > self.tolerance_seconds + 1e-12:
            return PitTimingPreference.EARLIER_STOP

        if advantage < -self.tolerance_seconds - 1e-12:
            return PitTimingPreference.LATER_STOP

        return PitTimingPreference.NEUTRAL

    @property
    def driving_advantage_seconds(self) -> float:
        return fsum(lap.driving_time_seconds for lap in self.later.laps) - fsum(
            lap.driving_time_seconds for lap in self.earlier.laps
        )

    @property
    def pit_loss_advantage_seconds(self) -> float:
        return fsum(lap.pit_loss_seconds for lap in self.later.laps) - fsum(
            lap.pit_loss_seconds for lap in self.earlier.laps
        )

    @property
    def warmup_advantage_seconds(self) -> float:
        return fsum(lap.warmup_loss_seconds for lap in self.later.laps) - fsum(
            lap.warmup_loss_seconds for lap in self.earlier.laps
        )

    @property
    def traffic_advantage_seconds(self) -> float:
        return fsum(lap.traffic_loss_seconds for lap in self.later.laps) - fsum(
            lap.traffic_loss_seconds for lap in self.earlier.laps
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "earlier_fingerprint": self.earlier.fingerprint(),
            "later_fingerprint": self.later.fingerprint(),
            "tolerance_seconds": self.tolerance_seconds,
            "earlier_advantage_seconds": (self.earlier_advantage_seconds),
            "later_advantage_seconds": (self.later_advantage_seconds),
            "driving_advantage_seconds": (self.driving_advantage_seconds),
            "pit_loss_advantage_seconds": (self.pit_loss_advantage_seconds),
            "warmup_advantage_seconds": (self.warmup_advantage_seconds),
            "traffic_advantage_seconds": (self.traffic_advantage_seconds),
            "preference": self.preference.value,
            "position_gain_established": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitStopTimingAnalyzer:
    """Compare early and delayed stopping scenarios."""

    def __init__(
        self,
        *,
        tolerance_seconds: float = 0.1,
    ) -> None:
        validate_finite_number(
            "tolerance_seconds",
            tolerance_seconds,
            minimum=0.0,
        )

        self.tolerance_seconds = tolerance_seconds

    def compare(
        self,
        earlier: PitTimingScenario,
        later: PitTimingScenario,
    ) -> PitStopTimingResult:
        return PitStopTimingResult(
            earlier=earlier,
            later=later,
            tolerance_seconds=self.tolerance_seconds,
        )
