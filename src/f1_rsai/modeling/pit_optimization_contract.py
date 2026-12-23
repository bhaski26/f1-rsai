"""Validated contracts for deterministic pit strategy optimization."""

from dataclasses import dataclass
from enum import Enum

from f1_rsai.modeling.pit_strategy_contract import PitStrategyError
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)

PIT_OPTIMIZATION_VERSION = "1.0.0"


class PitOptimizationError(PitStrategyError):
    """Invalid or unsupported strategy optimization."""


class PitOptimizationBudgetError(PitOptimizationError):
    """Exhaustive search exceeded its configured candidate budget."""


class PitCandidateStatus(str, Enum):
    EVALUATED = "evaluated"
    INFEASIBLE = "infeasible"
    MODEL_DOMAIN = "model_domain"


@dataclass(frozen=True, slots=True)
class PitOptimizationConfig:
    """Explicit search boundaries and computational limits."""

    minimum_stops: int = 0
    maximum_stops: int = 2
    minimum_pit_lap: int = 1
    maximum_pit_lap: int = 100
    minimum_stop_spacing_laps: int = 1
    maximum_candidates: int = 100_000
    top_k: int = 10
    allow_remounting: bool = False
    maximum_remount_age_laps: int = 40

    def __post_init__(self) -> None:
        if not isinstance(self.allow_remounting, bool):
            raise PitOptimizationError("Invalid remounting policy.")

        for name, value, minimum in (
            ("maximum_remount_age_laps", self.maximum_remount_age_laps, 1),
            ("minimum_stops", self.minimum_stops, 0),
            ("maximum_stops", self.maximum_stops, 0),
            ("minimum_pit_lap", self.minimum_pit_lap, 1),
            ("maximum_pit_lap", self.maximum_pit_lap, 1),
            (
                "minimum_stop_spacing_laps",
                self.minimum_stop_spacing_laps,
                1,
            ),
            ("maximum_candidates", self.maximum_candidates, 1),
            ("top_k", self.top_k, 1),
        ):
            validate_integer(name, value, minimum=minimum)

        if self.minimum_stops > self.maximum_stops:
            raise PitOptimizationError("Invalid stop-count boundaries.")

        if self.minimum_pit_lap > self.maximum_pit_lap:
            raise PitOptimizationError("Invalid pit-lap boundaries.")

        if self.maximum_stops > 5:
            raise PitOptimizationError("Exhaustive optimization supports at most five stops.")

        if self.top_k > self.maximum_candidates:
            raise PitOptimizationError("top_k exceeds the candidate budget.")

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_OPTIMIZATION_VERSION,
            "minimum_stops": self.minimum_stops,
            "maximum_stops": self.maximum_stops,
            "minimum_pit_lap": self.minimum_pit_lap,
            "maximum_pit_lap": self.maximum_pit_lap,
            "minimum_stop_spacing_laps": (self.minimum_stop_spacing_laps),
            "maximum_candidates": self.maximum_candidates,
            "top_k": self.top_k,
            "allow_remounting": self.allow_remounting,
            "maximum_remount_age_laps": self.maximum_remount_age_laps,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
