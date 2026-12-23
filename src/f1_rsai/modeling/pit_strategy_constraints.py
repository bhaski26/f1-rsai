"""Configurable sporting and operational constraints for pit strategies."""

import itertools
from dataclasses import dataclass
from enum import Enum

from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
    validate_dry_compound,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_integer,
)

PIT_CONSTRAINT_VERSION = "1.0.0"


class PitConstraintError(PitStrategyError):
    """Invalid strategy constraint configuration."""


class PitConstraintCode(str, Enum):
    """Machine-readable strategy violation classifications."""

    MINIMUM_COMPOUNDS = "minimum_compounds"
    REQUIRED_COMPOUND = "required_compound"
    MINIMUM_STOPS = "minimum_stops"
    MAXIMUM_STOPS = "maximum_stops"
    MINIMUM_STINT_LENGTH = "minimum_stint_length"
    MAXIMUM_TYRE_AGE = "maximum_tyre_age"
    PROHIBITED_PIT_LAP = "prohibited_pit_lap"
    PIT_WINDOW = "pit_window"


@dataclass(frozen=True, slots=True)
class PitWindow:
    """Inclusive permitted pit-stop lap interval."""

    first_lap: int
    last_lap: int

    def __post_init__(self) -> None:
        validate_integer("first_lap", self.first_lap, minimum=1)
        validate_integer("last_lap", self.last_lap, minimum=1)

        if self.last_lap < self.first_lap:
            raise PitConstraintError("Pit window boundaries are reversed.")

    def contains(self, race_lap: int) -> bool:
        validate_integer("race_lap", race_lap, minimum=1)

        return self.first_lap <= race_lap <= self.last_lap

    def payload(self) -> dict[str, object]:
        return {
            "first_lap": self.first_lap,
            "last_lap": self.last_lap,
        }


@dataclass(frozen=True, slots=True)
class CompoundAgeLimit:
    """Maximum permitted modeled tyre age for one compound."""

    compound: TyreDegradationCompound
    maximum_age_laps: int

    def __post_init__(self) -> None:
        validate_dry_compound(self.compound)

        validate_integer(
            "maximum_age_laps",
            self.maximum_age_laps,
            minimum=1,
        )

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "maximum_age_laps": self.maximum_age_laps,
        }


@dataclass(frozen=True, slots=True)
class PitStrategyConstraints:
    """Explicit race-specific strategy feasibility configuration."""

    minimum_distinct_compounds: int = 2
    required_compounds: tuple[TyreDegradationCompound, ...] = ()
    minimum_total_stops: int = 0
    maximum_total_stops: int = 5
    minimum_future_stint_laps: int = 1
    compound_age_limits: tuple[CompoundAgeLimit, ...] = ()
    prohibited_pit_laps: tuple[int, ...] = ()
    permitted_pit_windows: tuple[PitWindow, ...] = ()
    exempt_initial_stint: bool = True
    exempt_final_stint: bool = False

    def __post_init__(self) -> None:
        validate_integer(
            "minimum_distinct_compounds",
            self.minimum_distinct_compounds,
            minimum=1,
        )

        if self.minimum_distinct_compounds > 3:
            raise PitConstraintError("Distinct compound requirement exceeds dry compounds.")

        validate_integer(
            "minimum_total_stops",
            self.minimum_total_stops,
        )

        validate_integer(
            "maximum_total_stops",
            self.maximum_total_stops,
        )

        if self.minimum_total_stops > self.maximum_total_stops:
            raise PitConstraintError("Minimum stops exceed maximum stops.")

        validate_integer(
            "minimum_future_stint_laps",
            self.minimum_future_stint_laps,
            minimum=1,
        )

        if not isinstance(self.required_compounds, tuple):
            raise PitConstraintError("Required compounds must be a tuple.")

        for compound in self.required_compounds:
            validate_dry_compound(compound)

        if len(set(self.required_compounds)) != len(self.required_compounds):
            raise PitConstraintError("Duplicate required compounds.")

        if not isinstance(self.compound_age_limits, tuple):
            raise PitConstraintError("Compound age limits must be a tuple.")

        if any(not isinstance(limit, CompoundAgeLimit) for limit in self.compound_age_limits):
            raise PitConstraintError("Invalid compound age limit.")

        compounds = [limit.compound for limit in self.compound_age_limits]

        if len(set(compounds)) != len(compounds):
            raise PitConstraintError("Duplicate compound age limits.")

        if not isinstance(self.prohibited_pit_laps, tuple):
            raise PitConstraintError("Prohibited pit laps must be a tuple.")

        for lap in self.prohibited_pit_laps:
            validate_integer(
                "prohibited_pit_lap",
                lap,
                minimum=1,
            )

        if len(set(self.prohibited_pit_laps)) != len(self.prohibited_pit_laps):
            raise PitConstraintError("Duplicate prohibited pit laps.")

        if not isinstance(self.permitted_pit_windows, tuple):
            raise PitConstraintError("Permitted pit windows must be a tuple.")

        if any(not isinstance(window, PitWindow) for window in self.permitted_pit_windows):
            raise PitConstraintError("Invalid permitted pit window.")

        windows = sorted(
            self.permitted_pit_windows,
            key=lambda item: item.first_lap,
        )

        for previous, current in itertools.pairwise(windows):
            if current.first_lap <= previous.last_lap:
                raise PitConstraintError("Overlapping pit windows.")

        if not isinstance(self.exempt_initial_stint, bool):
            raise PitConstraintError("Invalid initial stint exemption.")

        if not isinstance(self.exempt_final_stint, bool):
            raise PitConstraintError("Invalid final stint exemption.")

    def maximum_age_for(
        self,
        compound: TyreDegradationCompound,
    ) -> int | None:
        validate_dry_compound(compound)

        for limit in self.compound_age_limits:
            if limit.compound is compound:
                return limit.maximum_age_laps

        return None

    def pit_lap_permitted(self, race_lap: int) -> bool:
        validate_integer("race_lap", race_lap, minimum=1)

        if race_lap in self.prohibited_pit_laps:
            return False

        if not self.permitted_pit_windows:
            return True

        return any(window.contains(race_lap) for window in self.permitted_pit_windows)

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_CONSTRAINT_VERSION,
            "minimum_distinct_compounds": (self.minimum_distinct_compounds),
            "required_compounds": sorted(compound.value for compound in self.required_compounds),
            "minimum_total_stops": self.minimum_total_stops,
            "maximum_total_stops": self.maximum_total_stops,
            "minimum_future_stint_laps": (self.minimum_future_stint_laps),
            "compound_age_limits": [
                limit.payload()
                for limit in sorted(
                    self.compound_age_limits,
                    key=lambda item: item.compound.value,
                )
            ],
            "prohibited_pit_laps": sorted(self.prohibited_pit_laps),
            "permitted_pit_windows": [
                window.payload()
                for window in sorted(
                    self.permitted_pit_windows,
                    key=lambda item: item.first_lap,
                )
            ],
            "exempt_initial_stint": self.exempt_initial_stint,
            "exempt_final_stint": self.exempt_final_stint,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
