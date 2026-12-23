"""Validated foundation contracts for pit-stop strategy optimization."""

from dataclasses import dataclass, replace
from enum import Enum

from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
    degradation_fingerprint,
    validate_integer,
)

PIT_STRATEGY_VERSION = "1.0.0"


class PitStrategyError(TyreDegradationError):
    """Invalid or unsupported pit-stop strategy."""


class PitTrackCondition(str, Enum):
    """Track conditions relevant to pit-stop decisions."""

    GREEN = "green"
    YELLOW = "yellow"
    SAFETY_CAR = "safety_car"
    VIRTUAL_SAFETY_CAR = "virtual_safety_car"
    RED = "red"
    UNKNOWN = "unknown"


class PitStrategyObjective(str, Enum):
    """Supported strategy optimization objectives."""

    MINIMUM_RACE_TIME = "minimum_race_time"
    RISK_ADJUSTED_RACE_TIME = "risk_adjusted_race_time"
    MAXIMUM_EXPECTED_POSITION = "maximum_expected_position"


def validate_identifier(name: str, value: str) -> None:
    """Require a nonempty canonical identifier."""
    if not isinstance(value, str) or not value.strip():
        raise PitStrategyError(f"{name} must be a nonempty identifier.")

    if value != value.strip():
        raise PitStrategyError(f"{name} contains surrounding whitespace.")


def validate_dry_compound(compound: TyreDegradationCompound) -> None:
    """Reject unsupported compounds."""
    if not isinstance(compound, TyreDegradationCompound):
        raise PitStrategyError("Invalid tyre compound.")

    if compound not in DRY_TYRE_COMPOUNDS:
        raise PitStrategyError("Only dry tyre compounds are supported.")


@dataclass(frozen=True, slots=True)
class StrategyTyreSet:
    """A uniquely identified physical tyre set."""

    set_id: str
    compound: TyreDegradationCompound
    age_laps: int
    available: bool = True

    def __post_init__(self) -> None:
        validate_identifier("set_id", self.set_id)
        validate_dry_compound(self.compound)
        validate_integer("age_laps", self.age_laps)

        if not isinstance(self.available, bool):
            raise PitStrategyError("available must be a boolean.")

    @property
    def fresh(self) -> bool:
        return self.age_laps == 0

    def payload(self) -> dict[str, object]:
        return {
            "set_id": self.set_id,
            "compound": self.compound.value,
            "age_laps": self.age_laps,
            "available": self.available,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitRaceState:
    """Race state at the end of the completed lap."""

    driver_id: str
    circuit_id: str
    completed_laps: int
    scheduled_laps: int
    current_tyre: StrategyTyreSet
    used_compounds: tuple[TyreDegradationCompound, ...]
    completed_pit_stops: int = 0
    track_condition: PitTrackCondition = PitTrackCondition.GREEN

    def __post_init__(self) -> None:
        validate_identifier("driver_id", self.driver_id)
        validate_identifier("circuit_id", self.circuit_id)

        validate_integer("completed_laps", self.completed_laps)
        validate_integer(
            "scheduled_laps",
            self.scheduled_laps,
            minimum=1,
        )
        validate_integer(
            "completed_pit_stops",
            self.completed_pit_stops,
        )

        if self.completed_laps > self.scheduled_laps:
            raise PitStrategyError("Completed laps exceed race distance.")

        if self.completed_pit_stops > self.completed_laps:
            raise PitStrategyError("Pit-stop count exceeds completed laps.")

        if not isinstance(self.current_tyre, StrategyTyreSet):
            raise PitStrategyError("Invalid current tyre set.")

        if self.current_tyre.available:
            raise PitStrategyError("Mounted tyre set cannot be available.")

        if not isinstance(self.track_condition, PitTrackCondition):
            raise PitStrategyError("Invalid track condition.")

        if not isinstance(self.used_compounds, tuple):
            raise PitStrategyError("Used compounds must be a tuple.")

        if not self.used_compounds:
            raise PitStrategyError("Used compounds cannot be empty.")

        for compound in self.used_compounds:
            validate_dry_compound(compound)

        if len(set(self.used_compounds)) != len(self.used_compounds):
            raise PitStrategyError("Duplicate used compounds.")

        if self.current_tyre.compound not in self.used_compounds:
            raise PitStrategyError("Current compound missing from race history.")

        if len(self.used_compounds) > self.completed_pit_stops + 1:
            raise PitStrategyError("Compound history exceeds possible stints.")

    @property
    def remaining_laps(self) -> int:
        return self.scheduled_laps - self.completed_laps

    @property
    def race_finished(self) -> bool:
        return self.remaining_laps == 0

    @property
    def next_lap(self) -> int | None:
        if self.race_finished:
            return None

        return self.completed_laps + 1

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "circuit_id": self.circuit_id,
            "completed_laps": self.completed_laps,
            "scheduled_laps": self.scheduled_laps,
            "current_tyre": self.current_tyre.payload(),
            "used_compounds": sorted(compound.value for compound in self.used_compounds),
            "completed_pit_stops": self.completed_pit_stops,
            "track_condition": self.track_condition.value,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class StrategyTyreInventory:
    """Tyre sets available for future pit-stop decisions."""

    sets: tuple[StrategyTyreSet, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.sets, tuple):
            raise PitStrategyError("Tyre inventory must be a tuple.")

        if any(not isinstance(item, StrategyTyreSet) for item in self.sets):
            raise PitStrategyError("Invalid tyre inventory entry.")

        identifiers = [item.set_id for item in self.sets]

        if len(set(identifiers)) != len(identifiers):
            raise PitStrategyError("Duplicate tyre-set identifier.")

    @property
    def available_sets(self) -> tuple[StrategyTyreSet, ...]:
        return tuple(
            sorted(
                (item for item in self.sets if item.available),
                key=lambda item: item.set_id,
            )
        )

    def set_for(self, set_id: str) -> StrategyTyreSet:
        for item in self.sets:
            if item.set_id == set_id:
                return item

        raise PitStrategyError(f"Unknown tyre set: {set_id}")

    def available_for(
        self,
        compound: TyreDegradationCompound,
    ) -> tuple[StrategyTyreSet, ...]:
        validate_dry_compound(compound)

        return tuple(item for item in self.available_sets if item.compound == compound)

    def payload(self) -> dict[str, object]:
        return {
            "sets": [
                item.payload()
                for item in sorted(
                    self.sets,
                    key=lambda item: item.set_id,
                )
            ],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PlannedPitStop:
    """A tyre change performed after completing a specified race lap."""

    pit_lap: int
    tyre_set_id: str

    def __post_init__(self) -> None:
        validate_integer("pit_lap", self.pit_lap, minimum=1)
        validate_identifier("tyre_set_id", self.tyre_set_id)

    def payload(self) -> dict[str, object]:
        return {
            "pit_lap": self.pit_lap,
            "tyre_set_id": self.tyre_set_id,
        }


@dataclass(frozen=True, slots=True)
class PitStrategyPlan:
    """Immutable future pit-stop schedule."""

    race_state: PitRaceState
    inventory: StrategyTyreInventory
    stops: tuple[PlannedPitStop, ...] = ()
    objective: PitStrategyObjective = PitStrategyObjective.MINIMUM_RACE_TIME
    allow_remounting: bool = False
    maximum_remount_age_laps: int = 40

    def __post_init__(self) -> None:
        if not isinstance(self.race_state, PitRaceState):
            raise PitStrategyError("Invalid race state.")

        if not isinstance(self.inventory, StrategyTyreInventory):
            raise PitStrategyError("Invalid tyre inventory.")

        if not isinstance(self.objective, PitStrategyObjective):
            raise PitStrategyError("Invalid strategy objective.")

        if not isinstance(self.stops, tuple):
            raise PitStrategyError("Pit stops must be a tuple.")

        mounted_id = self.race_state.current_tyre.set_id

        if any(item.set_id == mounted_id for item in self.inventory.sets):
            raise PitStrategyError("Mounted tyre set must not appear in future inventory.")

        if not isinstance(self.allow_remounting, bool):
            raise PitStrategyError("Invalid remounting policy.")

        validate_integer(
            "maximum_remount_age_laps",
            self.maximum_remount_age_laps,
            minimum=1,
        )

        if self.allow_remounting:
            self.replacement_tyres()
            return

        previous_lap = self.race_state.completed_laps
        consumed_sets: set[str] = set()

        for stop in self.stops:
            if not isinstance(stop, PlannedPitStop):
                raise PitStrategyError("Invalid planned pit stop.")

            if stop.pit_lap <= previous_lap:
                raise PitStrategyError("Pit stops must occur on strictly increasing future laps.")

            if stop.pit_lap >= self.race_state.scheduled_laps:
                raise PitStrategyError("Pit stop must occur before the final race lap.")

            tyre = self.inventory.set_for(stop.tyre_set_id)

            if not tyre.available:
                raise PitStrategyError("Planned tyre set is unavailable.")

            if tyre.set_id in consumed_sets:
                raise PitStrategyError("Planned tyre set is reused.")

            consumed_sets.add(tyre.set_id)
            previous_lap = stop.pit_lap

    def replacement_tyres(self) -> tuple[StrategyTyreSet, ...]:
        """Resolve physical replacement sets at their actual mounting ages."""
        if not self.allow_remounting:
            return tuple(self.inventory.set_for(stop.tyre_set_id) for stop in self.stops)

        from f1_rsai.modeling.pit_tyre_inventory import (
            PitInventoryPolicy,
            PitInventoryState,
            PitTyreInventoryEngine,
        )

        engine = PitTyreInventoryEngine(
            PitInventoryPolicy(
                allow_remounting=True,
                maximum_remount_age_laps=self.maximum_remount_age_laps,
            )
        )

        state = PitInventoryState(self.race_state, self.inventory)
        replacements: list[StrategyTyreSet] = []

        for stop in self.stops:
            if not isinstance(stop, PlannedPitStop):
                raise PitStrategyError("Invalid planned pit stop.")

            transition = engine.pit(
                state,
                pit_lap=stop.pit_lap,
                replacement_set_id=stop.tyre_set_id,
            )

            replacements.append(replace(transition.mounted_tyre, available=True))
            state = transition.after

        return tuple(replacements)

    @property
    def future_pit_stops(self) -> int:
        return len(self.stops)

    @property
    def total_pit_stops(self) -> int:
        return self.race_state.completed_pit_stops + self.future_pit_stops

    @property
    def final_compounds(self) -> tuple[TyreDegradationCompound, ...]:
        compounds = set(self.race_state.used_compounds)

        for tyre in self.replacement_tyres():
            compounds.add(tyre.compound)

        return tuple(sorted(compounds, key=lambda compound: compound.value))

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_STRATEGY_VERSION,
            "race_state": self.race_state.payload(),
            "inventory": self.inventory.payload(),
            "stops": [stop.payload() for stop in self.stops],
            "objective": self.objective.value,
            "allow_remounting": self.allow_remounting,
            "maximum_remount_age_laps": self.maximum_remount_age_laps,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
