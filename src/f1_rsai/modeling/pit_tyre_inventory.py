"""Immutable physical tyre inventory transitions for race strategies."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyError,
    StrategyTyreInventory,
    StrategyTyreSet,
    validate_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


class PitInventoryError(PitStrategyError):
    """Invalid tyre inventory transition."""


@dataclass(frozen=True, slots=True)
class PitInventoryPolicy:
    """Explicit policy governing removed tyre-set availability."""

    allow_remounting: bool = False
    maximum_remount_age_laps: int = 40

    def __post_init__(self) -> None:
        if not isinstance(self.allow_remounting, bool):
            raise PitInventoryError("Invalid remounting policy.")

        validate_integer(
            "maximum_remount_age_laps",
            self.maximum_remount_age_laps,
            minimum=1,
        )

    def payload(self) -> dict[str, object]:
        return {
            "allow_remounting": self.allow_remounting,
            "maximum_remount_age_laps": (self.maximum_remount_age_laps),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitInventoryState:
    """Race state paired with its complete off-car tyre inventory."""

    race_state: PitRaceState
    inventory: StrategyTyreInventory

    def __post_init__(self) -> None:
        if not isinstance(self.race_state, PitRaceState):
            raise PitInventoryError("Invalid race state.")

        if not isinstance(self.inventory, StrategyTyreInventory):
            raise PitInventoryError("Invalid tyre inventory.")

        mounted_id = self.race_state.current_tyre.set_id

        if any(tyre.set_id == mounted_id for tyre in self.inventory.sets):
            raise PitInventoryError("Mounted tyre appears in off-car inventory.")

    @property
    def total_tyre_sets(self) -> int:
        return len(self.inventory.sets) + 1

    def payload(self) -> dict[str, object]:
        return {
            "race_state": self.race_state.payload(),
            "inventory": self.inventory.payload(),
            "total_tyre_sets": self.total_tyre_sets,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def _advance_state(
    state: PitInventoryState,
    completed_laps: int,
) -> PitInventoryState:
    if not isinstance(state, PitInventoryState):
        raise PitInventoryError("Invalid inventory state.")

    validate_integer("completed_laps", completed_laps)

    race = state.race_state

    if completed_laps < race.completed_laps:
        raise PitInventoryError("Race state cannot move backward.")

    if completed_laps > race.scheduled_laps:
        raise PitInventoryError("Race distance exceeded.")

    additional_laps = completed_laps - race.completed_laps

    tyre = replace(
        race.current_tyre,
        age_laps=race.current_tyre.age_laps + additional_laps,
    )

    return PitInventoryState(
        race_state=replace(
            race,
            completed_laps=completed_laps,
            current_tyre=tyre,
        ),
        inventory=state.inventory,
    )


def _apply_stop(
    state: PitInventoryState,
    *,
    pit_lap: int,
    replacement_set_id: str,
    policy: PitInventoryPolicy,
) -> PitInventoryState:
    if not isinstance(state, PitInventoryState):
        raise PitInventoryError("Invalid inventory state.")

    if not isinstance(policy, PitInventoryPolicy):
        raise PitInventoryError("Invalid inventory policy.")

    validate_integer("pit_lap", pit_lap, minimum=1)
    validate_identifier("replacement_set_id", replacement_set_id)

    race = state.race_state

    if pit_lap <= race.completed_laps:
        raise PitInventoryError("Pit stop must occur on a strictly future lap.")

    if pit_lap >= race.scheduled_laps:
        raise PitInventoryError("Pit stop must occur before the final race lap.")

    replacement = state.inventory.set_for(replacement_set_id)

    if not replacement.available:
        raise PitInventoryError("Replacement tyre is unavailable.")

    advanced = _advance_state(state, pit_lap)
    old_tyre = advanced.race_state.current_tyre

    remount_available = (
        policy.allow_remounting and old_tyre.age_laps < policy.maximum_remount_age_laps
    )

    removed = replace(
        old_tyre,
        available=remount_available,
    )

    mounted = replace(
        replacement,
        available=False,
    )

    remaining_sets = tuple(
        tyre for tyre in state.inventory.sets if tyre.set_id != replacement_set_id
    )

    inventory = StrategyTyreInventory(
        tuple(
            sorted(
                (*remaining_sets, removed),
                key=lambda item: item.set_id,
            )
        )
    )

    compounds = set(race.used_compounds)
    compounds.add(mounted.compound)

    next_race = replace(
        advanced.race_state,
        current_tyre=mounted,
        used_compounds=tuple(sorted(compounds, key=lambda item: item.value)),
        completed_pit_stops=race.completed_pit_stops + 1,
    )

    result = PitInventoryState(
        race_state=next_race,
        inventory=inventory,
    )

    if result.total_tyre_sets != state.total_tyre_sets:
        raise PitInventoryError("Physical tyre-set count changed.")

    return result


@dataclass(frozen=True, slots=True)
class PitInventoryTransition:
    """Auditable transition produced by a planned tyre change."""

    before: PitInventoryState
    after: PitInventoryState
    pit_lap: int
    replacement_set_id: str
    policy: PitInventoryPolicy

    def __post_init__(self) -> None:
        expected = _apply_stop(
            self.before,
            pit_lap=self.pit_lap,
            replacement_set_id=self.replacement_set_id,
            policy=self.policy,
        )

        if self.after != expected:
            raise PitInventoryError("Inventory transition does not match requested stop.")

    @property
    def removed_tyre(self) -> StrategyTyreSet:
        return self.after.inventory.set_for(self.before.race_state.current_tyre.set_id)

    @property
    def mounted_tyre(self) -> StrategyTyreSet:
        return self.after.race_state.current_tyre

    @property
    def removed_tyre_reusable(self) -> bool:
        return self.removed_tyre.available

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "before_fingerprint": self.before.fingerprint(),
            "after_fingerprint": self.after.fingerprint(),
            "pit_lap": self.pit_lap,
            "replacement_set_id": self.replacement_set_id,
            "policy_fingerprint": self.policy.fingerprint(),
            "removed_tyre": self.removed_tyre.payload(),
            "mounted_tyre": self.mounted_tyre.payload(),
            "removed_tyre_reusable": self.removed_tyre_reusable,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitTyreInventoryEngine:
    """Advance race state and perform physical tyre changes."""

    def __init__(
        self,
        policy: PitInventoryPolicy | None = None,
    ) -> None:
        self.policy = policy if policy is not None else PitInventoryPolicy()

        if not isinstance(self.policy, PitInventoryPolicy):
            raise PitInventoryError("Invalid inventory policy.")

    def advance(
        self,
        state: PitInventoryState,
        *,
        completed_laps: int,
    ) -> PitInventoryState:
        return _advance_state(
            state,
            completed_laps,
        )

    def pit(
        self,
        state: PitInventoryState,
        *,
        pit_lap: int,
        replacement_set_id: str,
    ) -> PitInventoryTransition:
        after = _apply_stop(
            state,
            pit_lap=pit_lap,
            replacement_set_id=replacement_set_id,
            policy=self.policy,
        )

        return PitInventoryTransition(
            before=state,
            after=after,
            pit_lap=pit_lap,
            replacement_set_id=replacement_set_id,
            policy=self.policy,
        )
