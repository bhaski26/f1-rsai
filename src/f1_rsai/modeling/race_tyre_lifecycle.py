"""Auditable tyre lifecycle using shared physical inventory semantics."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_strategy_contract import (
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_tyre_inventory import PitInventoryPolicy
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_vehicle_inventory import (
    exchange_vehicle_inventory,
    synchronize_vehicle_inventory,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class SimulationTyreLifecyclePolicy:
    """Control eligibility of removed tyre sets."""

    allow_remounting: bool = False
    maximum_remount_age_laps: int = 40

    def __post_init__(self) -> None:
        if not isinstance(self.allow_remounting, bool):
            raise RaceSimulationError("Remounting policy must be boolean.")

        validate_integer(
            "maximum_remount_age_laps",
            self.maximum_remount_age_laps,
            minimum=0,
        )

        self.inventory_policy()

    def inventory_policy(self) -> PitInventoryPolicy:
        return PitInventoryPolicy(
            allow_remounting=self.allow_remounting,
            maximum_remount_age_laps=self.maximum_remount_age_laps,
        )

    def eligible_for_remounting(
        self,
        tyre: StrategyTyreSet,
    ) -> bool:
        return self.allow_remounting and tyre.age_laps < self.maximum_remount_age_laps

    def payload(self) -> dict[str, object]:
        return {
            "allow_remounting": self.allow_remounting,
            "maximum_remount_age_laps": self.maximum_remount_age_laps,
            "age_limit_inclusive": False,
            "initial_available_used_sets_permitted": True,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SimulationTyreLifecycleState:
    """Represent mounted and off-car tyre inventory."""

    mounted: StrategyTyreSet
    inventory: StrategyTyreInventory

    def __post_init__(self) -> None:
        synchronized = synchronize_vehicle_inventory(
            self.inventory,
            self.mounted,
        )

        if synchronized != self.inventory:
            raise RaceSimulationError("Mounted tyre inventory record mismatch.")

    @property
    def available_sets(self) -> tuple[StrategyTyreSet, ...]:
        return tuple(tyre for tyre in self.inventory.sets if tyre.available)

    @property
    def total_known_sets(self) -> int:
        return len(
            {
                self.mounted.set_id,
                *(tyre.set_id for tyre in self.inventory.sets),
            }
        )

    def payload(self) -> dict[str, object]:
        return {
            "mounted": self.mounted.payload(),
            "inventory": [
                tyre.payload()
                for tyre in sorted(
                    self.inventory.sets,
                    key=lambda item: item.set_id,
                )
            ],
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def synchronize_mounted_tyre(
    state: SimulationTyreLifecycleState,
    *,
    completed_laps: int,
) -> SimulationTyreLifecycleState:
    """Age the mounted set without changing off-car tyre wear."""

    validate_integer(
        "completed_laps",
        completed_laps,
        minimum=0,
    )

    mounted = replace(
        state.mounted,
        age_laps=state.mounted.age_laps + completed_laps,
    )

    return SimulationTyreLifecycleState(
        mounted=mounted,
        inventory=synchronize_vehicle_inventory(
            state.inventory,
            mounted,
        ),
    )


def calculate_tyre_exchange(
    state: SimulationTyreLifecycleState,
    replacement_set_id: str,
    policy: SimulationTyreLifecyclePolicy,
) -> SimulationTyreLifecycleState:
    """Apply the authoritative physical inventory exchange."""

    mounted, inventory = exchange_vehicle_inventory(
        state.inventory,
        state.mounted,
        replacement_set_id,
        policy.inventory_policy(),
    )

    result = SimulationTyreLifecycleState(
        mounted=mounted,
        inventory=inventory,
    )

    if result.total_known_sets != state.total_known_sets:
        raise RaceSimulationError("Tyre exchange violated inventory conservation.")

    return result


@dataclass(frozen=True, slots=True)
class SimulationTyreExchange:
    """Replay-validated physical tyre exchange."""

    before: SimulationTyreLifecycleState
    after: SimulationTyreLifecycleState
    replacement_set_id: str
    policy: SimulationTyreLifecyclePolicy

    def __post_init__(self) -> None:
        expected = calculate_tyre_exchange(
            self.before,
            self.replacement_set_id,
            self.policy,
        )

        if self.after != expected:
            raise RaceSimulationError("Tyre exchange replay mismatch.")

    @property
    def removed_tyre(self) -> StrategyTyreSet:
        return self.after.inventory.set_for(self.before.mounted.set_id)

    @property
    def mounted_tyre(self) -> StrategyTyreSet:
        return self.after.mounted

    @property
    def used_replacement(self) -> bool:
        return self.mounted_tyre.age_laps > 0

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "before_fingerprint": self.before.fingerprint(),
            "after_fingerprint": self.after.fingerprint(),
            "replacement_set_id": self.replacement_set_id,
            "policy_fingerprint": self.policy.fingerprint(),
            "removed_set_id": self.removed_tyre.set_id,
            "removed_age_laps": self.removed_tyre.age_laps,
            "mounted_age_laps": self.mounted_tyre.age_laps,
            "used_replacement": self.used_replacement,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class SimulationTyreLifecycleEngine:
    """Manage immutable physical tyre transitions."""

    def __init__(
        self,
        policy: SimulationTyreLifecyclePolicy | None = None,
    ) -> None:
        self.policy = policy if policy is not None else SimulationTyreLifecyclePolicy()

    def advance(
        self,
        state: SimulationTyreLifecycleState,
        *,
        completed_laps: int = 1,
    ) -> SimulationTyreLifecycleState:
        return synchronize_mounted_tyre(
            state,
            completed_laps=completed_laps,
        )

    def exchange(
        self,
        state: SimulationTyreLifecycleState,
        replacement_set_id: str,
    ) -> SimulationTyreExchange:
        return SimulationTyreExchange(
            before=state,
            after=calculate_tyre_exchange(
                state,
                replacement_set_id,
                self.policy,
            ),
            replacement_set_id=replacement_set_id,
            policy=self.policy,
        )
