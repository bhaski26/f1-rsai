"""Weather-independent physical tyre allocation validation."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_strategy_contract import (
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_vehicle_inventory import (
    exchange_vehicle_inventory,
    synchronize_vehicle_inventory,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PhysicalTyrePlan:
    """Project physical tyre exchanges independently of pace models."""

    completed_laps: int
    scheduled_laps: int
    mounted: StrategyTyreSet
    inventory: StrategyTyreInventory
    stops: tuple[PlannedPitStop, ...]
    policy: PitInventoryPolicy

    def __post_init__(self) -> None:
        validate_integer(
            "completed_laps",
            self.completed_laps,
        )

        validate_integer(
            "scheduled_laps",
            self.scheduled_laps,
            minimum=1,
        )

        if self.completed_laps > self.scheduled_laps:
            raise RaceSimulationError("Completed laps exceed scheduled distance.")

        if not isinstance(self.mounted, StrategyTyreSet):
            raise RaceSimulationError("Invalid mounted physical tyre.")

        if self.mounted.available:
            raise RaceSimulationError("Mounted tyre cannot be available.")

        if not isinstance(
            self.inventory,
            StrategyTyreInventory,
        ):
            raise RaceSimulationError("Invalid physical tyre inventory.")

        if not isinstance(
            self.policy,
            PitInventoryPolicy,
        ):
            raise RaceSimulationError("Invalid physical inventory policy.")

        if not isinstance(self.stops, tuple):
            raise RaceSimulationError("Physical pit stops must be immutable.")

        if (
            synchronize_vehicle_inventory(
                self.inventory,
                self.mounted,
            )
            != self.inventory
        ):
            raise RaceSimulationError("Mounted physical inventory age mismatch.")

        previous_lap = self.completed_laps

        for stop in self.stops:
            if not isinstance(stop, PlannedPitStop):
                raise RaceSimulationError("Invalid physical pit stop.")

            if not (previous_lap < stop.pit_lap < self.scheduled_laps):
                raise RaceSimulationError("Invalid physical pit-stop boundary.")

            previous_lap = stop.pit_lap

        self.project()

    def project(
        self,
    ) -> tuple[StrategyTyreSet, StrategyTyreInventory]:
        """Return the mounted tyre and inventory at race completion."""

        mounted = self.mounted
        inventory = self.inventory
        previous_lap = self.completed_laps

        for stop in self.stops:
            elapsed_laps = stop.pit_lap - previous_lap

            mounted = replace(
                mounted,
                age_laps=mounted.age_laps + elapsed_laps,
            )

            inventory = synchronize_vehicle_inventory(
                inventory,
                mounted,
            )

            mounted, inventory = exchange_vehicle_inventory(
                inventory,
                mounted,
                stop.tyre_set_id,
                self.policy,
            )

            previous_lap = stop.pit_lap

        mounted = replace(
            mounted,
            age_laps=(mounted.age_laps + self.scheduled_laps - previous_lap),
        )

        inventory = synchronize_vehicle_inventory(
            inventory,
            mounted,
        )

        return mounted, inventory

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        final_mounted, final_inventory = self.project()

        return {
            "completed_laps": self.completed_laps,
            "scheduled_laps": self.scheduled_laps,
            "mounted": self.mounted.payload(),
            "inventory": self.inventory.payload(),
            "stops": [stop.payload() for stop in self.stops],
            "policy": self.policy.payload(),
            "final_mounted": final_mounted.payload(),
            "final_inventory": final_inventory.payload(),
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
