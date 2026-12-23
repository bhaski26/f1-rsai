"""Physical tyre contracts for dry and wet race simulation."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_strategy_contract import (
    StrategyTyreSet,
    validate_identifier,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_weather_tyre_performance import (
    SIMULATION_TYRE_COMPOUNDS,
    WET_WEATHER_COMPOUNDS,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class SimulationTyreSet(StrategyTyreSet):
    """Physical tyre set supporting all simulated racing compounds."""

    def __post_init__(self) -> None:
        validate_identifier("set_id", self.set_id)

        if not isinstance(
            self.compound,
            TyreDegradationCompound,
        ):
            raise RaceSimulationError("Invalid simulation tyre compound.")

        if self.compound not in SIMULATION_TYRE_COMPOUNDS:
            raise RaceSimulationError("Unsupported simulation tyre compound.")

        validate_integer(
            "age_laps",
            self.age_laps,
        )

        if not isinstance(self.available, bool):
            raise RaceSimulationError("Tyre availability must be boolean.")

    @property
    def wet_weather_compound(self) -> bool:
        return self.compound in WET_WEATHER_COMPOUNDS

    @property
    def dry_strategy_compatible(self) -> bool:
        return not self.wet_weather_compound

    def as_dry_strategy_tyre(self) -> StrategyTyreSet:
        """Convert only compounds supported by Phase 6."""

        if not self.dry_strategy_compatible:
            raise RaceSimulationError("Wet-weather tyre cannot enter the dry strategy optimizer.")

        return StrategyTyreSet(
            set_id=self.set_id,
            compound=self.compound,
            age_laps=self.age_laps,
            available=self.available,
        )

    def payload(self) -> dict[str, object]:
        payload = StrategyTyreSet.payload(self)

        payload["contract"] = "simulation_physical_tyre"
        payload["wet_weather_compound"] = self.wet_weather_compound
        payload["dry_strategy_compatible"] = self.dry_strategy_compatible

        return payload
