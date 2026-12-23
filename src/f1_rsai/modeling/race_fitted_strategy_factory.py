"""Construct adaptive race engines with actual fitted strategy optimization."""

from dataclasses import dataclass, field

from f1_rsai.modeling.pit_dynamic_forecast_factory import (
    PitDynamicForecastFactory,
)
from f1_rsai.modeling.pit_optimization_contract import PitOptimizationConfig
from f1_rsai.modeling.pit_race_time_contract import PitRaceTimeConfig
from f1_rsai.modeling.pit_strategy_constraints import PitStrategyConstraints
from f1_rsai.modeling.race_adaptive_simulation import AdaptiveSimulationEngine
from f1_rsai.modeling.race_fitted_engine_factory import FittedRaceEngineFactory
from f1_rsai.modeling.race_strategy_optimizer_adapter import (
    SimulationFittedStrategyAgent,
)
from f1_rsai.modeling.race_timed_simulation import TimedRaceEngine
from f1_rsai.modeling.race_weather_strategy import WeatherResponsiveStrategyAgent
from f1_rsai.modeling.tyre_compound_offset_contract import TyreCompoundOffsetResult
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class FittedRaceStrategyFactory:
    """Build adaptive optimization using fitted race inference."""

    race_factory: FittedRaceEngineFactory

    pace_configuration: PitRaceTimeConfig = field(default_factory=PitRaceTimeConfig)

    constraints: PitStrategyConstraints = field(default_factory=PitStrategyConstraints)

    optimization_configuration: PitOptimizationConfig = field(default_factory=PitOptimizationConfig)

    minimum_improvement_seconds: float = 0.5

    offsets: TyreCompoundOffsetResult | None = None

    def __post_init__(self) -> None:
        validate_finite_number(
            "minimum_improvement_seconds",
            self.minimum_improvement_seconds,
            minimum=0.0,
        )

    def forecast_factory(self) -> PitDynamicForecastFactory:
        return PitDynamicForecastFactory(
            inference=self.race_factory.binding.inference,
            pit_loss=self.race_factory.pit_loss,
            pace_configuration=self.pace_configuration,
            constraints=self.constraints,
            optimization_configuration=self.optimization_configuration,
            early_age_policy=self.race_factory.binding.early_age_policy,
            offsets=self.offsets,
        )

    def strategy_agent(
        self,
    ) -> SimulationFittedStrategyAgent | WeatherResponsiveStrategyAgent:
        dry_agent = SimulationFittedStrategyAgent(
            self.forecast_factory(),
            self.race_factory.vehicle_configuration,
            minimum_improvement_seconds=self.minimum_improvement_seconds,
            binding=self.race_factory.binding,
        )

        if self.race_factory.weather_configuration is None:
            return dry_agent

        return WeatherResponsiveStrategyAgent(
            dry_agent,
            self.race_factory.pit_loss,
            self.race_factory.weather_configuration,
            constraints=self.constraints,
        )

    def adaptive_engine(self) -> AdaptiveSimulationEngine:
        return self.race_factory.adaptive_engine(self.strategy_agent())

    def timed_engine(self) -> TimedRaceEngine:
        return self.race_factory.timed_engine(self.strategy_agent())

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "race_factory_fingerprint": (self.race_factory.fingerprint()),
            "pace_configuration": (self.pace_configuration.payload()),
            "constraints": self.constraints.payload(),
            "optimization_configuration": (self.optimization_configuration.payload()),
            "minimum_improvement_seconds": (self.minimum_improvement_seconds),
            "offsets_fingerprint": (None if self.offsets is None else self.offsets.fingerprint()),
            "strategy_model": (
                "hybrid_fitted_dry_assumed_weather"
                if self.race_factory.weather_enabled
                else "fitted_adaptive_optimization"
            ),
            "anchor_kind": "synthetic_model_reference",
            "zero_age_anchor_supported": True,
            "observed_anchor": False,
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
