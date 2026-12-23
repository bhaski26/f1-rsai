"""Construct race simulation engines using fitted hierarchical inference."""

from dataclasses import dataclass, field

from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.race_adaptive_simulation import AdaptiveSimulationEngine
from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyConfig,
    SimulationStrategyProvider,
    retain_strategy,
)
from f1_rsai.modeling.race_event_simulation import EventSimulationEngine
from f1_rsai.modeling.race_phase5_inference_binding import (
    Phase5RaceInferenceBinding,
)
from f1_rsai.modeling.race_simulation_conditions import SimulationConditionConfig
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    require_identifier,
)
from f1_rsai.modeling.race_simulation_traffic import (
    SimulationTrafficConfig,
    SimulationTrafficModel,
)
from f1_rsai.modeling.race_timed_simulation import TimedRaceEngine
from f1_rsai.modeling.race_vehicle_dynamics import SimulationVehicleConfig
from f1_rsai.modeling.race_vehicle_simulation import VehicleSimulationEngine
from f1_rsai.modeling.race_weather_tyre_performance import (
    WeatherTyrePerformanceConfig,
)
from f1_rsai.modeling.race_weather_vehicle_model import WeatherCapableVehicleModel
from f1_rsai.modeling.tyre_degradation_contract import degradation_fingerprint


@dataclass(frozen=True, slots=True)
class FittedRaceEngineFactory:
    """Build engines sharing fitted dry and assumed wet inference."""

    circuit_id: str
    binding: Phase5RaceInferenceBinding
    vehicle_configuration: SimulationVehicleConfig
    pit_loss: PitLossModel

    traffic_configuration: SimulationTrafficConfig = field(default_factory=SimulationTrafficConfig)

    condition_configuration: SimulationConditionConfig = field(
        default_factory=SimulationConditionConfig
    )

    strategy_configuration: SimulationStrategyConfig = field(
        default_factory=SimulationStrategyConfig
    )

    weather_configuration: WeatherTyrePerformanceConfig | None = None

    def __post_init__(self) -> None:
        require_identifier(
            "circuit_id",
            self.circuit_id,
        )

        if self.pit_loss.circuit_profile.circuit_id != self.circuit_id:
            raise RaceSimulationError("Pit-loss circuit differs from simulation circuit.")

        if self.weather_configuration is not None and not isinstance(
            self.weather_configuration,
            WeatherTyrePerformanceConfig,
        ):
            raise RaceSimulationError("Invalid weather performance configuration.")

    @property
    def weather_enabled(self) -> bool:
        return self.weather_configuration is not None

    def vehicle_engine(self) -> VehicleSimulationEngine:
        vehicle_model = self.binding.adapter().vehicle_model(
            self.circuit_id,
            self.vehicle_configuration,
        )

        if self.weather_configuration is not None:
            return VehicleSimulationEngine(
                WeatherCapableVehicleModel(
                    vehicle_model,
                    self.weather_configuration,
                ),
                self.pit_loss,
                SimulationTrafficModel(self.traffic_configuration),
            )

        return VehicleSimulationEngine(
            vehicle_model,
            self.pit_loss,
            SimulationTrafficModel(self.traffic_configuration),
        )

    def event_engine(self) -> EventSimulationEngine:
        return EventSimulationEngine(
            self.vehicle_engine(),
            self.condition_configuration,
        )

    def adaptive_engine(
        self,
        strategy_provider: SimulationStrategyProvider = retain_strategy,
    ) -> AdaptiveSimulationEngine:
        return AdaptiveSimulationEngine(
            self.event_engine(),
            strategy_provider,
            self.strategy_configuration,
        )

    def timed_engine(
        self,
        strategy_provider: SimulationStrategyProvider = retain_strategy,
    ) -> TimedRaceEngine:
        """Build the opt-in chronological lap-crossing engine."""

        return TimedRaceEngine(
            self.event_engine(),
            strategy_provider,
            self.strategy_configuration,
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "circuit_id": self.circuit_id,
            "binding_fingerprint": self.binding.fingerprint(),
            "vehicle_configuration": (self.vehicle_configuration.payload()),
            "traffic_configuration": (self.traffic_configuration.payload()),
            "condition_configuration": (self.condition_configuration.payload()),
            "strategy_configuration": (self.strategy_configuration.payload()),
            "deployment_authorized": False,
        }

        if self.weather_configuration is not None:
            payload.update(
                {
                    "weather_enabled": True,
                    "weather_configuration": (self.weather_configuration.payload()),
                    "wet_degradation_source": "assumed_weather_model",
                    "wet_weather_historically_calibrated": False,
                }
            )

        return payload

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
