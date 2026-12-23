"""Hybrid fitted-dry and assumed-wet vehicle dynamics."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationVehicleLap,
    SimulationVehicleModel,
    SimulationVehicleState,
)
from f1_rsai.modeling.race_weather_tyre_performance import (
    WET_WEATHER_COMPOUNDS,
    WeatherTyrePerformanceConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
)


@dataclass(frozen=True, slots=True)
class AssumedWetVehicleLap(SimulationVehicleLap):
    """Vehicle progression using an assumed wet tyre model."""

    weather_configuration: WeatherTyrePerformanceConfig

    def __post_init__(self) -> None:
        if self.before.tyre.compound not in WET_WEATHER_COMPOUNDS:
            raise RaceSimulationError("Wet vehicle lap requires a wet-weather compound.")

        if not isinstance(self.weather_configuration, WeatherTyrePerformanceConfig):
            raise RaceSimulationError("Invalid wet vehicle configuration.")

        SimulationVehicleLap.__post_init__(self)

    @property
    def compound_offset_seconds(self) -> float:
        return 0.0

    @property
    def degradation_seconds(self) -> float:
        return self.weather_configuration.assumed_degradation(
            self.before.tyre.compound,
            self.before.tyre.age_laps,
        )

    def payload(self) -> dict[str, object]:
        payload = SimulationVehicleLap.payload(self)

        payload["degradation_source"] = "assumed_wet_weather_model"

        payload["weather_configuration"] = self.weather_configuration.fingerprint()

        payload["historically_calibrated"] = False
        payload["deployment_authorized"] = False

        return payload


class WeatherCapableVehicleModel(SimulationVehicleModel):
    """Preserve dry model behavior while supporting wet tyres."""

    def __init__(
        self,
        dry_model: SimulationVehicleModel,
        weather_configuration: WeatherTyrePerformanceConfig | None = None,
    ) -> None:
        if not isinstance(
            dry_model,
            SimulationVehicleModel,
        ):
            raise RaceSimulationError("Invalid underlying dry vehicle model.")

        super().__init__(dry_model.configuration)

        if weather_configuration is not None and not isinstance(
            weather_configuration, WeatherTyrePerformanceConfig
        ):
            raise RaceSimulationError("Invalid weather performance configuration.")

        self.dry_model = dry_model
        self.weather_configuration = weather_configuration or WeatherTyrePerformanceConfig()

    def advance(
        self,
        vehicle: SimulationVehicleState,
    ) -> SimulationVehicleLap:
        compound = vehicle.tyre.compound

        if compound in DRY_TYRE_COMPOUNDS:
            return self.dry_model.advance(vehicle)

        if compound not in WET_WEATHER_COMPOUNDS:
            raise RaceSimulationError("Unsupported vehicle tyre compound.")

        burn = self.configuration.fuel_burn_kg_per_lap

        if vehicle.fuel_kg + 1e-9 < burn:
            raise RaceSimulationError("Insufficient fuel for another lap.")

        after = replace(
            vehicle,
            fuel_kg=max(
                0.0,
                vehicle.fuel_kg - burn,
            ),
            tyre=replace(
                vehicle.tyre,
                age_laps=vehicle.tyre.age_laps + 1,
            ),
        )

        return AssumedWetVehicleLap(
            before=vehicle,
            after=after,
            configuration=self.configuration,
            weather_configuration=self.weather_configuration,
        )
