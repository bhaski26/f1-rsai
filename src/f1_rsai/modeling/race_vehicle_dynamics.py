"""Vehicle dynamics and component-level race pace simulation."""

from dataclasses import dataclass, replace
from math import fsum

from f1_rsai.modeling.pit_strategy_contract import (
    StrategyTyreSet,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    require_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class SimulationCompoundProfile:
    compound: TyreDegradationCompound
    pace_offset_seconds: float
    degradation_seconds_per_lap: float
    quadratic_degradation_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise RaceSimulationError("Unsupported dry tyre compound.")

        validate_finite_number(
            "pace_offset_seconds",
            self.pace_offset_seconds,
            minimum=-20.0,
            maximum=20.0,
        )

        validate_finite_number(
            "degradation_seconds_per_lap",
            self.degradation_seconds_per_lap,
            minimum=0.0,
            maximum=5.0,
        )

        validate_finite_number(
            "quadratic_degradation_seconds",
            self.quadratic_degradation_seconds,
            minimum=0.0,
            maximum=1.0,
        )

    def degradation_at(self, age_laps: int) -> float:
        if type(age_laps) is not int or age_laps < 0:
            raise RaceSimulationError("Invalid tyre age.")

        return (
            self.degradation_seconds_per_lap * age_laps
            + self.quadratic_degradation_seconds * age_laps**2
        )

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "pace_offset_seconds": self.pace_offset_seconds,
            "degradation_seconds_per_lap": (self.degradation_seconds_per_lap),
            "quadratic_degradation_seconds": (self.quadratic_degradation_seconds),
        }


@dataclass(frozen=True, slots=True)
class SimulationVehicleConfig:
    compound_profiles: tuple[SimulationCompoundProfile, ...]
    fuel_burn_kg_per_lap: float = 1.8
    fuel_sensitivity_seconds_per_kg: float = 0.035
    maximum_fuel_kg: float = 110.0
    minimum_driving_time_seconds: float = 20.0
    maximum_driving_time_seconds: float = 600.0

    def __post_init__(self) -> None:
        if not isinstance(self.compound_profiles, tuple):
            raise RaceSimulationError("Compound profiles must be immutable.")

        compounds = [profile.compound for profile in self.compound_profiles]

        if len(compounds) != len(set(compounds)):
            raise RaceSimulationError("Duplicate compound profiles.")

        if set(compounds) != set(DRY_TYRE_COMPOUNDS):
            raise RaceSimulationError("Complete dry compound profiles required.")

        validate_finite_number(
            "fuel_burn_kg_per_lap",
            self.fuel_burn_kg_per_lap,
            minimum=0.001,
        )

        validate_finite_number(
            "fuel_sensitivity_seconds_per_kg",
            self.fuel_sensitivity_seconds_per_kg,
            minimum=0.0,
        )

        validate_finite_number(
            "maximum_fuel_kg",
            self.maximum_fuel_kg,
            minimum=self.fuel_burn_kg_per_lap,
        )

        validate_finite_number(
            "minimum_driving_time_seconds",
            self.minimum_driving_time_seconds,
            minimum=0.001,
        )

        validate_finite_number(
            "maximum_driving_time_seconds",
            self.maximum_driving_time_seconds,
            minimum=self.minimum_driving_time_seconds,
        )

    def profile_for(
        self,
        compound: TyreDegradationCompound,
    ) -> SimulationCompoundProfile:
        for profile in self.compound_profiles:
            if profile.compound == compound:
                return profile

        raise RaceSimulationError("Missing simulation compound profile.")

    def payload(self) -> dict[str, object]:
        return {
            "compound_profiles": [
                profile.payload()
                for profile in sorted(
                    self.compound_profiles,
                    key=lambda item: item.compound.value,
                )
            ],
            "fuel_burn_kg_per_lap": self.fuel_burn_kg_per_lap,
            "fuel_sensitivity_seconds_per_kg": (self.fuel_sensitivity_seconds_per_kg),
            "maximum_fuel_kg": self.maximum_fuel_kg,
            "minimum_driving_time_seconds": (self.minimum_driving_time_seconds),
            "maximum_driving_time_seconds": (self.maximum_driving_time_seconds),
            "historically_calibrated": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SimulationVehicleState:
    driver_id: str
    tyre: StrategyTyreSet
    fuel_kg: float
    reference_lap_time_seconds: float

    def __post_init__(self) -> None:
        require_identifier("driver_id", self.driver_id)

        if not isinstance(self.tyre, StrategyTyreSet):
            raise RaceSimulationError("Invalid mounted tyre.")

        if self.tyre.available:
            raise RaceSimulationError("Mounted tyre cannot be available in inventory.")

        validate_finite_number(
            "fuel_kg",
            self.fuel_kg,
            minimum=0.0,
        )

        validate_finite_number(
            "reference_lap_time_seconds",
            self.reference_lap_time_seconds,
            minimum=0.001,
        )

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "tyre_set_id": self.tyre.set_id,
            "compound": self.tyre.compound.value,
            "tyre_age_laps": self.tyre.age_laps,
            "fuel_kg": self.fuel_kg,
            "reference_lap_time_seconds": (self.reference_lap_time_seconds),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SimulationVehicleLap:
    before: SimulationVehicleState
    after: SimulationVehicleState
    configuration: SimulationVehicleConfig

    def __post_init__(self) -> None:
        if self.before.fuel_kg > self.configuration.maximum_fuel_kg:
            raise RaceSimulationError("Vehicle exceeds maximum fuel capacity.")

        if self.before.fuel_kg + 1e-9 < self.fuel_consumed_kg:
            raise RaceSimulationError("Insufficient fuel for another lap.")

        expected = replace(
            self.before,
            fuel_kg=max(
                0.0,
                self.before.fuel_kg - self.fuel_consumed_kg,
            ),
            tyre=replace(
                self.before.tyre,
                age_laps=self.before.tyre.age_laps + 1,
            ),
        )

        if self.after != expected:
            raise RaceSimulationError("Vehicle progression mismatch.")

        validate_finite_number(
            "driving_time_seconds",
            self.driving_time_seconds,
            minimum=self.configuration.minimum_driving_time_seconds,
            maximum=self.configuration.maximum_driving_time_seconds,
        )

    @property
    def fuel_consumed_kg(self) -> float:
        return self.configuration.fuel_burn_kg_per_lap

    @property
    def compound_offset_seconds(self) -> float:
        return self.configuration.profile_for(self.before.tyre.compound).pace_offset_seconds

    @property
    def degradation_seconds(self) -> float:
        return self.configuration.profile_for(self.before.tyre.compound).degradation_at(
            self.before.tyre.age_laps
        )

    @property
    def fuel_effect_seconds(self) -> float:
        average_fuel = (self.before.fuel_kg + self.after.fuel_kg) / 2.0

        return average_fuel * self.configuration.fuel_sensitivity_seconds_per_kg

    @property
    def driving_time_seconds(self) -> float:
        return fsum(
            (
                self.before.reference_lap_time_seconds,
                self.compound_offset_seconds,
                self.degradation_seconds,
                self.fuel_effect_seconds,
            )
        )

    def payload(self) -> dict[str, object]:
        return {
            "before": self.before.fingerprint(),
            "after": self.after.fingerprint(),
            "configuration": self.configuration.fingerprint(),
            "fuel_consumed_kg": self.fuel_consumed_kg,
            "compound_offset_seconds": (self.compound_offset_seconds),
            "degradation_seconds": self.degradation_seconds,
            "fuel_effect_seconds": self.fuel_effect_seconds,
            "driving_time_seconds": self.driving_time_seconds,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class SimulationVehicleModel:
    def __init__(
        self,
        configuration: SimulationVehicleConfig,
    ) -> None:
        self.configuration = configuration

    def advance(
        self,
        vehicle: SimulationVehicleState,
    ) -> SimulationVehicleLap:
        burn = self.configuration.fuel_burn_kg_per_lap

        if vehicle.fuel_kg + 1e-9 < burn:
            raise RaceSimulationError("Insufficient fuel for another lap.")

        after = replace(
            vehicle,
            fuel_kg=max(0.0, vehicle.fuel_kg - burn),
            tyre=replace(
                vehicle.tyre,
                age_laps=vehicle.tyre.age_laps + 1,
            ),
        )

        return SimulationVehicleLap(
            vehicle,
            after,
            self.configuration,
        )
