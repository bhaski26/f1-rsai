"""Bridge fitted tyre degradation predictions into vehicle simulation."""

from collections.abc import Callable
from dataclasses import dataclass

from f1_rsai.modeling.race_fitted_vehicle_dynamics import (
    FittedVehicleDegradationEstimate,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    require_identifier,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationVehicleState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)

HierarchicalDegradationPredictor = Callable[
    [
        TyreDegradationCompound,
        str,
        str,
        float,
        float,
    ],
    float,
]


@dataclass(frozen=True, slots=True)
class FittedDegradationBridge:
    circuit_id: str
    model_fingerprint: str
    predictor: HierarchicalDegradationPredictor
    maximum_absolute_degradation_seconds: float = 30.0

    def __post_init__(self) -> None:
        require_identifier(
            "circuit_id",
            self.circuit_id,
        )

        validate_digest(
            "model_fingerprint",
            self.model_fingerprint,
        )

        validate_finite_number(
            "maximum_absolute_degradation_seconds",
            self.maximum_absolute_degradation_seconds,
            minimum=0.0,
        )

        if not callable(self.predictor):
            raise RaceSimulationError("Invalid hierarchical degradation predictor.")

    def __call__(
        self,
        vehicle: SimulationVehicleState,
    ) -> FittedVehicleDegradationEstimate:
        reference_age = 1

        evaluated_age = max(
            reference_age,
            vehicle.tyre.age_laps,
        )

        degradation = self.predictor(
            vehicle.tyre.compound,
            vehicle.driver_id,
            self.circuit_id,
            float(evaluated_age),
            float(reference_age),
        )

        validate_finite_number(
            "fitted_degradation_seconds",
            degradation,
            minimum=-self.maximum_absolute_degradation_seconds,
            maximum=self.maximum_absolute_degradation_seconds,
        )

        source_fingerprint = degradation_fingerprint(
            {
                "model_fingerprint": self.model_fingerprint,
                "circuit_id": self.circuit_id,
                "driver_id": vehicle.driver_id,
                "compound": vehicle.tyre.compound.value,
                "physical_tyre_age_laps": vehicle.tyre.age_laps,
                "evaluated_age_laps": evaluated_age,
                "reference_age_laps": reference_age,
                "fresh_tyre_policy": "first_lap_reference",
                "degradation_seconds": degradation,
            }
        )

        return FittedVehicleDegradationEstimate(
            degradation_seconds=degradation,
            reference_age_laps=reference_age,
            evaluated_age_laps=evaluated_age,
            source_fingerprint=source_fingerprint,
        )
