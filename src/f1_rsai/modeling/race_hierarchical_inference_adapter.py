"""Bind hierarchical tyre inference to race vehicle dynamics."""

from collections.abc import Callable
from dataclasses import dataclass

from f1_rsai.modeling.race_fitted_degradation_bridge import (
    FittedDegradationBridge,
)
from f1_rsai.modeling.race_fitted_vehicle_dynamics import (
    FittedSimulationVehicleModel,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    require_identifier,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationVehicleConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class HierarchicalRacePredictionRequest:
    compound: TyreDegradationCompound
    driver_id: str
    circuit_id: str
    tyre_age_laps: float
    reference_age_laps: float

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise RaceSimulationError("Hierarchical race prediction requires a dry compound.")

        require_identifier(
            "driver_id",
            self.driver_id,
        )

        require_identifier(
            "circuit_id",
            self.circuit_id,
        )

        validate_finite_number(
            "tyre_age_laps",
            self.tyre_age_laps,
            minimum=1.0,
        )

        validate_finite_number(
            "reference_age_laps",
            self.reference_age_laps,
            minimum=1.0,
        )

        if self.tyre_age_laps < self.reference_age_laps:
            raise RaceSimulationError("Prediction age precedes reference age.")

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "driver_id": self.driver_id,
            "circuit_id": self.circuit_id,
            "tyre_age_laps": self.tyre_age_laps,
            "reference_age_laps": self.reference_age_laps,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


HierarchicalRacePredictor = Callable[
    [HierarchicalRacePredictionRequest],
    float,
]


@dataclass(frozen=True, slots=True)
class HierarchicalRaceInferenceAdapter:
    model_fingerprint: str
    predictor: HierarchicalRacePredictor
    maximum_absolute_degradation_seconds: float = 30.0

    def __post_init__(self) -> None:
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
            raise RaceSimulationError("Invalid hierarchical race predictor.")

    def predict(
        self,
        request: HierarchicalRacePredictionRequest,
    ) -> float:
        prediction = self.predictor(request)

        validate_finite_number(
            "hierarchical_degradation_seconds",
            prediction,
            minimum=-self.maximum_absolute_degradation_seconds,
            maximum=self.maximum_absolute_degradation_seconds,
        )

        if request.tyre_age_laps == request.reference_age_laps and abs(prediction) > 1e-9:
            raise RaceSimulationError("Reference-age degradation must be zero.")

        return prediction

    def predict_change(
        self,
        compound: TyreDegradationCompound,
        driver_id: str,
        circuit_id: str,
        tyre_age_laps: float,
        reference_age_laps: float,
    ) -> float:
        return self.predict(
            HierarchicalRacePredictionRequest(
                compound=compound,
                driver_id=driver_id,
                circuit_id=circuit_id,
                tyre_age_laps=tyre_age_laps,
                reference_age_laps=reference_age_laps,
            )
        )

    def bridge(
        self,
        circuit_id: str,
    ) -> FittedDegradationBridge:
        return FittedDegradationBridge(
            circuit_id=circuit_id,
            model_fingerprint=self.fingerprint(),
            predictor=self.predict_change,
            maximum_absolute_degradation_seconds=(self.maximum_absolute_degradation_seconds),
        )

    def vehicle_model(
        self,
        circuit_id: str,
        configuration: SimulationVehicleConfig,
    ) -> FittedSimulationVehicleModel:
        return FittedSimulationVehicleModel(
            configuration,
            self.bridge(circuit_id),
        )

    def payload(self) -> dict[str, object]:
        return {
            "model_fingerprint": self.model_fingerprint,
            "maximum_absolute_degradation_seconds": (self.maximum_absolute_degradation_seconds),
            "reference_age_policy": "first_lap_reference",
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
