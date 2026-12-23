"""Fitted hierarchical tyre degradation for race vehicle progression."""

from dataclasses import dataclass

from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationVehicleConfig,
    SimulationVehicleLap,
    SimulationVehicleModel,
    SimulationVehicleState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class FittedVehicleDegradationEstimate:
    degradation_seconds: float
    reference_age_laps: int
    evaluated_age_laps: int
    source_fingerprint: str

    def __post_init__(self) -> None:
        validate_finite_number(
            "degradation_seconds",
            self.degradation_seconds,
        )

        validate_digest(
            "source_fingerprint",
            self.source_fingerprint,
        )

        if type(self.reference_age_laps) is not int:
            raise TypeError("Reference tyre age must be an integer.")

        if type(self.evaluated_age_laps) is not int:
            raise TypeError("Evaluated tyre age must be an integer.")

        if self.reference_age_laps < 1:
            raise RaceSimulationError("Fitted reference tyre age must be positive.")

        if self.evaluated_age_laps < self.reference_age_laps:
            raise RaceSimulationError("Evaluated tyre age precedes fitted reference age.")

    def payload(self) -> dict[str, object]:
        return {
            "degradation_seconds": self.degradation_seconds,
            "reference_age_laps": self.reference_age_laps,
            "evaluated_age_laps": self.evaluated_age_laps,
            "source_fingerprint": self.source_fingerprint,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class FittedSimulationVehicleLap(SimulationVehicleLap):
    fitted_estimate: FittedVehicleDegradationEstimate

    def __post_init__(self) -> None:
        SimulationVehicleLap.__post_init__(self)

        expected_age = max(
            1,
            self.before.tyre.age_laps,
        )

        if self.fitted_estimate.evaluated_age_laps != expected_age:
            raise RaceSimulationError("Fitted degradation tyre age mismatch.")

        if self.fitted_estimate.reference_age_laps != 1:
            raise RaceSimulationError("Fitted vehicle reference age mismatch.")

    @property
    def degradation_seconds(self) -> float:
        return self.fitted_estimate.degradation_seconds

    def payload(self) -> dict[str, object]:
        payload = SimulationVehicleLap.payload(self)

        payload["fitted_estimate"] = self.fitted_estimate.payload()

        payload["degradation_source"] = "fitted_hierarchical_model"

        return payload


class FittedSimulationVehicleModel(SimulationVehicleModel):
    """Replace assumed degradation with fitted degradation estimates."""

    def __init__(
        self,
        configuration: SimulationVehicleConfig,
        degradation_provider: "FittedDegradationProvider",
    ) -> None:
        super().__init__(configuration)

        if not callable(degradation_provider):
            raise RaceSimulationError("Invalid fitted degradation provider.")

        self.degradation_provider = degradation_provider

    def advance(
        self,
        vehicle: SimulationVehicleState,
    ) -> FittedSimulationVehicleLap:
        baseline = super().advance(vehicle)

        estimate = self.degradation_provider(vehicle)

        if not isinstance(
            estimate,
            FittedVehicleDegradationEstimate,
        ):
            raise TypeError("Invalid fitted degradation estimate.")

        return FittedSimulationVehicleLap(
            before=baseline.before,
            after=baseline.after,
            configuration=baseline.configuration,
            fitted_estimate=estimate,
        )


from collections.abc import Callable

FittedDegradationProvider = Callable[
    [SimulationVehicleState],
    FittedVehicleDegradationEstimate,
]
