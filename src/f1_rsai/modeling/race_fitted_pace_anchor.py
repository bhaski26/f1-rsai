"""Build explicitly synthetic pace anchors from fitted race dynamics."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_race_time_contract import (
    PitPaceAnchor,
)
from f1_rsai.modeling.race_fitted_anchor_normalization import (
    FittedStrategyAnchorAge,
    normalize_fitted_anchor_age,
)
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRacePredictionRequest,
)
from f1_rsai.modeling.race_phase5_inference_binding import (
    Phase5RaceInferenceBinding,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationVehicleConfig,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class SyntheticFittedPaceAnchor:
    """A model-derived pace anchor with explicit provenance."""

    anchor: PitPaceAnchor
    age: FittedStrategyAnchorAge
    state_fingerprint: str
    binding_fingerprint: str
    configuration_fingerprint: str
    reference_seconds: float
    compound_offset_seconds: float
    degradation_seconds: float
    fuel_effect_seconds: float

    def __post_init__(self) -> None:
        validate_digest(
            "state_fingerprint",
            self.state_fingerprint,
        )

        validate_digest(
            "binding_fingerprint",
            self.binding_fingerprint,
        )

        validate_digest(
            "configuration_fingerprint",
            self.configuration_fingerprint,
        )

        for name, value in (
            ("reference_seconds", self.reference_seconds),
            (
                "compound_offset_seconds",
                self.compound_offset_seconds,
            ),
            ("degradation_seconds", self.degradation_seconds),
            ("fuel_effect_seconds", self.fuel_effect_seconds),
        ):
            validate_finite_number(name, value)

        if self.anchor.tyre_age_laps != self.age.reference_age_laps:
            raise RaceSimulationError("Anchor reference age is inconsistent.")

        expected = (
            self.reference_seconds
            + self.compound_offset_seconds
            + self.degradation_seconds
            + self.fuel_effect_seconds
        )

        if abs(self.anchor.lap_time_seconds - expected) > 1e-9:
            raise RaceSimulationError("Synthetic anchor pace accounting is inconsistent.")

    @property
    def observed_anchor(self) -> bool:
        return False

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.anchor.driver_id,
            "circuit_id": self.anchor.circuit_id,
            "race_lap": self.anchor.race_lap,
            "lap_time_seconds": self.anchor.lap_time_seconds,
            "age": self.age.payload(),
            "state_fingerprint": self.state_fingerprint,
            "binding_fingerprint": self.binding_fingerprint,
            "configuration_fingerprint": (self.configuration_fingerprint),
            "reference_seconds": self.reference_seconds,
            "compound_offset_seconds": (self.compound_offset_seconds),
            "degradation_seconds": self.degradation_seconds,
            "fuel_effect_seconds": self.fuel_effect_seconds,
            "anchor_kind": "synthetic_model_reference",
            "observed_anchor": False,
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class SyntheticFittedPaceAnchorBuilder:
    """Construct fitted reference pace without altering race state."""

    def __init__(
        self,
        binding: Phase5RaceInferenceBinding,
        configuration: SimulationVehicleConfig,
    ) -> None:
        self.binding = binding
        self.configuration = configuration

    def build(
        self,
        state: VehicleSimulationState,
        driver_id: str,
    ) -> SyntheticFittedPaceAnchor:
        driver = state.race.driver_for(driver_id)

        if driver.status is not SimulationDriverStatus.RUNNING:
            raise RaceSimulationError("Synthetic anchor requires an active driver.")

        if driver.completed_laps < 1:
            raise RaceSimulationError("Synthetic anchor requires a completed race lap.")

        vehicle = state.entry_for(driver_id).vehicle

        age = normalize_fitted_anchor_age(vehicle.tyre.age_laps)

        profile = self.configuration.profile_for(vehicle.tyre.compound)

        request = HierarchicalRacePredictionRequest(
            compound=vehicle.tyre.compound,
            driver_id=driver_id,
            circuit_id=state.race.configuration.circuit_id,
            tyre_age_laps=float(age.reference_age_laps),
            reference_age_laps=1.0,
        )

        degradation = self.binding.adapter().predict(request)

        reference = vehicle.reference_lap_time_seconds
        offset = profile.pace_offset_seconds

        fuel_effect = vehicle.fuel_kg * self.configuration.fuel_sensitivity_seconds_per_kg

        pace = reference + offset + degradation + fuel_effect

        validate_finite_number(
            "synthetic_anchor_pace",
            pace,
            minimum=self.configuration.minimum_driving_time_seconds,
            maximum=self.configuration.maximum_driving_time_seconds,
        )

        anchor = PitPaceAnchor(
            driver_id=driver_id,
            circuit_id=state.race.configuration.circuit_id,
            race_lap=driver.completed_laps,
            lap_time_seconds=pace,
            tyre_age_laps=age.reference_age_laps,
        )

        return SyntheticFittedPaceAnchor(
            anchor=anchor,
            age=age,
            state_fingerprint=state.fingerprint(),
            binding_fingerprint=self.binding.fingerprint(),
            configuration_fingerprint=(self.configuration.fingerprint()),
            reference_seconds=reference,
            compound_offset_seconds=offset,
            degradation_seconds=degradation,
            fuel_effect_seconds=fuel_effect,
        )
