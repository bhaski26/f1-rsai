"""Conservative uncertainty propagation for tyre pace differences."""

import math
from dataclasses import dataclass

from f1_rsai.modeling.tyre_calibrated_inference import (
    TyreCalibratedInferenceResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_provenance_guards import require_matching_reference_age


@dataclass(frozen=True, slots=True)
class TyrePaceUncertainty:
    baseline_inference_fingerprint: str
    scenario_inference_fingerprint: str
    calibration_artifact_fingerprint: str

    nominal_pace_seconds: float
    degradation_delta_seconds: float

    baseline_radius_seconds: float | None
    scenario_radius_seconds: float | None

    radius_seconds: float | None
    lower_pace_seconds: float | None
    upper_pace_seconds: float | None

    def __post_init__(self) -> None:
        for name, value in (
            (
                "baseline_inference_fingerprint",
                self.baseline_inference_fingerprint,
            ),
            (
                "scenario_inference_fingerprint",
                self.scenario_inference_fingerprint,
            ),
            (
                "calibration_artifact_fingerprint",
                self.calibration_artifact_fingerprint,
            ),
        ):
            validate_digest(name, value)

        validate_finite_number(
            "nominal_pace_seconds",
            self.nominal_pace_seconds,
            minimum=0.001,
        )

        validate_finite_number(
            "degradation_delta_seconds",
            self.degradation_delta_seconds,
        )

        for name, radius in (
            (
                "baseline_radius_seconds",
                self.baseline_radius_seconds,
            ),
            (
                "scenario_radius_seconds",
                self.scenario_radius_seconds,
            ),
            (
                "radius_seconds",
                self.radius_seconds,
            ),
        ):
            if radius is not None:
                validate_finite_number(
                    name,
                    radius,
                    minimum=0.0,
                )

        baseline_radius = self.baseline_radius_seconds
        scenario_radius = self.scenario_radius_seconds

        if baseline_radius is None or scenario_radius is None:
            if any(
                value is not None
                for value in (
                    self.radius_seconds,
                    self.lower_pace_seconds,
                    self.upper_pace_seconds,
                )
            ):
                raise TyreDegradationError("Unavailable uncertainty cannot contain bounds.")

            return

        expected_radius = baseline_radius + scenario_radius

        if (
            self.radius_seconds is None
            or self.lower_pace_seconds is None
            or self.upper_pace_seconds is None
        ):
            raise TyreDegradationError("Available uncertainty requires complete bounds.")

        validate_finite_number(
            "lower_pace_seconds",
            self.lower_pace_seconds,
        )

        validate_finite_number(
            "upper_pace_seconds",
            self.upper_pace_seconds,
        )

        if not math.isclose(
            self.radius_seconds,
            expected_radius,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise TyreDegradationError("Incorrect propagated uncertainty radius.")

        if not math.isclose(
            self.lower_pace_seconds,
            self.nominal_pace_seconds - expected_radius,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise TyreDegradationError("Incorrect lower pace sensitivity bound.")

        if not math.isclose(
            self.upper_pace_seconds,
            self.nominal_pace_seconds + expected_radius,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise TyreDegradationError("Incorrect upper pace sensitivity bound.")

    @property
    def uncertainty_available(self) -> bool:
        return self.radius_seconds is not None

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "baseline_inference_fingerprint": (self.baseline_inference_fingerprint),
            "scenario_inference_fingerprint": (self.scenario_inference_fingerprint),
            "calibration_artifact_fingerprint": (self.calibration_artifact_fingerprint),
            "nominal_pace_seconds": self.nominal_pace_seconds,
            "degradation_delta_seconds": (self.degradation_delta_seconds),
            "baseline_radius_seconds": (self.baseline_radius_seconds),
            "scenario_radius_seconds": (self.scenario_radius_seconds),
            "radius_seconds": self.radius_seconds,
            "lower_pace_seconds": self.lower_pace_seconds,
            "upper_pace_seconds": self.upper_pace_seconds,
            "uncertainty_available": (self.uncertainty_available),
            "baseline_pace_uncertainty_included": False,
            "compound_offset_uncertainty_included": False,
            "context_uncertainty_included": False,
            "joint_coverage_established": False,
            "pace_coverage_calibrated": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def propagate_tyre_pace_uncertainty(
    baseline: TyreCalibratedInferenceResult,
    scenario: TyreCalibratedInferenceResult,
    *,
    nominal_pace_seconds: float,
) -> TyrePaceUncertainty:
    """Propagate degradation radii without independence assumptions."""

    if baseline.calibration_artifact_fingerprint != scenario.calibration_artifact_fingerprint:
        raise TyreDegradationError("Cannot combine different calibration artifacts.")

    if baseline.inference.artifact_fingerprint != scenario.inference.artifact_fingerprint:
        raise TyreDegradationError("Cannot combine different inference artifacts.")

    if baseline.interval.model_fingerprint != scenario.interval.model_fingerprint:
        raise TyreDegradationError("Cannot combine different degradation models.")

    if baseline.interval.calibration_fingerprint != scenario.interval.calibration_fingerprint:
        raise TyreDegradationError("Cannot combine different calibration results.")

    baseline_request = baseline.inference.request
    scenario_request = scenario.inference.request

    require_matching_reference_age(
        baseline_request.reference_age_laps,
        scenario_request.reference_age_laps,
    )

    if (
        baseline_request.driver_id != scenario_request.driver_id
        or baseline_request.circuit_id != scenario_request.circuit_id
    ):
        raise TyreDegradationError("Counterfactual driver and circuit must match.")

    validate_finite_number(
        "nominal_pace_seconds",
        nominal_pace_seconds,
        minimum=0.001,
    )

    delta = scenario.inference.degradation_seconds - baseline.inference.degradation_seconds

    baseline_radius = baseline.interval.radius_seconds
    scenario_radius = scenario.interval.radius_seconds

    radius: float | None = None
    lower: float | None = None
    upper: float | None = None

    if baseline_radius is not None and scenario_radius is not None:
        radius = baseline_radius + scenario_radius
        lower = nominal_pace_seconds - radius
        upper = nominal_pace_seconds + radius

    return TyrePaceUncertainty(
        baseline_inference_fingerprint=(baseline.fingerprint()),
        scenario_inference_fingerprint=(scenario.fingerprint()),
        calibration_artifact_fingerprint=(baseline.calibration_artifact_fingerprint),
        nominal_pace_seconds=nominal_pace_seconds,
        degradation_delta_seconds=delta,
        baseline_radius_seconds=baseline_radius,
        scenario_radius_seconds=scenario_radius,
        radius_seconds=radius,
        lower_pace_seconds=lower,
        upper_pace_seconds=upper,
    )
