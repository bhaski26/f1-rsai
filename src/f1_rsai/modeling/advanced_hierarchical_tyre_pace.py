"""Hierarchical tyre-aware advanced pace inference."""

from dataclasses import dataclass
from math import isclose

from f1_rsai.data.race_context_contract import RaceContextFeatureRow
from f1_rsai.modeling.advanced_pace_artifact_inference import (
    AdvancedPaceArtifactPredictor,
)
from f1_rsai.modeling.advanced_tyre_pace_integration import (
    next_lap_baseline_state,
    race_context_feature_fingerprint,
    race_context_prediction_frame,
)
from f1_rsai.modeling.tyre_calibrated_inference import (
    TyreCalibratedInferenceEngine,
    TyreCalibratedInferenceResult,
)
from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
    TyreHierarchyInferenceResult,
)
from f1_rsai.modeling.tyre_pace_contract import TyrePaceError
from f1_rsai.modeling.tyre_pace_integration import TyrePaceConfig
from f1_rsai.modeling.tyre_uncertainty_propagation import (
    TyrePaceUncertainty,
    propagate_tyre_pace_uncertainty,
)

ADVANCED_HIERARCHICAL_TYRE_PACE_VERSION = 1


def require_equal(
    actual: float,
    expected: float,
    message: str,
) -> None:
    if not isclose(
        actual,
        expected,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise TyrePaceError(message)


@dataclass(frozen=True, slots=True)
class AdvancedHierarchicalTyrePaceResult:
    """Validated hierarchical pace counterfactual."""

    configuration: TyrePaceConfig

    feature_fingerprint: str
    experiment_fingerprint: str
    manifest_fingerprint: str

    feature_lap_number: int
    target_lap_number: int

    baseline_prediction: TyreHierarchyInferenceResult
    scenario_prediction: TyreHierarchyInferenceResult

    offsets: TyreCompoundOffsetResult | None

    baseline_lap_time_seconds: float
    baseline_lower_seconds: float
    baseline_upper_seconds: float
    baseline_nominal_coverage: float

    compound_change_seconds: float
    degradation_change_seconds: float
    fuel_change_seconds: float
    track_change_seconds: float

    predicted_lap_time_seconds: float

    tyre_uncertainty: TyrePaceUncertainty | None
    calibrated_baseline: TyreCalibratedInferenceResult | None = None
    calibrated_scenario: TyreCalibratedInferenceResult | None = None

    def __post_init__(self) -> None:
        for name, digest in (
            ("feature_fingerprint", self.feature_fingerprint),
            ("experiment_fingerprint", self.experiment_fingerprint),
            ("manifest_fingerprint", self.manifest_fingerprint),
        ):
            validate_digest(name, digest)

        if (
            type(self.feature_lap_number) is not int
            or self.feature_lap_number < 1
            or type(self.target_lap_number) is not int
            or self.target_lap_number != self.feature_lap_number + 1
        ):
            raise TyrePaceError("Invalid prediction boundary.")

        baseline = self.baseline_prediction
        scenario = self.scenario_prediction

        if baseline.artifact_fingerprint != scenario.artifact_fingerprint:
            raise TyrePaceError("Hierarchy artifact mismatch.")

        if baseline.request.driver_id != scenario.request.driver_id:
            raise TyrePaceError("Driver identity mismatch.")

        if baseline.request.circuit_id != scenario.request.circuit_id:
            raise TyrePaceError("Circuit identity mismatch.")

        if baseline.request.reference_age_laps != scenario.request.reference_age_laps:
            raise TyrePaceError("Reference age mismatch.")

        same_compound = baseline.request.compound == scenario.request.compound

        if same_compound:
            if self.offsets is not None:
                raise TyrePaceError("Same-compound inference must not use offsets.")

            expected_compound_change = 0.0

        else:
            if self.offsets is None:
                raise TyrePaceError("Cross-compound inference requires offsets.")

            if self.offsets.configuration.reference_age_laps != baseline.request.reference_age_laps:
                raise TyrePaceError("Offset reference age mismatch.")

            expected_compound_change = self.offsets.difference(
                baseline.request.compound,
                scenario.request.compound,
            )

        require_equal(
            self.compound_change_seconds,
            expected_compound_change,
            "Compound difference mismatch.",
        )

        config = self.configuration

        for name, value in (
            ("baseline_lap_time_seconds", self.baseline_lap_time_seconds),
            ("predicted_lap_time_seconds", self.predicted_lap_time_seconds),
        ):
            validate_finite_number(
                name,
                value,
                minimum=config.minimum_lap_time_seconds,
                maximum=config.maximum_lap_time_seconds,
            )

        for name, value in (
            ("compound_change_seconds", self.compound_change_seconds),
            ("degradation_change_seconds", self.degradation_change_seconds),
            ("fuel_change_seconds", self.fuel_change_seconds),
            ("track_change_seconds", self.track_change_seconds),
            ("baseline_nominal_coverage", self.baseline_nominal_coverage),
        ):
            validate_finite_number(name, value)

        for name, value in (
            ("baseline_lower_seconds", self.baseline_lower_seconds),
            ("baseline_upper_seconds", self.baseline_upper_seconds),
        ):
            validate_finite_number(name, value, minimum=0.0)

        if not 0.0 < self.baseline_nominal_coverage < 1.0:
            raise TyrePaceError("Invalid baseline coverage.")

        if not (
            self.baseline_lower_seconds
            <= self.baseline_lap_time_seconds
            <= self.baseline_upper_seconds
        ):
            raise TyrePaceError("Invalid baseline prediction interval.")

        require_equal(
            self.degradation_change_seconds,
            scenario.degradation_seconds - baseline.degradation_seconds,
            "Degradation difference mismatch.",
        )

        for value in (
            self.compound_change_seconds,
            self.degradation_change_seconds,
            self.tyre_change_seconds,
        ):
            if abs(value) > config.maximum_absolute_tyre_change_seconds:
                raise TyrePaceError("Tyre change exceeds configured limits.")

        for value in (
            self.fuel_change_seconds,
            self.track_change_seconds,
            self.context_change_seconds,
        ):
            if abs(value) > config.maximum_absolute_context_change_seconds:
                raise TyrePaceError("Context change exceeds configured limits.")

        require_equal(
            self.predicted_lap_time_seconds,
            (
                self.baseline_lap_time_seconds
                + self.tyre_change_seconds
                + self.context_change_seconds
            ),
            "Composed pace mismatch.",
        )

        uncertainty = self.tyre_uncertainty

        if uncertainty is None and (
            self.calibrated_baseline is not None or self.calibrated_scenario is not None
        ):
            raise TyrePaceError("Unexpected calibrated inference provenance.")

        if uncertainty is not None:
            if self.calibrated_baseline is None or self.calibrated_scenario is None:
                raise TyrePaceError("Missing calibrated inference provenance.")

            if self.calibrated_baseline.inference != baseline:
                raise TyrePaceError("Calibrated baseline prediction mismatch.")

            if self.calibrated_scenario.inference != scenario:
                raise TyrePaceError("Calibrated scenario prediction mismatch.")

            if (
                uncertainty.calibration_artifact_fingerprint
                != self.calibrated_baseline.calibration_artifact_fingerprint
                or uncertainty.calibration_artifact_fingerprint
                != self.calibrated_scenario.calibration_artifact_fingerprint
            ):
                raise TyrePaceError("Calibration artifact provenance mismatch.")
            if uncertainty.baseline_inference_fingerprint != self.calibrated_baseline.fingerprint():
                raise TyrePaceError("Baseline uncertainty provenance mismatch.")

            if uncertainty.scenario_inference_fingerprint != self.calibrated_scenario.fingerprint():
                raise TyrePaceError("Scenario uncertainty provenance mismatch.")

            require_equal(
                uncertainty.nominal_pace_seconds,
                self.predicted_lap_time_seconds,
                "Uncertainty nominal pace mismatch.",
            )

            require_equal(
                uncertainty.degradation_delta_seconds,
                self.degradation_change_seconds,
                "Uncertainty degradation mismatch.",
            )

    @property
    def tyre_change_seconds(self) -> float:
        return self.compound_change_seconds + self.degradation_change_seconds

    @property
    def context_change_seconds(self) -> float:
        return self.fuel_change_seconds + self.track_change_seconds

    @property
    def total_change_seconds(self) -> float:
        return self.predicted_lap_time_seconds - self.baseline_lap_time_seconds

    @property
    def compound_offset_fingerprint(self) -> str | None:
        if self.offsets is None:
            return None

        return self.offsets.fingerprint()

    @property
    def combined_sensitivity_available(self) -> bool:
        return (
            self.tyre_uncertainty is not None and self.tyre_uncertainty.radius_seconds is not None
        )

    @property
    def scenario_lower_seconds(self) -> float | None:
        uncertainty = self.tyre_uncertainty

        if uncertainty is None or uncertainty.radius_seconds is None:
            return None

        return max(
            0.0,
            (self.baseline_lower_seconds + self.total_change_seconds - uncertainty.radius_seconds),
        )

    @property
    def scenario_upper_seconds(self) -> float | None:
        uncertainty = self.tyre_uncertainty

        if uncertainty is None or uncertainty.radius_seconds is None:
            return None

        return self.baseline_upper_seconds + self.total_change_seconds + uncertainty.radius_seconds

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": ADVANCED_HIERARCHICAL_TYRE_PACE_VERSION,
            "configuration": self.configuration.payload(),
            "feature_fingerprint": self.feature_fingerprint,
            "experiment_fingerprint": self.experiment_fingerprint,
            "manifest_fingerprint": self.manifest_fingerprint,
            "feature_lap_number": self.feature_lap_number,
            "target_lap_number": self.target_lap_number,
            "baseline_prediction": self.baseline_prediction.payload(),
            "scenario_prediction": self.scenario_prediction.payload(),
            "compound_offset_fingerprint": self.compound_offset_fingerprint,
            "offsets": (self.offsets.payload() if self.offsets is not None else None),
            "baseline_lap_time_seconds": self.baseline_lap_time_seconds,
            "baseline_lower_seconds": self.baseline_lower_seconds,
            "baseline_upper_seconds": self.baseline_upper_seconds,
            "baseline_nominal_coverage": self.baseline_nominal_coverage,
            "compound_change_seconds": self.compound_change_seconds,
            "degradation_change_seconds": self.degradation_change_seconds,
            "fuel_change_seconds": self.fuel_change_seconds,
            "track_change_seconds": self.track_change_seconds,
            "predicted_lap_time_seconds": self.predicted_lap_time_seconds,
            "calibrated_baseline": (
                self.calibrated_baseline.payload() if self.calibrated_baseline is not None else None
            ),
            "calibrated_scenario": (
                self.calibrated_scenario.payload() if self.calibrated_scenario is not None else None
            ),
            "tyre_uncertainty": (
                self.tyre_uncertainty.payload() if self.tyre_uncertainty is not None else None
            ),
            "scenario_lower_seconds": self.scenario_lower_seconds,
            "scenario_upper_seconds": self.scenario_upper_seconds,
            "combined_sensitivity_available": self.combined_sensitivity_available,
            "baseline_assumption": "next_lap_without_tyre_change",
            "scenario_bounds_kind": "additive_sensitivity",
            "joint_coverage_calibrated": False,
            "compound_offset_uncertainty_included": False,
            "context_uncertainty_included": False,
            "causal_effect_established": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class AdvancedHierarchicalTyrePaceIntegrator:
    """Combine frozen hierarchical tyre inference with Phase 4 pace."""

    def __init__(
        self,
        predictor: AdvancedPaceArtifactPredictor,
        inference: TyreHierarchyInferenceEngine,
        *,
        calibration: TyreCalibratedInferenceEngine | None = None,
        offsets: TyreCompoundOffsetResult | None = None,
        config: TyrePaceConfig | None = None,
    ) -> None:
        validate_digest(
            "experiment_fingerprint",
            predictor.experiment_fingerprint,
        )

        validate_digest(
            "manifest_fingerprint",
            predictor.manifest_fingerprint,
        )

        if calibration is not None and (
            calibration.inference.artifact.fingerprint() != inference.artifact.fingerprint()
        ):
            raise TyrePaceError("Calibration hierarchy mismatch.")

        if offsets is not None and (
            offsets.adjusted_dataset_fingerprint != inference.artifact.adjusted_dataset_fingerprint
        ):
            raise TyrePaceError("Offset training dataset mismatch.")

        self.predictor = predictor
        self.inference = inference
        self.calibration = calibration
        self.offsets = offsets
        self.configuration = config if config is not None else TyrePaceConfig()

    def predict(
        self,
        row: RaceContextFeatureRow,
        scenario: TyreHierarchyInferenceRequest,
        *,
        circuit_id: str,
        fuel_change_seconds: float = 0.0,
        track_change_seconds: float = 0.0,
    ) -> AdvancedHierarchicalTyrePaceResult:
        if scenario.driver_id != row.driver_id:
            raise TyrePaceError("Scenario driver does not match feature row.")

        if not circuit_id or scenario.circuit_id != circuit_id:
            raise TyrePaceError("Scenario circuit does not match context.")

        validate_finite_number(
            "fuel_change_seconds",
            fuel_change_seconds,
        )

        validate_finite_number(
            "track_change_seconds",
            track_change_seconds,
        )

        baseline_state = next_lap_baseline_state(
            row,
            reference_age_laps=scenario.reference_age_laps,
        )

        baseline_request = TyreHierarchyInferenceRequest(
            compound=baseline_state.compound,
            driver_id=row.driver_id,
            circuit_id=circuit_id,
            tyre_age_laps=baseline_state.tyre_age_laps,
            reference_age_laps=baseline_state.reference_age_laps,
        )

        active_offsets: TyreCompoundOffsetResult | None = None
        compound_change = 0.0

        if baseline_request.compound != scenario.compound:
            if self.offsets is None:
                raise TyrePaceError("Cross-compound comparison requires offsets.")

            if self.offsets.configuration.reference_age_laps != scenario.reference_age_laps:
                raise TyrePaceError("Offset reference age mismatch.")

            active_offsets = self.offsets

            compound_change = active_offsets.difference(
                baseline_request.compound,
                scenario.compound,
            )

        calibrated_baseline = None
        calibrated_scenario = None

        if self.calibration is None:
            baseline = self.inference.predict(baseline_request)
            scenario_prediction = self.inference.predict(scenario)

        else:
            calibrated_baseline = self.calibration.predict(baseline_request)

            calibrated_scenario = self.calibration.predict(scenario)

            baseline = calibrated_baseline.inference
            scenario_prediction = calibrated_scenario.inference

        degradation_change = scenario_prediction.degradation_seconds - baseline.degradation_seconds

        feature_digest = race_context_feature_fingerprint(row)

        intervals = self.predictor.predict(race_context_prediction_frame(row))

        if not (
            intervals.point.shape == (1,)
            and intervals.lower.shape == (1,)
            and intervals.upper.shape == (1,)
        ):
            raise TyrePaceError("Expected one aligned pace prediction.")

        if race_context_feature_fingerprint(row) != feature_digest:
            raise TyrePaceError("Features changed during prediction.")

        point = float(intervals.point[0])

        predicted = (
            point
            + compound_change
            + degradation_change
            + fuel_change_seconds
            + track_change_seconds
        )

        uncertainty = None

        if calibrated_baseline is not None and calibrated_scenario is not None:
            uncertainty = propagate_tyre_pace_uncertainty(
                calibrated_baseline,
                calibrated_scenario,
                nominal_pace_seconds=predicted,
            )

        return AdvancedHierarchicalTyrePaceResult(
            configuration=self.configuration,
            feature_fingerprint=feature_digest,
            experiment_fingerprint=self.predictor.experiment_fingerprint,
            manifest_fingerprint=self.predictor.manifest_fingerprint,
            feature_lap_number=row.feature_lap_number,
            target_lap_number=row.target_lap_number,
            baseline_prediction=baseline,
            scenario_prediction=scenario_prediction,
            offsets=active_offsets,
            baseline_lap_time_seconds=point,
            baseline_lower_seconds=float(intervals.lower[0]),
            baseline_upper_seconds=float(intervals.upper[0]),
            baseline_nominal_coverage=float(intervals.nominal_coverage),
            compound_change_seconds=compound_change,
            degradation_change_seconds=degradation_change,
            fuel_change_seconds=fuel_change_seconds,
            track_change_seconds=track_change_seconds,
            predicted_lap_time_seconds=predicted,
            tyre_uncertainty=uncertainty,
            calibrated_baseline=calibrated_baseline,
            calibrated_scenario=calibrated_scenario,
        )
