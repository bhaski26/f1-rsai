"""Native integration of advanced pace and tyre degradation inference."""

from dataclasses import dataclass
from math import isclose

import pandas as pd

from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
    RACE_CONTEXT_FEATURE_VERSION,
    RaceContextFeatureRow,
)
from f1_rsai.modeling.advanced_pace_artifact_inference import (
    AdvancedPaceArtifactPredictor,
)
from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
    TyreInferenceRequest,
)
from f1_rsai.modeling.tyre_pace_adapter import (
    TyreCounterfactualResult,
    TyrePacePredictorAdapter,
)
from f1_rsai.modeling.tyre_pace_contract import TyrePaceError
from f1_rsai.modeling.tyre_pace_integration import TyrePaceConfig

ADVANCED_TYRE_PACE_VERSION = 1


def race_context_feature_fingerprint(
    row: RaceContextFeatureRow,
) -> str:
    """Bind feature values to their original prediction boundary."""

    return degradation_fingerprint(
        {
            "feature_version": RACE_CONTEXT_FEATURE_VERSION,
            "row": row.model_dump(mode="json"),
        }
    )


def race_context_prediction_frame(
    row: RaceContextFeatureRow,
) -> pd.DataFrame:
    """Build the exact single-row Phase 4 feature matrix."""

    return pd.DataFrame(
        [row.features.as_numeric_features()],
        columns=list(RACE_CONTEXT_FEATURE_NAMES),
        dtype="float64",
    )


def next_lap_baseline_state(
    row: RaceContextFeatureRow,
    *,
    reference_age_laps: float,
) -> TyreInferenceRequest:
    """Construct a no-tyre-change next-lap baseline."""

    features = row.features

    if features.tyre_age_laps is None:
        raise TyrePaceError("Current tyre age is unavailable.")

    if features.tyre_age_laps < 1:
        raise TyrePaceError("Current tyre age must be positive.")

    if features.stint_number is None:
        raise TyrePaceError("Current stint identity is unavailable.")

    if features.current_pit_lap:
        raise TyrePaceError("Pit laps are not supported by this integration.")

    if (
        not features.track_status_green
        or features.track_status_yellow
        or features.track_status_safety_car
        or features.track_status_virtual_safety_car
        or features.track_status_red
        or features.track_status_unknown
    ):
        raise TyrePaceError("A clean green-track baseline is required.")

    if features.rainfall is True:
        raise TyrePaceError("Rainfall is outside the dry-tyre domain.")

    try:
        compound = TyreDegradationCompound(features.compound.value.lower())

    except ValueError as error:
        raise TyrePaceError("Unsupported baseline compound.") from error

    if compound not in DRY_TYRE_COMPOUNDS:
        raise TyrePaceError("A dry baseline compound is required.")

    return TyreInferenceRequest(
        compound=compound,
        tyre_age_laps=float(features.tyre_age_laps + 1),
        reference_age_laps=reference_age_laps,
    )


@dataclass(frozen=True, slots=True)
class AdvancedTyrePaceResult:
    """Exploratory next-lap counterfactual with explicit provenance."""

    feature_fingerprint: str
    experiment_fingerprint: str
    manifest_fingerprint: str

    feature_lap_number: int
    target_lap_number: int

    baseline_lower_seconds: float
    baseline_upper_seconds: float
    baseline_nominal_coverage: float

    counterfactual: TyreCounterfactualResult

    scenario_lower_seconds: float
    scenario_upper_seconds: float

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
            raise TyrePaceError("Invalid next-lap prediction boundary.")

        for name, value in (
            ("baseline_lower_seconds", self.baseline_lower_seconds),
            ("baseline_upper_seconds", self.baseline_upper_seconds),
            ("scenario_lower_seconds", self.scenario_lower_seconds),
            ("scenario_upper_seconds", self.scenario_upper_seconds),
        ):
            validate_finite_number(name, value, minimum=0.0)

        validate_finite_number(
            "baseline_nominal_coverage",
            self.baseline_nominal_coverage,
        )

        if not 0.0 < self.baseline_nominal_coverage < 1.0:
            raise TyrePaceError("Invalid baseline nominal coverage.")

        baseline = self.counterfactual.request.baseline

        if baseline.feature_fingerprint != self.feature_fingerprint:
            raise TyrePaceError("Counterfactual feature provenance mismatch.")

        if baseline.model_fingerprint != self.manifest_fingerprint:
            raise TyrePaceError("Counterfactual model provenance mismatch.")

        baseline_point = baseline.lap_time_seconds
        scenario_point = self.counterfactual.predicted_lap_time_seconds

        if not (self.baseline_lower_seconds <= baseline_point <= self.baseline_upper_seconds):
            raise TyrePaceError("Invalid baseline prediction interval.")

        if not (self.scenario_lower_seconds <= scenario_point <= self.scenario_upper_seconds):
            raise TyrePaceError("Invalid scenario sensitivity bounds.")

        change = scenario_point - baseline_point

        expected_lower = max(
            0.0,
            self.baseline_lower_seconds + change,
        )

        expected_upper = self.baseline_upper_seconds + change

        if not isclose(
            self.scenario_lower_seconds,
            expected_lower,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise TyrePaceError("Scenario lower bound mismatch.")

        if not isclose(
            self.scenario_upper_seconds,
            expected_upper,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise TyrePaceError("Scenario upper bound mismatch.")

    @property
    def baseline_lap_time_seconds(self) -> float:
        return self.counterfactual.request.baseline.lap_time_seconds

    @property
    def predicted_lap_time_seconds(self) -> float:
        return self.counterfactual.predicted_lap_time_seconds

    @property
    def total_change_seconds(self) -> float:
        return self.predicted_lap_time_seconds - self.baseline_lap_time_seconds

    @property
    def deployment_authorized(self) -> bool:
        return False

    @property
    def scenario_coverage_calibrated(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": ADVANCED_TYRE_PACE_VERSION,
            "feature_fingerprint": self.feature_fingerprint,
            "experiment_fingerprint": self.experiment_fingerprint,
            "manifest_fingerprint": self.manifest_fingerprint,
            "feature_lap_number": self.feature_lap_number,
            "target_lap_number": self.target_lap_number,
            "baseline_lower_seconds": self.baseline_lower_seconds,
            "baseline_upper_seconds": self.baseline_upper_seconds,
            "baseline_nominal_coverage": self.baseline_nominal_coverage,
            "counterfactual": self.counterfactual.payload(),
            "scenario_lower_seconds": self.scenario_lower_seconds,
            "scenario_upper_seconds": self.scenario_upper_seconds,
            "baseline_assumption": "next_lap_without_tyre_change",
            "scenario_bounds_kind": "shifted_baseline_sensitivity",
            "scenario_coverage_calibrated": False,
            "joint_uncertainty_calibrated": False,
            "causal_effect_established": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class AdvancedTyrePaceIntegrator:
    """Compose native advanced pace predictions with tyre changes."""

    def __init__(
        self,
        predictor: AdvancedPaceArtifactPredictor,
        inference: TyreInferenceEngine,
        *,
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

        if offsets is not None and (
            offsets.adjusted_dataset_fingerprint != inference.artifact.training_dataset_fingerprint
        ):
            raise TyrePaceError(
                "Compound offsets and degradation curves "
                "must use the same adjusted training dataset."
            )

        self.predictor = predictor
        self.inference = inference
        self.offsets = offsets
        self.configuration = config if config is not None else TyrePaceConfig()

    def predict(
        self,
        row: RaceContextFeatureRow,
        scenario: TyreInferenceRequest,
        *,
        fuel_change_seconds: float = 0.0,
        track_change_seconds: float = 0.0,
    ) -> AdvancedTyrePaceResult:
        baseline_state = next_lap_baseline_state(
            row,
            reference_age_laps=scenario.reference_age_laps,
        )

        if baseline_state.compound != scenario.compound and self.offsets is None:
            raise TyrePaceError("Cross-compound comparison requires offsets.")

        feature_digest = race_context_feature_fingerprint(row)

        intervals = self.predictor.predict(race_context_prediction_frame(row))

        if not (
            intervals.point.shape == (1,)
            and intervals.lower.shape == (1,)
            and intervals.upper.shape == (1,)
        ):
            raise TyrePaceError("Expected one aligned pace prediction.")

        point = float(intervals.point[0])
        lower = float(intervals.lower[0])
        upper = float(intervals.upper[0])

        def predict_point(features: RaceContextFeatureRow) -> float:
            if race_context_feature_fingerprint(features) != feature_digest:
                raise TyrePaceError("Prediction features changed.")

            return point

        adapter = TyrePacePredictorAdapter(
            predict_point,
            self.inference,
            model_fingerprint=self.predictor.manifest_fingerprint,
            feature_fingerprint=race_context_feature_fingerprint,
            offsets=self.offsets,
            config=self.configuration,
        )

        counterfactual = adapter.predict(
            row,
            baseline_state,
            scenario,
            fuel_change_seconds=fuel_change_seconds,
            track_change_seconds=track_change_seconds,
        )

        if race_context_feature_fingerprint(row) != feature_digest:
            raise TyrePaceError("Race-context features changed during inference.")

        change = counterfactual.predicted_lap_time_seconds - point

        return AdvancedTyrePaceResult(
            feature_fingerprint=feature_digest,
            experiment_fingerprint=self.predictor.experiment_fingerprint,
            manifest_fingerprint=self.predictor.manifest_fingerprint,
            feature_lap_number=row.feature_lap_number,
            target_lap_number=row.target_lap_number,
            baseline_lower_seconds=lower,
            baseline_upper_seconds=upper,
            baseline_nominal_coverage=float(intervals.nominal_coverage),
            counterfactual=counterfactual,
            scenario_lower_seconds=max(0.0, lower + change),
            scenario_upper_seconds=upper + change,
        )
