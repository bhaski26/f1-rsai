"""Connect baseline pace predictors to tyre counterfactual scenarios."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
    TyreInferenceRequest,
    TyreInferenceResult,
)
from f1_rsai.modeling.tyre_pace_integration import TyrePaceConfig

FeatureInput = TypeVar("FeatureInput")


@dataclass(frozen=True, slots=True)
class BaselinePacePrediction:
    lap_time_seconds: float

    model_fingerprint: str
    feature_fingerprint: str

    tyre_state: TyreInferenceRequest

    def __post_init__(self) -> None:
        validate_finite_number(
            "lap_time_seconds",
            self.lap_time_seconds,
            minimum=1.0,
        )

        validate_digest(
            "model_fingerprint",
            self.model_fingerprint,
        )

        validate_digest(
            "feature_fingerprint",
            self.feature_fingerprint,
        )

    def payload(self) -> dict[str, object]:
        return {
            "lap_time_seconds": self.lap_time_seconds,
            "model_fingerprint": self.model_fingerprint,
            "feature_fingerprint": self.feature_fingerprint,
            "tyre_state": self.tyre_state.payload(),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreCounterfactualRequest:
    baseline: BaselinePacePrediction
    scenario: TyreInferenceRequest

    fuel_change_seconds: float = 0.0
    track_change_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.baseline.tyre_state.reference_age_laps != self.scenario.reference_age_laps:
            raise TyreDegradationError("Counterfactual requires a common reference age.")

        validate_finite_number(
            "fuel_change_seconds",
            self.fuel_change_seconds,
        )

        validate_finite_number(
            "track_change_seconds",
            self.track_change_seconds,
        )

    def payload(self) -> dict[str, object]:
        return {
            "baseline": self.baseline.payload(),
            "scenario": self.scenario.payload(),
            "fuel_change_seconds": self.fuel_change_seconds,
            "track_change_seconds": self.track_change_seconds,
        }


@dataclass(frozen=True, slots=True)
class TyreCounterfactualResult:
    request: TyreCounterfactualRequest

    configuration: TyrePaceConfig

    baseline_prediction: TyreInferenceResult
    scenario_prediction: TyreInferenceResult

    compound_offset_fingerprint: str | None

    compound_change_seconds: float
    degradation_change_seconds: float
    context_change_seconds: float

    predicted_lap_time_seconds: float

    def __post_init__(self) -> None:
        config = self.configuration

        if self.baseline_prediction.request != self.request.baseline.tyre_state:
            raise TyreDegradationError("Baseline tyre provenance mismatch.")

        if self.scenario_prediction.request != self.request.scenario:
            raise TyreDegradationError("Scenario tyre provenance mismatch.")

        if (
            self.baseline_prediction.artifact_fingerprint
            != self.scenario_prediction.artifact_fingerprint
        ):
            raise TyreDegradationError("Counterfactual artifact mismatch.")

        cross_compound = self.request.baseline.tyre_state.compound != self.request.scenario.compound

        if cross_compound:
            if self.compound_offset_fingerprint is None:
                raise TyreDegradationError("Cross-compound provenance is required.")

        elif self.compound_change_seconds != 0.0:
            raise TyreDegradationError("Same-compound offset must be zero.")

        if self.compound_offset_fingerprint is not None:
            validate_digest(
                "compound_offset_fingerprint",
                self.compound_offset_fingerprint,
            )

        for name, value in (
            ("compound_change_seconds", self.compound_change_seconds),
            (
                "degradation_change_seconds",
                self.degradation_change_seconds,
            ),
            ("context_change_seconds", self.context_change_seconds),
        ):
            validate_finite_number(name, value)

        expected_degradation = (
            self.scenario_prediction.degradation_seconds
            - self.baseline_prediction.degradation_seconds
        )

        if abs(self.degradation_change_seconds - expected_degradation) > 1e-9:
            raise TyreDegradationError("Inconsistent degradation change.")

        expected_context = self.request.fuel_change_seconds + self.request.track_change_seconds

        if abs(self.context_change_seconds - expected_context) > 1e-9:
            raise TyreDegradationError("Inconsistent context change.")

        for change in (
            self.compound_change_seconds,
            self.degradation_change_seconds,
            self.compound_change_seconds + self.degradation_change_seconds,
        ):
            if abs(change) > config.maximum_absolute_tyre_change_seconds:
                raise TyreDegradationError("Tyre adjustment exceeds configured limit.")

        for change in (
            self.request.fuel_change_seconds,
            self.request.track_change_seconds,
            self.context_change_seconds,
        ):
            if abs(change) > config.maximum_absolute_context_change_seconds:
                raise TyreDegradationError("Context adjustment exceeds configured limit.")

        expected_pace = (
            self.request.baseline.lap_time_seconds
            + self.compound_change_seconds
            + self.degradation_change_seconds
            + self.context_change_seconds
        )

        for name, value in (
            (
                "baseline_lap_time_seconds",
                self.request.baseline.lap_time_seconds,
            ),
            (
                "predicted_lap_time_seconds",
                self.predicted_lap_time_seconds,
            ),
        ):
            validate_finite_number(
                name,
                value,
                minimum=config.minimum_lap_time_seconds,
                maximum=config.maximum_lap_time_seconds,
            )

        if abs(self.predicted_lap_time_seconds - expected_pace) > 1e-9:
            raise TyreDegradationError("Inconsistent counterfactual lap time.")

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "request": self.request.payload(),
            "configuration": self.configuration.payload(),
            "baseline_prediction": self.baseline_prediction.payload(),
            "scenario_prediction": self.scenario_prediction.payload(),
            "compound_offset_fingerprint": (self.compound_offset_fingerprint),
            "compound_change_seconds": self.compound_change_seconds,
            "degradation_change_seconds": self.degradation_change_seconds,
            "context_change_seconds": self.context_change_seconds,
            "predicted_lap_time_seconds": self.predicted_lap_time_seconds,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyrePacePredictorAdapter(Generic[FeatureInput]):
    """Typed bridge between a baseline predictor and tyre inference."""

    def __init__(
        self,
        predictor: Callable[[FeatureInput], float],
        inference: TyreInferenceEngine,
        *,
        model_fingerprint: str,
        feature_fingerprint: Callable[[FeatureInput], str],
        offsets: TyreCompoundOffsetResult | None = None,
        config: TyrePaceConfig | None = None,
    ) -> None:
        validate_digest(
            "model_fingerprint",
            model_fingerprint,
        )

        self.predictor = predictor
        self.inference = inference

        self.model_fingerprint = model_fingerprint
        self.feature_fingerprint = feature_fingerprint

        self.offsets = offsets

        self.configuration = config if config is not None else TyrePaceConfig()

    def predict_baseline(
        self,
        features: FeatureInput,
        tyre_state: TyreInferenceRequest,
    ) -> BaselinePacePrediction:
        try:
            feature_digest = self.feature_fingerprint(features)
        except (ValueError, TypeError, OverflowError) as exc:
            raise TyreDegradationError("Invalid baseline feature fingerprint input.") from exc

        validate_digest(
            "feature_fingerprint",
            feature_digest,
        )

        pace = self.predictor(features)

        try:
            final_feature_digest = self.feature_fingerprint(features)
        except (ValueError, TypeError, OverflowError) as exc:
            raise TyreDegradationError(
                "Baseline predictor mutated feature input into an invalid state."
            ) from exc

        if final_feature_digest != feature_digest:
            raise TyreDegradationError("Baseline predictor mutated feature input.")

        return BaselinePacePrediction(
            lap_time_seconds=pace,
            model_fingerprint=self.model_fingerprint,
            feature_fingerprint=feature_digest,
            tyre_state=tyre_state,
        )

    def compose(
        self,
        request: TyreCounterfactualRequest,
    ) -> TyreCounterfactualResult:
        if request.baseline.model_fingerprint != self.model_fingerprint:
            raise TyreDegradationError("Baseline predictor fingerprint mismatch.")

        baseline_state = request.baseline.tyre_state
        scenario_state = request.scenario

        compound_change = 0.0
        offset_digest: str | None = None

        if baseline_state.compound != scenario_state.compound:
            offsets = self.offsets

            if offsets is None:
                raise TyreDegradationError("Cross-compound comparison requires offsets.")

            if baseline_state.reference_age_laps != offsets.configuration.reference_age_laps:
                raise TyreDegradationError("Compound offset reference age mismatch.")

            compound_change = offsets.difference(
                baseline_state.compound,
                scenario_state.compound,
            )

            offset_digest = offsets.fingerprint()

        baseline = self.inference.predict(baseline_state)
        scenario = self.inference.predict(scenario_state)

        degradation_change = scenario.degradation_seconds - baseline.degradation_seconds

        context_change = request.fuel_change_seconds + request.track_change_seconds

        pace = (
            request.baseline.lap_time_seconds
            + compound_change
            + degradation_change
            + context_change
        )

        return TyreCounterfactualResult(
            request=request,
            configuration=self.configuration,
            baseline_prediction=baseline,
            scenario_prediction=scenario,
            compound_offset_fingerprint=offset_digest,
            compound_change_seconds=compound_change,
            degradation_change_seconds=degradation_change,
            context_change_seconds=context_change,
            predicted_lap_time_seconds=pace,
        )

    def predict(
        self,
        features: FeatureInput,
        baseline_state: TyreInferenceRequest,
        scenario_state: TyreInferenceRequest,
        *,
        fuel_change_seconds: float = 0.0,
        track_change_seconds: float = 0.0,
    ) -> TyreCounterfactualResult:
        baseline = self.predict_baseline(
            features,
            baseline_state,
        )

        return self.compose(
            TyreCounterfactualRequest(
                baseline=baseline,
                scenario=scenario_state,
                fuel_change_seconds=fuel_change_seconds,
                track_change_seconds=track_change_seconds,
            )
        )
