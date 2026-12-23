"""Reference-age translation for fitted compound pace offsets."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_early_age_bridge import (
    PitDegradationPrediction,
    PitEarlyAgeBridge,
    PitEarlyAgePolicy,
)
from f1_rsai.modeling.pit_race_time_contract import PitRaceTimeError
from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
)


class PitOffsetDomainError(PitRaceTimeError):
    """Required compound offset evidence is unavailable."""


@dataclass(frozen=True, slots=True)
class PitOffsetReferenceResult:
    """Context-specific translation of a fitted compound difference."""

    offsets: TyreCompoundOffsetResult
    baseline: PitDegradationPrediction
    scenario: PitDegradationPrediction
    fitted_difference_seconds: float
    translated_difference_seconds: float

    def __post_init__(self) -> None:
        baseline = self.baseline.request
        scenario = self.scenario.request

        if self.baseline.artifact_fingerprint != self.scenario.artifact_fingerprint:
            raise PitRaceTimeError("Reference translation artifact mismatch.")

        if baseline.driver_id != scenario.driver_id:
            raise PitRaceTimeError("Reference translation driver mismatch.")

        if baseline.circuit_id != scenario.circuit_id:
            raise PitRaceTimeError("Reference translation circuit mismatch.")

        reference_age = self.offsets.configuration.reference_age_laps

        for request in (baseline, scenario):
            if request.reference_age_laps != 1.0:
                raise PitRaceTimeError("Translation requires age-one predictions.")

            if request.tyre_age_laps != reference_age:
                raise PitRaceTimeError("Fitted reference age mismatch.")

        expected_fitted = self.offsets.difference(
            baseline.compound,
            scenario.compound,
        )

        if self.fitted_difference_seconds != expected_fitted:
            raise PitRaceTimeError("Fitted compound difference mismatch.")

        expected_translated = (
            expected_fitted - self.scenario.degradation_seconds + self.baseline.degradation_seconds
        )

        if self.translated_difference_seconds != expected_translated:
            raise PitRaceTimeError("Translated compound difference mismatch.")

        validate_finite_number(
            "translated_difference_seconds",
            self.translated_difference_seconds,
        )

    def payload(self) -> dict[str, object]:
        return {
            "offset_fingerprint": self.offsets.fingerprint(),
            "baseline_fingerprint": self.baseline.fingerprint(),
            "scenario_fingerprint": self.scenario.fingerprint(),
            "fitted_reference_age_laps": (self.offsets.configuration.reference_age_laps),
            "translated_reference_age_laps": 1,
            "fitted_difference_seconds": self.fitted_difference_seconds,
            "translated_difference_seconds": (self.translated_difference_seconds),
            "independently_fitted": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitOffsetReferenceTranslator:
    """Translate fitted compound offsets into the age-one pace domain."""

    def _predict_degradation(
        self,
        request: TyreHierarchyInferenceRequest,
    ) -> PitDegradationPrediction:
        if self.early_age_bridge is not None:
            return self.early_age_bridge.predict(request)

        return self.inference.predict(request)

    def __init__(
        self,
        inference: TyreHierarchyInferenceEngine,
        offsets: TyreCompoundOffsetResult,
        *,
        early_age_policy: PitEarlyAgePolicy | None = None,
    ) -> None:
        if offsets.adjusted_dataset_fingerprint != inference.artifact.adjusted_dataset_fingerprint:
            raise PitRaceTimeError("Compound offset training dataset mismatch.")

        self.inference = inference
        self.early_age_policy = early_age_policy
        self.early_age_bridge = (
            None if early_age_policy is None else PitEarlyAgeBridge(inference, early_age_policy)
        )
        self.offsets = offsets

    def translate(
        self,
        baseline: TyreDegradationCompound,
        scenario: TyreDegradationCompound,
        *,
        driver_id: str,
        circuit_id: str,
    ) -> PitOffsetReferenceResult:
        if baseline != scenario:
            for compound in (baseline, scenario):
                estimate = self.offsets.estimate_for(compound)

                if estimate.offset_seconds is None:
                    raise PitOffsetDomainError(
                        f"Insufficient compound offset evidence: {compound.value}."
                    )

        fitted_difference = self.offsets.difference(
            baseline,
            scenario,
        )

        reference_age = float(self.offsets.configuration.reference_age_laps)

        def predict(
            compound: TyreDegradationCompound,
        ) -> PitDegradationPrediction:
            result = self._predict_degradation(
                TyreHierarchyInferenceRequest(
                    compound=compound,
                    driver_id=driver_id,
                    circuit_id=circuit_id,
                    tyre_age_laps=reference_age,
                    reference_age_laps=1.0,
                )
            )

            if result.artifact_fingerprint != self.inference.artifact.fingerprint():
                raise PitRaceTimeError("Translation inference provenance mismatch.")

            return result

        baseline_prediction = predict(baseline)
        scenario_prediction = predict(scenario)

        translated = (
            fitted_difference
            - scenario_prediction.degradation_seconds
            + baseline_prediction.degradation_seconds
        )

        return PitOffsetReferenceResult(
            offsets=self.offsets,
            baseline=baseline_prediction,
            scenario=scenario_prediction,
            fitted_difference_seconds=fitted_difference,
            translated_difference_seconds=translated,
        )
