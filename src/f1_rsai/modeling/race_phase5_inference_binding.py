"""Concrete Phase 5 hierarchical race inference binding."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_early_age_bridge import PitEarlyAgeBridge, PitEarlyAgePolicy
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
    HierarchicalRacePredictionRequest,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
)


@dataclass(frozen=True, slots=True)
class Phase5RaceInferenceBinding:
    """Connect fitted hierarchical inference to race simulation."""

    inference: TyreHierarchyInferenceEngine
    model_fingerprint: str
    early_age_policy: PitEarlyAgePolicy | None = None

    def __post_init__(self) -> None:
        validate_digest(
            "model_fingerprint",
            self.model_fingerprint,
        )

    def predict(
        self,
        request: HierarchicalRacePredictionRequest,
    ) -> float:
        inference_request = TyreHierarchyInferenceRequest(
            compound=request.compound,
            driver_id=request.driver_id,
            circuit_id=request.circuit_id,
            tyre_age_laps=request.tyre_age_laps,
            reference_age_laps=request.reference_age_laps,
        )

        if self.early_age_policy is None:
            direct_result = self.inference.predict(inference_request)

            return direct_result.degradation_seconds

        bridged_result = PitEarlyAgeBridge(
            self.inference,
            self.early_age_policy,
        ).predict(inference_request)

        return bridged_result.degradation_seconds

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "model_fingerprint": self.model_fingerprint,
                "early_age_policy": (
                    self.early_age_policy.payload() if self.early_age_policy is not None else None
                ),
                "binding": "phase5_hierarchical_inference",
            }
        )

    def adapter(self) -> HierarchicalRaceInferenceAdapter:
        return HierarchicalRaceInferenceAdapter(
            model_fingerprint=self.fingerprint(),
            predictor=self.predict,
        )
