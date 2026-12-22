"""Model-bound degradation intervals for frozen tyre inference."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_calibration_artifact import (
    TyreCalibrationArtifact,
)
from f1_rsai.modeling.tyre_calibration_artifact_store import (
    TyreCalibrationArtifactStore,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
    TyreHierarchyInferenceResult,
)
from f1_rsai.modeling.tyre_uncertainty_calibration import (
    TyreDegradationInterval,
    degradation_interval,
)


@dataclass(frozen=True, slots=True)
class TyreCalibratedInferenceResult:
    inference: TyreHierarchyInferenceResult
    calibration_artifact_fingerprint: str
    interval: TyreDegradationInterval

    def __post_init__(self) -> None:
        validate_digest(
            "calibration_artifact_fingerprint",
            self.calibration_artifact_fingerprint,
        )

        if self.interval.model_fingerprint != self.inference.prediction.model_fingerprint:
            raise TyreDegradationError("Interval model provenance mismatch.")

        if self.interval.compound != self.inference.request.compound:
            raise TyreDegradationError("Interval compound mismatch.")

        if self.interval.prediction_seconds != self.inference.degradation_seconds:
            raise TyreDegradationError("Interval prediction mismatch.")

    @property
    def uncertainty_available(self) -> bool:
        return self.interval.radius_seconds is not None

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "inference": self.inference.payload(),
            "calibration_artifact_fingerprint": (self.calibration_artifact_fingerprint),
            "interval": self.interval.payload(),
            "uncertainty_available": (self.uncertainty_available),
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreCalibratedInferenceEngine:
    """Attach calibration only to the exact frozen model artifact."""

    def __init__(
        self,
        inference: TyreHierarchyInferenceEngine,
        calibration: TyreCalibrationArtifact,
    ) -> None:
        if inference.artifact.fingerprint() != calibration.inference_artifact_fingerprint:
            raise TyreDegradationError("Calibration inference artifact mismatch.")

        if inference.artifact.model_fingerprint != calibration.model_fingerprint:
            raise TyreDegradationError("Calibration model mismatch.")

        self.inference = inference
        self.calibration = calibration

    @classmethod
    def from_store(
        cls,
        inference: TyreHierarchyInferenceEngine,
        store: TyreCalibrationArtifactStore,
        digest: str,
    ) -> "TyreCalibratedInferenceEngine":
        return cls(
            inference,
            store.load(digest),
        )

    def predict(
        self,
        request: TyreHierarchyInferenceRequest,
    ) -> TyreCalibratedInferenceResult:
        inference = self.inference.predict(request)

        interval = degradation_interval(
            self.calibration.calibration,
            request.compound,
            prediction_seconds=inference.degradation_seconds,
            model_fingerprint=(inference.prediction.model_fingerprint),
        )

        return TyreCalibratedInferenceResult(
            inference=inference,
            calibration_artifact_fingerprint=(self.calibration.fingerprint()),
            interval=interval,
        )

    def predict_many(
        self,
        requests: tuple[TyreHierarchyInferenceRequest, ...],
    ) -> tuple[TyreCalibratedInferenceResult, ...]:
        return tuple(self.predict(request) for request in requests)
