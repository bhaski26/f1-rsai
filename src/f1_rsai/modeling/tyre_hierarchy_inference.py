"""Provenance-preserving inference from frozen hierarchy artifacts."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalPrediction,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyArtifact,
)
from f1_rsai.modeling.tyre_hierarchy_artifact_store import (
    TyreHierarchyArtifactStore,
)


@dataclass(frozen=True, slots=True)
class TyreHierarchyInferenceRequest:
    compound: TyreDegradationCompound

    driver_id: str
    circuit_id: str

    tyre_age_laps: float
    reference_age_laps: float

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Unsupported hierarchy inference compound.")

        for name, value in (
            ("driver_id", self.driver_id),
            ("circuit_id", self.circuit_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise TyreDegradationError(f"{name} must be a nonempty identifier.")

        validate_finite_number(
            "reference_age_laps",
            self.reference_age_laps,
            minimum=0.0,
        )

        validate_finite_number(
            "tyre_age_laps",
            self.tyre_age_laps,
            minimum=self.reference_age_laps,
        )

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "driver_id": self.driver_id,
            "circuit_id": self.circuit_id,
            "tyre_age_laps": self.tyre_age_laps,
            "reference_age_laps": self.reference_age_laps,
        }


@dataclass(frozen=True, slots=True)
class TyreHierarchyInferenceResult:
    request: TyreHierarchyInferenceRequest

    artifact_fingerprint: str

    prediction: TyreHierarchicalPrediction

    def __post_init__(self) -> None:
        validate_digest(
            "artifact_fingerprint",
            self.artifact_fingerprint,
        )

        prediction = self.prediction
        request = self.request

        if (
            prediction.compound != request.compound
            or prediction.driver_id != request.driver_id
            or prediction.circuit_id != request.circuit_id
            or prediction.tyre_age_laps != request.tyre_age_laps
            or prediction.reference_age_laps != request.reference_age_laps
        ):
            raise TyreDegradationError("Hierarchy inference request mismatch.")

    @property
    def degradation_seconds(self) -> float:
        return self.prediction.degradation_seconds

    @property
    def marginal_rate_seconds_per_lap(self) -> float:
        return self.prediction.marginal_rate_seconds_per_lap

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "request": self.request.payload(),
            "artifact_fingerprint": self.artifact_fingerprint,
            "model_fingerprint": (self.prediction.model_fingerprint),
            "baseline_degradation_seconds": (self.prediction.baseline_degradation_seconds),
            "circuit_effect": (self.prediction.circuit_effect.payload()),
            "driver_effect": (self.prediction.driver_effect.payload()),
            "degradation_seconds": self.degradation_seconds,
            "marginal_rate_seconds_per_lap": (self.marginal_rate_seconds_per_lap),
            "extrapolated": self.prediction.extrapolated,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreHierarchyInferenceEngine:
    """Perform hierarchical inference without model fitting."""

    def __init__(
        self,
        artifact: TyreHierarchyArtifact,
    ) -> None:
        self.artifact = artifact

    @classmethod
    def from_store(
        cls,
        store: TyreHierarchyArtifactStore,
        digest: str,
    ) -> "TyreHierarchyInferenceEngine":
        return cls(store.load(digest))

    def predict(
        self,
        request: TyreHierarchyInferenceRequest,
    ) -> TyreHierarchyInferenceResult:
        prediction = self.artifact.predict(
            request.compound,
            driver_id=request.driver_id,
            circuit_id=request.circuit_id,
            tyre_age_laps=request.tyre_age_laps,
            reference_age_laps=request.reference_age_laps,
        )

        return TyreHierarchyInferenceResult(
            request=request,
            artifact_fingerprint=self.artifact.fingerprint(),
            prediction=prediction,
        )

    def predict_many(
        self,
        requests: tuple[TyreHierarchyInferenceRequest, ...],
    ) -> tuple[TyreHierarchyInferenceResult, ...]:
        return tuple(self.predict(request) for request in requests)
