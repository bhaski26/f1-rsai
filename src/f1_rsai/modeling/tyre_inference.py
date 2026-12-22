"""Bounded inference using persisted tyre degradation artifacts."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_artifact_contract import (
    TyreArtifactCurveStatus,
    TyreArtifactError,
    TyreArtifactEvidence,
    TyreModelArtifact,
)
from f1_rsai.modeling.tyre_artifact_store import (
    TyreArtifactStore,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationModelKind,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_degradation_math import (
    marginal_degradation_rate,
    relative_degradation,
)


@dataclass(frozen=True, slots=True)
class TyreInferenceRequest:
    compound: TyreDegradationCompound

    tyre_age_laps: float
    reference_age_laps: float

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise TyreArtifactError("Inference requires a supported dry compound.")

        validate_finite_number(
            "reference_age_laps",
            self.reference_age_laps,
            minimum=1.0,
        )

        validate_finite_number(
            "tyre_age_laps",
            self.tyre_age_laps,
            minimum=self.reference_age_laps,
        )

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "tyre_age_laps": self.tyre_age_laps,
            "reference_age_laps": self.reference_age_laps,
        }


@dataclass(frozen=True, slots=True)
class TyreInferenceResult:
    request: TyreInferenceRequest

    model_kind: TyreDegradationModelKind
    curve_status: TyreArtifactCurveStatus

    evidence: TyreArtifactEvidence

    degradation_seconds: float
    marginal_rate_seconds_per_lap: float

    artifact_fingerprint: str
    curve_fingerprint: str

    def __post_init__(self) -> None:
        validate_finite_number(
            "degradation_seconds",
            self.degradation_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "marginal_rate_seconds_per_lap",
            self.marginal_rate_seconds_per_lap,
            minimum=0.0,
        )

        validate_digest(
            "artifact_fingerprint",
            self.artifact_fingerprint,
        )

        validate_digest(
            "curve_fingerprint",
            self.curve_fingerprint,
        )

    @property
    def extrapolated(self) -> bool:
        return False

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "request": self.request.payload(),
            "model_kind": self.model_kind.value,
            "curve_status": self.curve_status.value,
            "evidence": self.evidence.value,
            "degradation_seconds": self.degradation_seconds,
            "marginal_rate_seconds_per_lap": (self.marginal_rate_seconds_per_lap),
            "artifact_fingerprint": (self.artifact_fingerprint),
            "curve_fingerprint": self.curve_fingerprint,
            "extrapolated": False,
            "physical_tyre_wear_established": False,
            "historical_acceptance_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreInferenceEngine:
    """Research-only inference from an immutable tyre artifact."""

    def __init__(
        self,
        artifact: TyreModelArtifact,
    ) -> None:
        self.artifact = artifact
        self.artifact_fingerprint = artifact.fingerprint()

    @classmethod
    def from_store(
        cls,
        store: TyreArtifactStore,
        fingerprint: str,
    ) -> "TyreInferenceEngine":
        return cls(store.load(fingerprint))

    def predict(
        self,
        request: TyreInferenceRequest,
    ) -> TyreInferenceResult:
        artifact = self.artifact

        entry = artifact.curve_for(request.compound)

        if request.reference_age_laps < entry.minimum_observed_age_laps:
            raise TyreArtifactError("Reference age is outside the observed training domain.")

        if request.tyre_age_laps > entry.maximum_observed_age_laps:
            raise TyreArtifactError("Requested tyre age is outside the observed training domain.")

        if request.tyre_age_laps > artifact.maximum_prediction_age_laps:
            raise TyreArtifactError("Requested tyre age exceeds the configured prediction limit.")

        degradation = relative_degradation(
            entry.curve,
            request.tyre_age_laps,
            reference_age_laps=(request.reference_age_laps),
        )

        validate_finite_number(
            "degradation_seconds",
            degradation,
            minimum=0.0,
            maximum=(artifact.maximum_degradation_seconds),
        )

        rate = marginal_degradation_rate(
            entry.curve,
            request.tyre_age_laps,
        )

        return TyreInferenceResult(
            request=request,
            model_kind=artifact.model_kind,
            curve_status=entry.status,
            evidence=artifact.evidence,
            degradation_seconds=degradation,
            marginal_rate_seconds_per_lap=rate,
            artifact_fingerprint=self.artifact_fingerprint,
            curve_fingerprint=entry.curve.fingerprint,
        )

    def predict_many(
        self,
        requests: tuple[TyreInferenceRequest, ...],
    ) -> tuple[TyreInferenceResult, ...]:
        return tuple(self.predict(request) for request in requests)
