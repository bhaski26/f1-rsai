"""Explicit early-age assumptions for pit strategy forecasting."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyDomainError,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
    TyreHierarchyInferenceResult,
)


@dataclass(frozen=True, slots=True)
class PitEarlyAgePolicy:
    """Bound an assumed linear bridge below observed tyre ages."""

    maximum_bridge_laps: float = 5.0
    maximum_rate_seconds_per_lap: float = 0.5

    def __post_init__(self) -> None:
        validate_finite_number(
            "maximum_bridge_laps",
            self.maximum_bridge_laps,
            minimum=0.0,
        )
        validate_finite_number(
            "maximum_rate_seconds_per_lap",
            self.maximum_rate_seconds_per_lap,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "maximum_bridge_laps": self.maximum_bridge_laps,
            "maximum_rate_seconds_per_lap": (self.maximum_rate_seconds_per_lap),
            "method": "bounded_observed_boundary_tangent",
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitEarlyAgePrediction:
    """Separate assumed early degradation from observed inference."""

    request: TyreHierarchyInferenceRequest
    observed_prediction: TyreHierarchyInferenceResult
    policy: PitEarlyAgePolicy
    boundary_age_laps: float
    assumed_rate_seconds_per_lap: float

    def __post_init__(self) -> None:
        validate_finite_number(
            "boundary_age_laps",
            self.boundary_age_laps,
            minimum=0.0,
        )
        validate_finite_number(
            "assumed_rate_seconds_per_lap",
            self.assumed_rate_seconds_per_lap,
            minimum=0.0,
            maximum=self.policy.maximum_rate_seconds_per_lap,
        )

        request = self.request
        observed = self.observed_prediction.request

        if request.reference_age_laps >= self.boundary_age_laps:
            raise TyreHierarchyDomainError("Early-age bridge requires an early reference age.")

        if self.boundary_age_laps - request.reference_age_laps > self.policy.maximum_bridge_laps:
            raise TyreHierarchyDomainError("Early-age bridge exceeds its configured length.")

        if (
            observed.compound != request.compound
            or observed.driver_id != request.driver_id
            or observed.circuit_id != request.circuit_id
            or observed.reference_age_laps != self.boundary_age_laps
            or observed.tyre_age_laps != max(request.tyre_age_laps, self.boundary_age_laps)
        ):
            raise TyreHierarchyDomainError("Observed inference does not match bridge request.")

    @property
    def artifact_fingerprint(self) -> str:
        return self.observed_prediction.artifact_fingerprint

    @property
    def assumed_laps(self) -> float:
        return (
            min(self.request.tyre_age_laps, self.boundary_age_laps)
            - self.request.reference_age_laps
        )

    @property
    def assumed_degradation_seconds(self) -> float:
        return self.assumed_laps * self.assumed_rate_seconds_per_lap

    @property
    def degradation_seconds(self) -> float:
        return self.assumed_degradation_seconds + self.observed_prediction.degradation_seconds

    @property
    def marginal_rate_seconds_per_lap(self) -> float:
        if self.request.tyre_age_laps < self.boundary_age_laps:
            return self.assumed_rate_seconds_per_lap

        return self.observed_prediction.marginal_rate_seconds_per_lap

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "request": self.request.payload(),
            "artifact_fingerprint": self.artifact_fingerprint,
            "observed_prediction_fingerprint": (self.observed_prediction.fingerprint()),
            "policy_fingerprint": self.policy.fingerprint(),
            "boundary_age_laps": self.boundary_age_laps,
            "assumed_laps": self.assumed_laps,
            "assumed_rate_seconds_per_lap": (self.assumed_rate_seconds_per_lap),
            "assumed_degradation_seconds": (self.assumed_degradation_seconds),
            "degradation_seconds": self.degradation_seconds,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


PitDegradationPrediction = TyreHierarchyInferenceResult | PitEarlyAgePrediction


class PitEarlyAgeBridge:
    """Permit explicit early assumptions while rejecting late extrapolation."""

    def __init__(
        self,
        inference: TyreHierarchyInferenceEngine,
        policy: PitEarlyAgePolicy,
    ) -> None:
        self.inference = inference
        self.policy = policy

    def predict(
        self,
        request: TyreHierarchyInferenceRequest,
    ) -> PitDegradationPrediction:
        artifact = self.inference.artifact
        curve = artifact.curve_for(request.compound)

        boundary = curve.minimum_observed_age_laps

        if (
            request.tyre_age_laps > curve.maximum_observed_age_laps
            or request.tyre_age_laps > artifact.maximum_prediction_age_laps
        ):
            raise TyreHierarchyDomainError("Requested tyre age exceeds the observed model domain.")

        if request.reference_age_laps >= boundary:
            return self.inference.predict(request)

        if boundary - request.reference_age_laps > self.policy.maximum_bridge_laps:
            raise TyreHierarchyDomainError("Early-age bridge exceeds its configured length.")

        boundary_prediction = self.inference.predict(
            TyreHierarchyInferenceRequest(
                compound=request.compound,
                driver_id=request.driver_id,
                circuit_id=request.circuit_id,
                tyre_age_laps=boundary,
                reference_age_laps=boundary,
            )
        )

        rate = boundary_prediction.marginal_rate_seconds_per_lap

        if rate > self.policy.maximum_rate_seconds_per_lap:
            raise TyreHierarchyDomainError(
                "Boundary degradation rate exceeds the early-age policy."
            )

        observed_prediction = self.inference.predict(
            TyreHierarchyInferenceRequest(
                compound=request.compound,
                driver_id=request.driver_id,
                circuit_id=request.circuit_id,
                tyre_age_laps=max(request.tyre_age_laps, boundary),
                reference_age_laps=boundary,
            )
        )

        prediction = PitEarlyAgePrediction(
            request=request,
            observed_prediction=observed_prediction,
            policy=self.policy,
            boundary_age_laps=boundary,
            assumed_rate_seconds_per_lap=rate,
        )

        if prediction.degradation_seconds > artifact.maximum_degradation_seconds:
            raise TyreHierarchyDomainError("Combined degradation exceeds the model safety limit.")

        return prediction
