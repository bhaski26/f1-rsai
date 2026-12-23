"""Reference-age normalization for multi-compound strategy forecasting."""

from dataclasses import dataclass
from math import isclose

from f1_rsai.modeling.pit_early_age_bridge import (
    PitDegradationPrediction,
    PitEarlyAgeBridge,
    PitEarlyAgePolicy,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
    validate_dry_compound,
    validate_identifier,
)
from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
)


class PitCompoundNormalizationError(PitStrategyError):
    """Invalid compound normalization request or result."""


@dataclass(frozen=True, slots=True)
class PitCompoundState:
    """Physical tyre state at the lap being predicted."""

    compound: TyreDegradationCompound
    tyre_age_laps: float
    driver_id: str
    circuit_id: str

    def __post_init__(self) -> None:
        validate_dry_compound(self.compound)

        validate_finite_number(
            "tyre_age_laps",
            self.tyre_age_laps,
            minimum=1.0,
        )

        validate_identifier("driver_id", self.driver_id)
        validate_identifier("circuit_id", self.circuit_id)

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "tyre_age_laps": self.tyre_age_laps,
            "driver_id": self.driver_id,
            "circuit_id": self.circuit_id,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitNormalizedDegradation:
    """Signed degradation relative to a common reference age."""

    state: PitCompoundState
    reference_age_laps: float
    signed_degradation_seconds: float
    artifact_fingerprint: str
    inference_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.state, PitCompoundState):
            raise PitCompoundNormalizationError("Invalid compound state.")

        validate_finite_number(
            "reference_age_laps",
            self.reference_age_laps,
            minimum=1.0,
        )

        validate_finite_number(
            "signed_degradation_seconds",
            self.signed_degradation_seconds,
        )

        validate_digest(
            "artifact_fingerprint",
            self.artifact_fingerprint,
        )

        validate_digest(
            "inference_fingerprint",
            self.inference_fingerprint,
        )

        if (
            self.state.tyre_age_laps < self.reference_age_laps
            and self.signed_degradation_seconds > 0.0
        ):
            raise PitCompoundNormalizationError(
                "Younger tyre cannot have positive relative degradation."
            )

        if (
            self.state.tyre_age_laps > self.reference_age_laps
            and self.signed_degradation_seconds < 0.0
        ):
            raise PitCompoundNormalizationError(
                "Older tyre cannot have negative relative degradation."
            )

        if (
            self.state.tyre_age_laps == self.reference_age_laps
            and self.signed_degradation_seconds != 0.0
        ):
            raise PitCompoundNormalizationError("Reference-age degradation must equal zero.")

    def payload(self) -> dict[str, object]:
        return {
            "state": self.state.payload(),
            "reference_age_laps": self.reference_age_laps,
            "signed_degradation_seconds": (self.signed_degradation_seconds),
            "artifact_fingerprint": self.artifact_fingerprint,
            "inference_fingerprint": self.inference_fingerprint,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitCompoundPaceChange:
    """Auditable compound and degradation pace difference."""

    baseline: PitNormalizedDegradation
    scenario: PitNormalizedDegradation
    compound_offset_fingerprint: str | None
    compound_change_seconds: float
    degradation_change_seconds: float

    def __post_init__(self) -> None:
        if self.baseline.artifact_fingerprint != self.scenario.artifact_fingerprint:
            raise PitCompoundNormalizationError("Tyre artifact mismatch.")

        if self.baseline.reference_age_laps != self.scenario.reference_age_laps:
            raise PitCompoundNormalizationError("Reference age mismatch.")

        if self.baseline.state.driver_id != self.scenario.state.driver_id:
            raise PitCompoundNormalizationError("Driver mismatch.")

        if self.baseline.state.circuit_id != self.scenario.state.circuit_id:
            raise PitCompoundNormalizationError("Circuit mismatch.")

        validate_finite_number(
            "compound_change_seconds",
            self.compound_change_seconds,
        )

        validate_finite_number(
            "degradation_change_seconds",
            self.degradation_change_seconds,
        )

        expected_degradation = (
            self.scenario.signed_degradation_seconds - self.baseline.signed_degradation_seconds
        )

        if not isclose(
            self.degradation_change_seconds,
            expected_degradation,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise PitCompoundNormalizationError("Degradation difference mismatch.")

        same_compound = self.baseline.state.compound is self.scenario.state.compound

        if same_compound:
            if self.compound_change_seconds != 0.0:
                raise PitCompoundNormalizationError("Same-compound offset must equal zero.")

            if self.compound_offset_fingerprint is not None:
                raise PitCompoundNormalizationError("Same-compound change must not use an offset.")

        else:
            if self.compound_offset_fingerprint is None:
                raise PitCompoundNormalizationError(
                    "Cross-compound change requires offset evidence."
                )

            validate_digest(
                "compound_offset_fingerprint",
                self.compound_offset_fingerprint,
            )

        validate_finite_number(
            "total_change_seconds",
            self.total_change_seconds,
        )

    @property
    def total_change_seconds(self) -> float:
        return self.compound_change_seconds + self.degradation_change_seconds

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "baseline": self.baseline.payload(),
            "scenario": self.scenario.payload(),
            "compound_offset_fingerprint": (self.compound_offset_fingerprint),
            "compound_change_seconds": (self.compound_change_seconds),
            "degradation_change_seconds": (self.degradation_change_seconds),
            "total_change_seconds": self.total_change_seconds,
            "historically_validated": False,
            "causal_counterfactual_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitCompoundNormalizer:
    """Normalize physical tyre ages without invalid inference requests."""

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
        *,
        offsets: TyreCompoundOffsetResult | None = None,
        reference_age_laps: float | None = None,
        early_age_policy: PitEarlyAgePolicy | None = None,
    ) -> None:
        self.inference = inference
        self.early_age_policy = early_age_policy
        self.early_age_bridge = (
            None if early_age_policy is None else PitEarlyAgeBridge(inference, early_age_policy)
        )
        self.offsets = offsets

        if reference_age_laps is None:
            reference_age_laps = (
                1.0 if offsets is None else float(offsets.configuration.reference_age_laps)
            )

        validate_finite_number(
            "reference_age_laps",
            reference_age_laps,
            minimum=1.0,
        )

        if offsets is not None:
            if (
                offsets.adjusted_dataset_fingerprint
                != inference.artifact.adjusted_dataset_fingerprint
            ):
                raise PitCompoundNormalizationError(
                    "Compound offsets use a different training dataset."
                )

            if reference_age_laps != offsets.configuration.reference_age_laps:
                raise PitCompoundNormalizationError("Compound offset reference age mismatch.")

        self.reference_age_laps = reference_age_laps

    def normalize(
        self,
        state: PitCompoundState,
    ) -> PitNormalizedDegradation:
        if not isinstance(state, PitCompoundState):
            raise PitCompoundNormalizationError("Invalid compound state.")

        lower_age = min(
            state.tyre_age_laps,
            self.reference_age_laps,
        )

        upper_age = max(
            state.tyre_age_laps,
            self.reference_age_laps,
        )

        prediction = self._predict_degradation(
            TyreHierarchyInferenceRequest(
                compound=state.compound,
                driver_id=state.driver_id,
                circuit_id=state.circuit_id,
                tyre_age_laps=upper_age,
                reference_age_laps=lower_age,
            )
        )

        signed_degradation = prediction.degradation_seconds

        if state.tyre_age_laps < self.reference_age_laps:
            signed_degradation = -signed_degradation

        if state.tyre_age_laps == self.reference_age_laps:
            signed_degradation = 0.0

        return PitNormalizedDegradation(
            state=state,
            reference_age_laps=self.reference_age_laps,
            signed_degradation_seconds=signed_degradation,
            artifact_fingerprint=(self.inference.artifact.fingerprint()),
            inference_fingerprint=prediction.fingerprint(),
        )

    def compare(
        self,
        baseline: PitCompoundState,
        scenario: PitCompoundState,
    ) -> PitCompoundPaceChange:
        if baseline.driver_id != scenario.driver_id:
            raise PitCompoundNormalizationError("Driver mismatch.")

        if baseline.circuit_id != scenario.circuit_id:
            raise PitCompoundNormalizationError("Circuit mismatch.")

        compound_change = 0.0
        offset_fingerprint = None

        if baseline.compound is not scenario.compound:
            if self.offsets is None:
                raise PitCompoundNormalizationError(
                    "Cross-compound prediction requires compound offsets."
                )

            compound_change = self.offsets.difference(
                baseline.compound,
                scenario.compound,
            )

            offset_fingerprint = self.offsets.fingerprint()

        baseline_result = self.normalize(baseline)
        scenario_result = self.normalize(scenario)

        return PitCompoundPaceChange(
            baseline=baseline_result,
            scenario=scenario_result,
            compound_offset_fingerprint=offset_fingerprint,
            compound_change_seconds=compound_change,
            degradation_change_seconds=(
                scenario_result.signed_degradation_seconds
                - baseline_result.signed_degradation_seconds
            ),
        )
