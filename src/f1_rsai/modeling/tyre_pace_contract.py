"""Contracts for tyre-aware pace composition."""

from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceRequest,
    TyreInferenceResult,
)

TYRE_PACE_SCHEMA_VERSION = 1


class TyrePaceError(TyreDegradationError):
    """Invalid tyre-aware pace composition."""


class TyrePaceBaselineKind(StrEnum):
    CONTEXT_ONLY = "context_only"
    TYRE_INCLUSIVE = "tyre_inclusive"


@dataclass(frozen=True, slots=True)
class TyrePaceRequest:
    baseline_lap_time_seconds: float
    baseline_kind: TyrePaceBaselineKind
    scenario: TyreInferenceRequest
    baseline_source_fingerprint: str

    baseline_tyre: TyreInferenceRequest | None = None

    fuel_change_seconds: float = 0.0
    track_change_seconds: float = 0.0

    def __post_init__(self) -> None:
        validate_finite_number(
            "baseline_lap_time_seconds",
            self.baseline_lap_time_seconds,
            minimum=1.0,
        )

        validate_digest(
            "baseline_source_fingerprint",
            self.baseline_source_fingerprint,
        )

        if not isinstance(
            self.baseline_kind,
            TyrePaceBaselineKind,
        ):
            raise TyrePaceError("Invalid pace baseline kind.")

        if self.baseline_kind == TyrePaceBaselineKind.TYRE_INCLUSIVE and self.baseline_tyre is None:
            raise TyrePaceError("Tyre-inclusive baseline requires baseline tyre state.")

        if (
            self.baseline_kind == TyrePaceBaselineKind.CONTEXT_ONLY
            and self.baseline_tyre is not None
        ):
            raise TyrePaceError("Context-only baseline cannot include baseline tyre state.")

        if self.baseline_tyre is not None and self.baseline_tyre.compound != self.scenario.compound:
            raise TyrePaceError("Cross-compound composition requires compound pace offsets.")

        if (
            self.baseline_tyre is not None
            and self.baseline_tyre.reference_age_laps != self.scenario.reference_age_laps
        ):
            raise TyrePaceError("Baseline and scenario require a common reference age.")

        validate_finite_number(
            "fuel_change_seconds",
            self.fuel_change_seconds,
        )

        validate_finite_number(
            "track_change_seconds",
            self.track_change_seconds,
        )

    @property
    def context_change_seconds(self) -> float:
        return self.fuel_change_seconds + self.track_change_seconds

    def payload(self) -> dict[str, object]:
        return {
            "baseline_lap_time_seconds": (self.baseline_lap_time_seconds),
            "baseline_kind": self.baseline_kind.value,
            "baseline_source_fingerprint": (self.baseline_source_fingerprint),
            "scenario": self.scenario.payload(),
            "baseline_tyre": (
                self.baseline_tyre.payload() if self.baseline_tyre is not None else None
            ),
            "fuel_change_seconds": self.fuel_change_seconds,
            "track_change_seconds": self.track_change_seconds,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyrePaceResult:
    request: TyrePaceRequest

    scenario_prediction: TyreInferenceResult
    baseline_prediction: TyreInferenceResult | None

    tyre_change_seconds: float
    context_change_seconds: float
    predicted_lap_time_seconds: float

    def __post_init__(self) -> None:
        if self.scenario_prediction.request != self.request.scenario:
            raise TyrePaceError("Scenario prediction provenance mismatch.")

        baseline_degradation = 0.0

        if self.baseline_prediction is not None:
            if self.baseline_prediction.request != self.request.baseline_tyre:
                raise TyrePaceError("Baseline prediction provenance mismatch.")

            if (
                self.baseline_prediction.artifact_fingerprint
                != self.scenario_prediction.artifact_fingerprint
            ):
                raise TyrePaceError("Baseline and scenario artifact mismatch.")

            baseline_degradation = self.baseline_prediction.degradation_seconds

        elif self.request.baseline_tyre is not None:
            raise TyrePaceError("Required baseline prediction is missing.")

        validate_finite_number(
            "tyre_change_seconds",
            self.tyre_change_seconds,
        )

        validate_finite_number(
            "context_change_seconds",
            self.context_change_seconds,
        )

        validate_finite_number(
            "predicted_lap_time_seconds",
            self.predicted_lap_time_seconds,
            minimum=1.0,
        )

        expected_tyre_change = self.scenario_prediction.degradation_seconds - baseline_degradation

        if abs(self.tyre_change_seconds - expected_tyre_change) > 1e-9:
            raise TyrePaceError("Tyre adjustment is inconsistent.")

        if abs(self.context_change_seconds - self.request.context_change_seconds) > 1e-9:
            raise TyrePaceError("Context adjustment is inconsistent.")

        expected_pace = (
            self.request.baseline_lap_time_seconds
            + self.tyre_change_seconds
            + self.context_change_seconds
        )

        if abs(self.predicted_lap_time_seconds - expected_pace) > 1e-9:
            raise TyrePaceError("Composed lap time is inconsistent.")

    @property
    def deployment_authorized(self) -> bool:
        return False

    @property
    def artifact_fingerprint(self) -> str:
        return self.scenario_prediction.artifact_fingerprint

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": TYRE_PACE_SCHEMA_VERSION,
            "request": self.request.payload(),
            "scenario_prediction": (self.scenario_prediction.payload()),
            "baseline_prediction": (
                self.baseline_prediction.payload() if self.baseline_prediction is not None else None
            ),
            "tyre_change_seconds": self.tyre_change_seconds,
            "context_change_seconds": self.context_change_seconds,
            "predicted_lap_time_seconds": (self.predicted_lap_time_seconds),
            "artifact_fingerprint": self.artifact_fingerprint,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
