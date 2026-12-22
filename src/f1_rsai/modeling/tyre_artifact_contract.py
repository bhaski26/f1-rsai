"""Versioned and immutable tyre degradation inference artifacts."""

from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

TYRE_ARTIFACT_SCHEMA_VERSION = 1
TYRE_ARTIFACT_VERSION = "1.0.0"


class TyreArtifactError(TyreDegradationError):
    """Invalid or incompatible tyre model artifact."""


class TyreArtifactNotFound(TyreArtifactError):
    """Requested tyre model artifact does not exist."""


class TyreArtifactEvidence(StrEnum):
    EXPLORATORY = "exploratory"
    SYNTHETIC_EVALUATION = "synthetic_evaluation"


class TyreArtifactCurveStatus(StrEnum):
    COMPOUND_SPECIFIC = "compound_specific"
    POOLED_FALLBACK = "pooled_fallback"


@dataclass(frozen=True, slots=True)
class TyreArtifactCurve:
    compound: TyreDegradationCompound
    status: TyreArtifactCurveStatus
    curve: TyreDegradationCurve

    minimum_observed_age_laps: int
    maximum_observed_age_laps: int

    training_observations: int
    training_stints: int
    training_races: int

    training_dataset_fingerprint: str

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise TyreArtifactError("Artifact requires a supported dry compound.")

        if not isinstance(
            self.status,
            TyreArtifactCurveStatus,
        ):
            raise TyreArtifactError("Invalid artifact curve status.")

        validate_integer(
            "minimum_observed_age_laps",
            self.minimum_observed_age_laps,
            minimum=1,
        )

        validate_integer(
            "maximum_observed_age_laps",
            self.maximum_observed_age_laps,
            minimum=self.minimum_observed_age_laps,
        )

        for count in (
            self.training_observations,
            self.training_stints,
            self.training_races,
        ):
            validate_integer(
                "training_count",
                count,
                minimum=1,
            )

        if not (self.training_races <= self.training_stints <= self.training_observations):
            raise TyreArtifactError("Artifact training inventory is inconsistent.")

        validate_digest(
            "training_dataset_fingerprint",
            self.training_dataset_fingerprint,
        )

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "status": self.status.value,
            "curve": self.curve.payload(),
            "minimum_observed_age_laps": (self.minimum_observed_age_laps),
            "maximum_observed_age_laps": (self.maximum_observed_age_laps),
            "training_observations": self.training_observations,
            "training_stints": self.training_stints,
            "training_races": self.training_races,
            "training_dataset_fingerprint": (self.training_dataset_fingerprint),
        }


@dataclass(frozen=True, slots=True)
class TyreModelArtifact:
    model_kind: TyreDegradationModelKind

    evidence: TyreArtifactEvidence

    fitted_model_fingerprint: str
    training_dataset_fingerprint: str

    curves: tuple[TyreArtifactCurve, ...]

    evaluation_fingerprint: str | None = None

    maximum_prediction_age_laps: float = 80.0
    maximum_degradation_seconds: float = 30.0

    schema_version: int = TYRE_ARTIFACT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_integer(
            "schema_version",
            self.schema_version,
            minimum=1,
        )

        if self.schema_version != TYRE_ARTIFACT_SCHEMA_VERSION:
            raise TyreArtifactError("Unsupported tyre artifact schema version.")

        if not isinstance(
            self.model_kind,
            TyreDegradationModelKind,
        ):
            raise TyreArtifactError("Invalid artifact model kind.")

        if not isinstance(
            self.evidence,
            TyreArtifactEvidence,
        ):
            raise TyreArtifactError("Invalid artifact evidence.")

        validate_digest(
            "fitted_model_fingerprint",
            self.fitted_model_fingerprint,
        )

        validate_digest(
            "training_dataset_fingerprint",
            self.training_dataset_fingerprint,
        )

        if self.evaluation_fingerprint is not None:
            validate_digest(
                "evaluation_fingerprint",
                self.evaluation_fingerprint,
            )

        if (
            self.evidence == TyreArtifactEvidence.SYNTHETIC_EVALUATION
            and self.evaluation_fingerprint is None
        ):
            raise TyreArtifactError("Synthetic evaluation provenance is required.")

        if (
            self.evidence == TyreArtifactEvidence.EXPLORATORY
            and self.evaluation_fingerprint is not None
        ):
            raise TyreArtifactError("Exploratory artifacts cannot claim evaluation provenance.")

        validate_finite_number(
            "maximum_prediction_age_laps",
            self.maximum_prediction_age_laps,
            minimum=1.0,
            maximum=80.0,
        )

        validate_finite_number(
            "maximum_degradation_seconds",
            self.maximum_degradation_seconds,
            minimum=0.0,
        )

        if self.maximum_degradation_seconds == 0.0:
            raise TyreArtifactError("Maximum degradation must be positive.")

        expected = tuple(
            sorted(
                DRY_TYRE_COMPOUNDS,
                key=lambda compound: compound.value,
            )
        )

        actual = tuple(entry.compound for entry in self.curves)

        if actual != expected:
            raise TyreArtifactError("Artifact compound inventory must be complete and ordered.")

        for entry in self.curves:
            if entry.curve.kind != self.model_kind:
                raise TyreArtifactError("Artifact curve model kind mismatch.")

    @property
    def deployment_authorized(self) -> bool:
        return False

    def curve_for(
        self,
        compound: TyreDegradationCompound,
    ) -> TyreArtifactCurve:
        for entry in self.curves:
            if entry.compound == compound:
                return entry

        raise TyreArtifactError("Requested compound is unavailable.")

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "artifact_version": TYRE_ARTIFACT_VERSION,
            "model_kind": self.model_kind.value,
            "evidence": self.evidence.value,
            "fitted_model_fingerprint": (self.fitted_model_fingerprint),
            "training_dataset_fingerprint": (self.training_dataset_fingerprint),
            "evaluation_fingerprint": (self.evaluation_fingerprint),
            "maximum_prediction_age_laps": (self.maximum_prediction_age_laps),
            "maximum_degradation_seconds": (self.maximum_degradation_seconds),
            "curves": [entry.payload() for entry in self.curves],
            "allow_extrapolation": False,
            "historical_acceptance_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
