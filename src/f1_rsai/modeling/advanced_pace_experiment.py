from __future__ import annotations

import platform
from dataclasses import dataclass
from importlib.metadata import version

from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_artifact_contract import (
    AdvancedPaceArtifactError,
    AdvancedPaceArtifactEvidence,
    artifact_sha256,
    canonical_artifact_json,
)
from f1_rsai.modeling.advanced_pace_diagnostics_pipeline import (
    AdvancedPaceDiagnosticsResult,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplit,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluationResult,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)

EXPERIMENT_REPORT_VERSION = 1


def current_runtime_versions() -> tuple[tuple[str, str], ...]:
    return (
        ("python", platform.python_version()),
        ("numpy", version("numpy")),
        ("pandas", version("pandas")),
        ("scipy", version("scipy")),
        ("scikit-learn", version("scikit-learn")),
        ("joblib", version("joblib")),
        ("pydantic", version("pydantic")),
    )


@dataclass(frozen=True, slots=True)
class AdvancedPaceExperiment:
    split: AdvancedPaceEvaluationSplit

    evaluation: AdvancedPaceFinalEvaluationResult

    diagnostics: AdvancedPaceDiagnosticsResult

    def __post_init__(self) -> None:
        if self.evaluation.split_fingerprint != self.split.fingerprint:
            raise AdvancedPaceArtifactError("Experiment evaluation split mismatch.")

        if self.diagnostics.split_fingerprint != self.split.fingerprint:
            raise AdvancedPaceArtifactError("Experiment diagnostic split mismatch.")

        if self.diagnostics.evaluation_fingerprint != self.evaluation.fingerprint:
            raise AdvancedPaceArtifactError("Experiment evaluation provenance mismatch.")

        if self.diagnostics.acceptance.evaluation_fingerprint != self.evaluation.fingerprint:
            raise AdvancedPaceArtifactError("Experiment acceptance provenance mismatch.")

        if self.diagnostics.champion_kind != self.evaluation.selection.champion_kind.value:
            raise AdvancedPaceArtifactError("Experiment champion mismatch.")

        if (
            self.champion_model.config.fingerprint
            != self.evaluation.selection.configuration_fingerprint
        ):
            raise AdvancedPaceArtifactError("Experiment champion configuration mismatch.")

        if (
            self.champion_model.fit_summary.training_partition_fingerprint
            != self.split.train.fingerprint
        ):
            raise AdvancedPaceArtifactError("Experiment training provenance mismatch.")

        if self.diagnostics.importance.partition_fingerprint != self.split.validation.fingerprint:
            raise AdvancedPaceArtifactError("Experiment importance provenance mismatch.")

        if (
            self.evaluation.champion.calibration.calibration_partition_fingerprint
            != self.split.calibration.fingerprint
        ):
            raise AdvancedPaceArtifactError("Experiment calibration provenance mismatch.")

        if self.evaluation.champion.point.partition_fingerprint != self.split.test.fingerprint:
            raise AdvancedPaceArtifactError("Experiment test provenance mismatch.")

    @property
    def champion_model(self) -> AdvancedPaceModel:
        return self.evaluation.tuning.training.candidate(
            self.evaluation.selection.champion_kind
        ).model

    @property
    def source_dataset_fingerprint(self) -> str:
        return self.split.train.dataset.source_dataset_fingerprint

    @property
    def evidence(self) -> AdvancedPaceArtifactEvidence:
        if self.diagnostics.acceptance.evidence_kind is AdvancedPaceEvidenceKind.SYNTHETIC:
            return AdvancedPaceArtifactEvidence.SYNTHETIC

        return AdvancedPaceArtifactEvidence.HISTORICAL_UNVERIFIED

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": (EXPERIMENT_REPORT_VERSION),
            "source_dataset_fingerprint": (self.source_dataset_fingerprint),
            "split_fingerprint": (self.split.fingerprint),
            "evaluation_fingerprint": (self.evaluation.fingerprint),
            "diagnostics_fingerprint": (self.diagnostics.fingerprint),
            "evidence": self.evidence.value,
            "split": self.split.summary(),
            "tuning": (self.evaluation.tuning.payload()),
            "evaluation": (self.evaluation.payload()),
            "diagnostics": (self.diagnostics.payload()),
            "champion_configuration": (self.champion_model.config.payload()),
            "champion_fit_summary": (self.champion_model.fit_summary.payload()),
            "runtime_versions": dict(current_runtime_versions()),
            "deployment_authorized": False,
        }

    @property
    def fingerprint(self) -> str:
        return artifact_sha256(canonical_artifact_json(self.payload()))
