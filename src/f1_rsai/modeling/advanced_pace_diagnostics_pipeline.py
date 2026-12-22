from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceAcceptanceConfig,
    AdvancedPaceAcceptanceEvaluator,
    AdvancedPaceAcceptanceReport,
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_diagnostics import (
    AdvancedPaceDiagnostics,
    diagnose_advanced_pace_model,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplit,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluationResult,
)
from f1_rsai.modeling.advanced_pace_importance import (
    AdvancedPaceImportanceConfig,
    AdvancedPaceImportanceResult,
    AdvancedPacePermutationImportance,
)

DIAGNOSTICS_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class AdvancedPaceDiagnosticsConfig:
    importance: AdvancedPaceImportanceConfig = field(default_factory=AdvancedPaceImportanceConfig)

    acceptance: AdvancedPaceAcceptanceConfig = field(default_factory=AdvancedPaceAcceptanceConfig)


@dataclass(frozen=True, slots=True)
class AdvancedPaceDiagnosticsResult:
    evaluation_fingerprint: str
    split_fingerprint: str

    champion_kind: str

    diagnostics: AdvancedPaceDiagnostics

    importance: AdvancedPaceImportanceResult

    acceptance: AdvancedPaceAcceptanceReport

    def payload(self) -> dict[str, object]:
        return {
            "version": DIAGNOSTICS_VERSION,
            "evaluation_fingerprint": (self.evaluation_fingerprint),
            "split_fingerprint": (self.split_fingerprint),
            "champion_kind": self.champion_kind,
            "diagnostics": self.diagnostics.payload(),
            "importance": self.importance.payload(),
            "acceptance": self.acceptance.payload(),
            "champion_changed": False,
            "test_used_for_feature_importance": False,
            "deployment_authorized": False,
        }

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.payload(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()


class AdvancedPaceDiagnosticsPipeline:
    def __init__(
        self,
        config: AdvancedPaceDiagnosticsConfig | None = None,
    ) -> None:
        self.config = AdvancedPaceDiagnosticsConfig() if config is None else config

    def evaluate(
        self,
        split: AdvancedPaceEvaluationSplit,
        result: AdvancedPaceFinalEvaluationResult,
        *,
        evidence_kind: AdvancedPaceEvidenceKind,
    ) -> AdvancedPaceDiagnosticsResult:
        if result.split_fingerprint != split.fingerprint:
            raise AdvancedPaceModelError("Diagnostic evaluation split mismatch.")

        if result.selection.validation_partition_fingerprint != split.validation.fingerprint:
            raise AdvancedPaceModelError("Diagnostic validation provenance mismatch.")

        model = result.tuning.training.candidate(result.selection.champion_kind).model

        if model.config.fingerprint != result.selection.configuration_fingerprint:
            raise AdvancedPaceModelError("Diagnostic champion configuration mismatch.")

        if model.fit_summary.training_partition_fingerprint != split.train.fingerprint:
            raise AdvancedPaceModelError("Diagnostic training provenance mismatch.")

        for candidate in result.candidates:
            if (
                candidate.calibration.calibration_partition_fingerprint
                != split.calibration.fingerprint
            ):
                raise AdvancedPaceModelError("Diagnostic calibration provenance mismatch.")

            if (
                candidate.point.partition_fingerprint != split.test.fingerprint
                or candidate.intervals.partition_fingerprint != split.test.fingerprint
            ):
                raise AdvancedPaceModelError("Diagnostic test provenance mismatch.")

        diagnostics = diagnose_advanced_pace_model(
            model,
            split.validation,
        )

        importance = AdvancedPacePermutationImportance(self.config.importance).evaluate(
            model,
            split.validation,
        )

        acceptance = AdvancedPaceAcceptanceEvaluator(self.config.acceptance).evaluate(
            result,
            evidence_kind=evidence_kind,
            training_races=split.train.race_count,
            calibration_races=(split.calibration.race_count),
        )

        return AdvancedPaceDiagnosticsResult(
            evaluation_fingerprint=result.fingerprint,
            split_fingerprint=split.fingerprint,
            champion_kind=(result.selection.champion_kind.value),
            diagnostics=diagnostics,
            importance=importance,
            acceptance=acceptance,
        )
