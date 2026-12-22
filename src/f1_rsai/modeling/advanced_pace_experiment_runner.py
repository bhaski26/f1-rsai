from __future__ import annotations

from dataclasses import dataclass, field

from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_artifact_contract import (
    artifact_sha256,
    canonical_artifact_json,
)
from f1_rsai.modeling.advanced_pace_artifact_store import (
    AdvancedPaceArtifactStore,
    AdvancedPaceStoredArtifact,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
)
from f1_rsai.modeling.advanced_pace_diagnostics_pipeline import (
    AdvancedPaceDiagnosticsConfig,
    AdvancedPaceDiagnosticsPipeline,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplit,
)
from f1_rsai.modeling.advanced_pace_experiment import (
    AdvancedPaceExperiment,
    current_runtime_versions,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluationConfig,
    AdvancedPaceFinalEvaluator,
)
from f1_rsai.modeling.advanced_pace_race_reservations import (
    AdvancedPaceRaceReservationStore,
)
from f1_rsai.modeling.advanced_pace_test_registry import (
    AdvancedPaceTestRegistry,
    AdvancedPaceTestRun,
    AdvancedPaceTestRunIdentity,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceExperimentRunnerConfig:
    evaluation: AdvancedPaceFinalEvaluationConfig = field(
        default_factory=AdvancedPaceFinalEvaluationConfig
    )

    diagnostics: AdvancedPaceDiagnosticsConfig = field(
        default_factory=AdvancedPaceDiagnosticsConfig
    )

    def payload(self) -> dict[str, object]:
        return {
            "version": 1,
            "evaluation": self.evaluation.payload(),
            "importance": {
                "repeats": (self.diagnostics.importance.repeats),
                "random_state": (self.diagnostics.importance.random_state),
            },
            "acceptance": (self.diagnostics.acceptance.payload()),
        }


@dataclass(frozen=True, slots=True)
class AdvancedPaceExperimentRunResult:
    experiment: AdvancedPaceExperiment

    artifact: AdvancedPaceStoredArtifact

    registration: AdvancedPaceTestRun


class AdvancedPaceExperimentRunner:
    def __init__(
        self,
        store: AdvancedPaceArtifactStore,
        registry: AdvancedPaceTestRegistry,
        config: AdvancedPaceExperimentRunnerConfig | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.race_reservations = AdvancedPaceRaceReservationStore(registry.path)

        self.config = AdvancedPaceExperimentRunnerConfig() if config is None else config

    def run(
        self,
        split: AdvancedPaceEvaluationSplit,
        *,
        evidence_kind: AdvancedPaceEvidenceKind,
        candidates: tuple[AdvancedPaceModelConfig, ...] | None = None,
    ) -> AdvancedPaceExperimentRunResult:
        identity = AdvancedPaceTestRunIdentity(
            source_dataset_fingerprint=(split.train.dataset.source_dataset_fingerprint),
            test_partition_fingerprint=(split.test.fingerprint),
        )

        protocol: dict[str, object] = {
            "configuration": self.config.payload(),
            "split_fingerprint": split.fingerprint,
            "evidence_kind": evidence_kind.value,
            "runtime_versions": dict(current_runtime_versions()),
            "candidates": (
                [candidate.payload() for candidate in candidates]
                if candidates is not None
                else None
            ),
        }

        protocol_fingerprint = artifact_sha256(canonical_artifact_json(protocol))

        if evidence_kind is AdvancedPaceEvidenceKind.HISTORICAL:
            self.race_reservations.reserve(
                split.test.race_keys,
                protocol_fingerprint=protocol_fingerprint,
            )

        self.registry.begin(
            identity,
            protocol_fingerprint=(protocol_fingerprint),
        )

        try:
            evaluation = AdvancedPaceFinalEvaluator(self.config.evaluation).evaluate(
                split,
                candidates=candidates,
            )

            diagnostics = AdvancedPaceDiagnosticsPipeline(self.config.diagnostics).evaluate(
                split,
                evaluation,
                evidence_kind=evidence_kind,
            )

            experiment = AdvancedPaceExperiment(
                split=split,
                evaluation=evaluation,
                diagnostics=diagnostics,
            )

            artifact = self.store.save(experiment)

        except Exception:
            self.registry.fail(identity)
            raise

        registration = self.registry.complete(
            identity,
            experiment_fingerprint=(artifact.manifest.experiment_fingerprint),
        )

        return AdvancedPaceExperimentRunResult(
            experiment=experiment,
            artifact=artifact,
            registration=registration,
        )
