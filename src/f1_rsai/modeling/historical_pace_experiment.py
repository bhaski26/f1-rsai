from __future__ import annotations

from dataclasses import dataclass

from f1_rsai.data.fastf1_batch_manifest import (
    FastF1BatchManifest,
)
from f1_rsai.data.historical_race_context import (
    HistoricalRaceContextBuilder,
    HistoricalRaceContextDataset,
)
from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplit,
    AdvancedPaceEvaluationSplitter,
)
from f1_rsai.modeling.advanced_pace_experiment_runner import (
    AdvancedPaceExperimentRunner,
    AdvancedPaceExperimentRunResult,
)


@dataclass(frozen=True, slots=True)
class HistoricalPaceExperimentResult:
    historical: HistoricalRaceContextDataset

    split: AdvancedPaceEvaluationSplit

    run: AdvancedPaceExperimentRunResult

    def payload(self) -> dict[str, object]:
        return {
            "historical_provenance": (self.historical.payload()),
            "historical_provenance_fingerprint": (self.historical.fingerprint),
            "split_fingerprint": (self.split.fingerprint),
            "experiment_fingerprint": (self.run.artifact.manifest.experiment_fingerprint),
            "artifact_manifest_fingerprint": (self.run.artifact.manifest.fingerprint),
            "deployment_authorized": False,
        }


class HistoricalPaceExperimentRunner:
    def __init__(
        self,
        historical_builder: HistoricalRaceContextBuilder,
        runner: AdvancedPaceExperimentRunner,
        splitter: AdvancedPaceEvaluationSplitter | None = None,
    ) -> None:
        self.historical_builder = historical_builder

        self.runner = runner

        self.splitter = AdvancedPaceEvaluationSplitter() if splitter is None else splitter

    def run(
        self,
        acquisition: FastF1BatchManifest,
        collection_fingerprint: str,
        *,
        test_season: int | None = None,
        candidates: tuple[AdvancedPaceModelConfig, ...] | None = None,
    ) -> HistoricalPaceExperimentResult:
        historical = self.historical_builder.build(
            acquisition,
            collection_fingerprint,
            require_complete=True,
        )

        split = self.splitter.split(
            historical.dataset,
            test_season=test_season,
        )

        acquisition.verify_publications()

        result = self.runner.run(
            split,
            evidence_kind=(AdvancedPaceEvidenceKind.HISTORICAL),
            candidates=candidates,
        )

        return HistoricalPaceExperimentResult(
            historical=historical,
            split=split,
            run=result,
        )
