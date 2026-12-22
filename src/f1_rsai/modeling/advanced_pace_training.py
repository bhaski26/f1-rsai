from __future__ import annotations

from dataclasses import dataclass

from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplit,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
    default_advanced_model_configs,
)
from f1_rsai.modeling.advanced_pace_metrics import (
    AdvancedPaceEvaluation,
    evaluate_advanced_pace_partition,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceCandidateResult:
    model: AdvancedPaceModel
    validation: AdvancedPaceEvaluation

    @property
    def kind(self) -> AdvancedPaceModelKind:
        return self.model.config.kind

    def payload(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "configuration": self.model.config.payload(),
            "fit_summary": self.model.fit_summary.payload(),
            "validation": self.validation.payload(),
        }


@dataclass(frozen=True, slots=True)
class AdvancedPaceTrainingResult:
    split_fingerprint: str
    candidates: tuple[AdvancedPaceCandidateResult, ...]

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    def candidate(
        self,
        kind: AdvancedPaceModelKind,
    ) -> AdvancedPaceCandidateResult:
        for candidate in self.candidates:
            if candidate.kind is kind:
                return candidate

        raise AdvancedPaceModelError(f"Unknown model candidate: {kind.value}.")

    def validation_ranking(
        self,
    ) -> tuple[AdvancedPaceCandidateResult, ...]:
        return tuple(
            sorted(
                self.candidates,
                key=lambda candidate: (
                    candidate.validation.macro_mae_seconds,
                    candidate.validation.macro_rmse_seconds,
                    candidate.kind.value,
                ),
            )
        )

    def payload(self) -> dict[str, object]:
        return {
            "split_fingerprint": self.split_fingerprint,
            "candidate_count": self.candidate_count,
            "selection_metric": "macro_mae_seconds",
            "test_evaluated": False,
            "candidates": [candidate.payload() for candidate in self.validation_ranking()],
        }


class AdvancedPaceTrainer:
    """Train candidates and evaluate only the validation partition."""

    def __init__(
        self,
        configs: tuple[AdvancedPaceModelConfig, ...] | None = None,
    ) -> None:
        self.configs = default_advanced_model_configs() if configs is None else configs

        if not self.configs:
            raise AdvancedPaceModelError("At least one model candidate is required.")

        kinds = [config.kind for config in self.configs]

        if len(kinds) != len(set(kinds)):
            raise AdvancedPaceModelError("Duplicate model candidate kinds.")

    def fit(
        self,
        split: RaceContextChronologicalSplit,
    ) -> AdvancedPaceTrainingResult:
        results: list[AdvancedPaceCandidateResult] = []

        for config in self.configs:
            model = AdvancedPaceModel(config)

            model.fit(split.train)

            predictions = model.predict_partition(split.validation)

            evaluation = evaluate_advanced_pace_partition(
                split.validation,
                predictions,
            )

            results.append(
                AdvancedPaceCandidateResult(
                    model=model,
                    validation=evaluation,
                )
            )

        return AdvancedPaceTrainingResult(
            split_fingerprint=split.fingerprint,
            candidates=tuple(results),
        )
