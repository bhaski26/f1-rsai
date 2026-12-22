from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_training import (
    AdvancedPaceTrainingResult,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceSelection:
    champion_kind: AdvancedPaceModelKind

    configuration_fingerprint: str

    validation_partition_fingerprint: str

    validation_macro_mae_seconds: float
    validation_macro_rmse_seconds: float

    candidate_count: int

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = asdict(self)

        payload["champion_kind"] = self.champion_kind.value

        payload["selection_partition"] = "validation"

        payload["selection_metric"] = "macro_mae_seconds"

        return payload


def select_validation_champion(
    training: AdvancedPaceTrainingResult,
) -> AdvancedPaceSelection:
    if not training.candidates:
        raise AdvancedPaceModelError("Champion selection requires candidates.")

    fingerprints = {candidate.validation.partition_fingerprint for candidate in training.candidates}

    if len(fingerprints) != 1:
        raise AdvancedPaceModelError("Candidate validation partitions differ.")

    for candidate in training.candidates:
        if candidate.validation.partition_name != "validation":
            raise AdvancedPaceModelError("Champion selection requires validation metrics.")

        for value in (
            candidate.validation.macro_mae_seconds,
            candidate.validation.macro_rmse_seconds,
        ):
            if not math.isfinite(value) or value < 0:
                raise AdvancedPaceModelError("Invalid champion selection metric.")

    champion = training.validation_ranking()[0]

    return AdvancedPaceSelection(
        champion_kind=champion.kind,
        configuration_fingerprint=(champion.model.config.fingerprint),
        validation_partition_fingerprint=(champion.validation.partition_fingerprint),
        validation_macro_mae_seconds=(champion.validation.macro_mae_seconds),
        validation_macro_rmse_seconds=(champion.validation.macro_rmse_seconds),
        candidate_count=training.candidate_count,
    )


@dataclass(frozen=True, slots=True)
class AdvancedPaceBaselineComparison:
    baseline_kind: AdvancedPaceModelKind

    champion_macro_mae_seconds: float

    baseline_macro_mae_seconds: float

    absolute_improvement_seconds: float

    relative_improvement_percent: float | None

    champion_outperforms_baseline: bool

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = asdict(self)

        payload["baseline_kind"] = self.baseline_kind.value

        return payload


def compare_baseline(
    *,
    baseline_kind: AdvancedPaceModelKind,
    champion_mae: float,
    baseline_mae: float,
) -> AdvancedPaceBaselineComparison:
    if baseline_kind not in (
        AdvancedPaceModelKind.LAST_LAP,
        AdvancedPaceModelKind.ROLLING_MEDIAN,
    ):
        raise AdvancedPaceModelError("Invalid reference baseline.")

    for value in (champion_mae, baseline_mae):
        if not math.isfinite(value) or value < 0:
            raise AdvancedPaceModelError("Invalid baseline comparison metric.")

    improvement = baseline_mae - champion_mae

    relative = 100.0 * improvement / baseline_mae if baseline_mae > 0 else None

    if relative is not None and not math.isfinite(relative):
        raise AdvancedPaceModelError("Baseline improvement calculation overflow.")

    return AdvancedPaceBaselineComparison(
        baseline_kind=baseline_kind,
        champion_macro_mae_seconds=champion_mae,
        baseline_macro_mae_seconds=baseline_mae,
        absolute_improvement_seconds=improvement,
        relative_improvement_percent=relative,
        champion_outperforms_baseline=(champion_mae < baseline_mae),
    )
