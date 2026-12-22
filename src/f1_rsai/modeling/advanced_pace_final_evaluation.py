from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplit,
)
from f1_rsai.modeling.advanced_pace_interval_metrics import (
    AdvancedPaceIntervalEvaluation,
    evaluate_interval_partition,
)
from f1_rsai.modeling.advanced_pace_metrics import (
    AdvancedPaceEvaluation,
    evaluate_advanced_pace_partition,
)
from f1_rsai.modeling.advanced_pace_season_metrics import (
    AdvancedPaceSeasonEvaluation,
    evaluate_seasons,
)
from f1_rsai.modeling.advanced_pace_selection import (
    AdvancedPaceBaselineComparison,
    AdvancedPaceSelection,
    compare_baseline,
    select_validation_champion,
)
from f1_rsai.modeling.advanced_pace_tuning import (
    AdvancedPaceTuner,
    AdvancedPaceTuningConfig,
    AdvancedPaceTuningResult,
)
from f1_rsai.modeling.advanced_pace_uncertainty import (
    AdvancedPaceCalibrator,
)
from f1_rsai.modeling.advanced_pace_uncertainty_contract import (
    AdvancedPaceCalibrationSummary,
    AdvancedPaceUncertaintyConfig,
)

FINAL_EVALUATION_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class AdvancedPaceFinalEvaluationConfig:
    tuning: AdvancedPaceTuningConfig = field(default_factory=AdvancedPaceTuningConfig)

    uncertainty: AdvancedPaceUncertaintyConfig = field(
        default_factory=AdvancedPaceUncertaintyConfig
    )

    def __post_init__(self) -> None:
        if not self.tuning.include_baselines:
            raise AdvancedPaceModelError("Final evaluation requires reference baselines.")

    def payload(self) -> dict[str, object]:
        return {
            "version": FINAL_EVALUATION_VERSION,
            "tuning": self.tuning.payload(),
            "uncertainty": self.uncertainty.payload(),
        }


@dataclass(frozen=True, slots=True)
class AdvancedPaceFinalCandidate:
    kind: AdvancedPaceModelKind

    configuration_fingerprint: str

    calibration: AdvancedPaceCalibrationSummary

    point: AdvancedPaceEvaluation

    intervals: AdvancedPaceIntervalEvaluation

    seasons: tuple[AdvancedPaceSeasonEvaluation, ...]

    def payload(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "configuration_fingerprint": (self.configuration_fingerprint),
            "calibration": self.calibration.payload(),
            "point": self.point.payload(),
            "intervals": self.intervals.payload(),
            "seasons": [season.payload() for season in self.seasons],
        }


@dataclass(frozen=True, slots=True)
class AdvancedPaceFinalEvaluationResult:
    configuration: AdvancedPaceFinalEvaluationConfig

    split_fingerprint: str

    tuning: AdvancedPaceTuningResult

    selection: AdvancedPaceSelection

    candidates: tuple[AdvancedPaceFinalCandidate, ...]

    baseline_comparisons: tuple[AdvancedPaceBaselineComparison, ...]

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def champion(self) -> AdvancedPaceFinalCandidate:
        return self.candidate(self.selection.champion_kind)

    def candidate(
        self,
        kind: AdvancedPaceModelKind,
    ) -> AdvancedPaceFinalCandidate:
        for candidate in self.candidates:
            if candidate.kind is kind:
                return candidate

        raise AdvancedPaceModelError(f"No final evaluation for {kind.value}.")

    def payload(self) -> dict[str, object]:
        return {
            "version": FINAL_EVALUATION_VERSION,
            "configuration": self.configuration.payload(),
            "split_fingerprint": self.split_fingerprint,
            "tuning_fingerprint": self.tuning.fingerprint,
            "selection": self.selection.payload(),
            "candidate_count": self.candidate_count,
            "test_evaluated": True,
            "test_used_for_selection": False,
            "independent_calibration_partition": True,
            "candidates": [candidate.payload() for candidate in self.candidates],
            "baseline_comparisons": [
                comparison.payload() for comparison in self.baseline_comparisons
            ],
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


class AdvancedPaceFinalEvaluator:
    """Evaluate a validation-selected champion and fixed baselines."""

    def __init__(
        self,
        config: AdvancedPaceFinalEvaluationConfig | None = None,
    ) -> None:
        self.config = AdvancedPaceFinalEvaluationConfig() if config is None else config

    def evaluate(
        self,
        split: AdvancedPaceEvaluationSplit,
        *,
        candidates: tuple[AdvancedPaceModelConfig, ...] | None = None,
    ) -> AdvancedPaceFinalEvaluationResult:
        development = split.development_split()

        tuning = AdvancedPaceTuner(self.config.tuning).fit(
            development,
            candidates=candidates,
        )

        selection = select_validation_champion(tuning.training)

        selected_kinds = tuple(
            dict.fromkeys(
                (
                    selection.champion_kind,
                    AdvancedPaceModelKind.LAST_LAP,
                    AdvancedPaceModelKind.ROLLING_MEDIAN,
                )
            )
        )

        calibrators: dict[
            AdvancedPaceModelKind,
            AdvancedPaceCalibrator,
        ] = {}

        # Complete every calibration before scoring any test race.
        for kind in selected_kinds:
            model = tuning.training.candidate(kind).model

            calibrators[kind] = AdvancedPaceCalibrator(self.config.uncertainty).fit(
                model,
                split.train,
                split.calibration,
            )

        results: list[AdvancedPaceFinalCandidate] = []

        for kind in selected_kinds:
            model = tuning.training.candidate(kind).model

            calibrator = calibrators[kind]

            intervals = calibrator.predict_partition(
                model,
                split.test,
            )

            point_evaluation = evaluate_advanced_pace_partition(
                split.test,
                intervals.point,
            )

            interval_evaluation = evaluate_interval_partition(
                split.test,
                intervals,
            )

            seasons = evaluate_seasons(
                split.test,
                intervals.point,
                intervals,
            )

            results.append(
                AdvancedPaceFinalCandidate(
                    kind=kind,
                    configuration_fingerprint=(model.config.fingerprint),
                    calibration=calibrator.summary,
                    point=point_evaluation,
                    intervals=interval_evaluation,
                    seasons=seasons,
                )
            )

        by_kind = {result.kind: result for result in results}

        champion = by_kind[selection.champion_kind]

        comparisons = tuple(
            compare_baseline(
                baseline_kind=kind,
                champion_mae=(champion.point.macro_mae_seconds),
                baseline_mae=(by_kind[kind].point.macro_mae_seconds),
            )
            for kind in (
                AdvancedPaceModelKind.LAST_LAP,
                AdvancedPaceModelKind.ROLLING_MEDIAN,
            )
        )

        return AdvancedPaceFinalEvaluationResult(
            configuration=self.config,
            split_fingerprint=split.fingerprint,
            tuning=tuning,
            selection=selection,
            candidates=tuple(results),
            baseline_comparisons=comparisons,
        )
