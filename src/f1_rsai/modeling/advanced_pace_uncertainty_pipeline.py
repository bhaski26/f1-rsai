from __future__ import annotations

from dataclasses import dataclass

from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplit,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_interval_metrics import (
    AdvancedPaceIntervalEvaluation,
    evaluate_interval_partition,
)
from f1_rsai.modeling.advanced_pace_training import (
    AdvancedPaceCandidateResult,
    AdvancedPaceTrainingResult,
)
from f1_rsai.modeling.advanced_pace_uncertainty import (
    AdvancedPaceCalibrator,
)
from f1_rsai.modeling.advanced_pace_uncertainty_contract import (
    AdvancedPaceUncertaintyConfig,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceUncertaintyCandidate:
    candidate: AdvancedPaceCandidateResult

    calibrator: AdvancedPaceCalibrator

    calibration_diagnostics: AdvancedPaceIntervalEvaluation

    @property
    def kind(self) -> AdvancedPaceModelKind:
        return self.candidate.kind

    def payload(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "calibration": (self.calibrator.summary.payload()),
            "calibration_diagnostics": (self.calibration_diagnostics.payload()),
            "independent_coverage_evaluation": False,
        }


@dataclass(frozen=True, slots=True)
class AdvancedPaceUncertaintyResult:
    split_fingerprint: str

    configuration: AdvancedPaceUncertaintyConfig

    candidates: tuple[AdvancedPaceUncertaintyCandidate, ...]

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    def candidate(
        self,
        kind: AdvancedPaceModelKind,
    ) -> AdvancedPaceUncertaintyCandidate:
        for candidate in self.candidates:
            if candidate.kind is kind:
                return candidate

        raise AdvancedPaceModelError(f"No calibrated candidate for {kind.value}.")

    def payload(self) -> dict[str, object]:
        return {
            "split_fingerprint": self.split_fingerprint,
            "configuration": self.configuration.payload(),
            "configuration_fingerprint": (self.configuration.fingerprint),
            "candidate_count": self.candidate_count,
            "test_evaluated": False,
            "independent_coverage_evaluation": False,
            "candidates": [candidate.payload() for candidate in self.candidates],
        }


class AdvancedPaceUncertaintyPipeline:
    """Calibrate fixed candidates without scoring the final test set."""

    def __init__(
        self,
        config: AdvancedPaceUncertaintyConfig | None = None,
    ) -> None:
        self.config = AdvancedPaceUncertaintyConfig() if config is None else config

    def fit(
        self,
        split: RaceContextChronologicalSplit,
        training: AdvancedPaceTrainingResult,
    ) -> AdvancedPaceUncertaintyResult:
        if training.split_fingerprint != split.fingerprint:
            raise AdvancedPaceModelError("Uncertainty split provenance mismatch.")

        if not training.candidates:
            raise AdvancedPaceModelError("No trained candidates available for calibration.")

        results: list[AdvancedPaceUncertaintyCandidate] = []

        for candidate in training.candidates:
            if candidate.validation.partition_fingerprint != split.validation.fingerprint:
                raise AdvancedPaceModelError("Candidate validation provenance mismatch.")

            calibrator = AdvancedPaceCalibrator(self.config).fit(
                candidate.model,
                split.train,
                split.validation,
            )

            intervals = calibrator.predict_partition(
                candidate.model,
                split.validation,
            )

            diagnostics = evaluate_interval_partition(
                split.validation,
                intervals,
            )

            results.append(
                AdvancedPaceUncertaintyCandidate(
                    candidate=candidate,
                    calibrator=calibrator,
                    calibration_diagnostics=diagnostics,
                )
            )

        return AdvancedPaceUncertaintyResult(
            split_fingerprint=split.fingerprint,
            configuration=self.config,
            candidates=tuple(results),
        )
