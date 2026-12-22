from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplit,
    RaceContextCrossValidationConfig,
    RaceContextExpandingWindowSplitter,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_optimizer import (
    AdvancedPaceOptimizationFold,
    AdvancedPaceOptimizationResult,
    AdvancedPaceOptimizer,
)
from f1_rsai.modeling.advanced_pace_search import (
    AdvancedPaceSearchConfig,
)
from f1_rsai.modeling.advanced_pace_training import (
    AdvancedPaceTrainer,
    AdvancedPaceTrainingResult,
)

ADVANCED_PACE_TUNING_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class AdvancedPaceTuningConfig:
    search: AdvancedPaceSearchConfig = field(default_factory=AdvancedPaceSearchConfig)

    cross_validation: RaceContextCrossValidationConfig = field(
        default_factory=RaceContextCrossValidationConfig
    )

    include_baselines: bool = True

    def __post_init__(self) -> None:
        if not isinstance(
            self.search,
            AdvancedPaceSearchConfig,
        ):
            raise AdvancedPaceModelError("Invalid search configuration.")

        if not isinstance(
            self.cross_validation,
            RaceContextCrossValidationConfig,
        ):
            raise AdvancedPaceModelError("Invalid cross-validation configuration.")

        if type(self.include_baselines) is not bool:
            raise AdvancedPaceModelError("include_baselines must be Boolean.")

    def payload(self) -> dict[str, object]:
        return {
            "tuning_version": ADVANCED_PACE_TUNING_VERSION,
            "search": self.search.payload(),
            "cross_validation": {
                "minimum_train_races": (self.cross_validation.minimum_train_races),
                "validation_races": (self.cross_validation.validation_races),
                "step_races": (self.cross_validation.step_races),
            },
            "include_baselines": self.include_baselines,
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


@dataclass(frozen=True, slots=True)
class AdvancedPaceTuningResult:
    config: AdvancedPaceTuningConfig

    optimization: AdvancedPaceOptimizationResult

    training: AdvancedPaceTrainingResult

    available_fold_numbers: tuple[int, ...]

    selected_fold_numbers: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.available_fold_numbers:
            raise AdvancedPaceModelError("No available cross-validation folds.")

        if not self.selected_fold_numbers:
            raise AdvancedPaceModelError("No selected cross-validation folds.")

        if (
            self.selected_fold_numbers
            != self.available_fold_numbers[-self.config.search.maximum_folds :]
        ):
            raise AdvancedPaceModelError("Selected fold inventory mismatch.")

        expected_fits = self.optimization.candidate_count * len(self.selected_fold_numbers)

        if self.optimization.completed_fits != expected_fits:
            raise AdvancedPaceModelError("Completed optimization fit count mismatch.")

        expected_configurations = {
            config.kind: config.fingerprint
            for config in (self.optimization.selected_configurations())
        }

        if self.config.include_baselines:
            for kind in (
                AdvancedPaceModelKind.LAST_LAP,
                AdvancedPaceModelKind.ROLLING_MEDIAN,
            ):
                config = AdvancedPaceModelConfig(kind=kind)

                expected_configurations[kind] = config.fingerprint

        actual_configurations = {
            candidate.kind: (candidate.model.config.fingerprint)
            for candidate in self.training.candidates
        }

        if actual_configurations != expected_configurations:
            raise AdvancedPaceModelError("Refitted model configuration mismatch.")

        for candidate in self.training.candidates:
            if (
                candidate.model.fit_summary.training_partition_fingerprint
                != self.optimization.training_partition_fingerprint
            ):
                raise AdvancedPaceModelError("Refitted model training provenance mismatch.")

    @property
    def available_fold_count(self) -> int:
        return len(self.available_fold_numbers)

    @property
    def selected_fold_count(self) -> int:
        return len(self.selected_fold_numbers)

    @property
    def optimization_fit_count(self) -> int:
        return self.optimization.completed_fits

    @property
    def refitted_model_count(self) -> int:
        return self.training.candidate_count

    @property
    def learned_refit_count(self) -> int:
        return sum(not candidate.model.is_baseline for candidate in self.training.candidates)

    @property
    def total_learned_fit_count(self) -> int:
        return self.optimization_fit_count + self.learned_refit_count

    def payload(self) -> dict[str, object]:
        return {
            "tuning_version": ADVANCED_PACE_TUNING_VERSION,
            "configuration": self.config.payload(),
            "configuration_fingerprint": (self.config.fingerprint),
            "available_fold_count": (self.available_fold_count),
            "selected_fold_count": (self.selected_fold_count),
            "available_fold_numbers": list(self.available_fold_numbers),
            "selected_fold_numbers": list(self.selected_fold_numbers),
            "optimization_fit_count": (self.optimization_fit_count),
            "refitted_model_count": (self.refitted_model_count),
            "learned_refit_count": (self.learned_refit_count),
            "total_learned_fit_count": (self.total_learned_fit_count),
            "test_evaluated": False,
            "optimization": self.optimization.payload(),
            "training": self.training.payload(),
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


class AdvancedPaceTuner:
    """Optimize on training folds and refit selected configurations."""

    def __init__(
        self,
        config: AdvancedPaceTuningConfig | None = None,
    ) -> None:
        self.config = AdvancedPaceTuningConfig() if config is None else config

    def fit(
        self,
        split: RaceContextChronologicalSplit,
        *,
        candidates: tuple[AdvancedPaceModelConfig, ...] | None = None,
    ) -> AdvancedPaceTuningResult:
        splitter = RaceContextExpandingWindowSplitter(self.config.cross_validation)

        source_folds = splitter.split(split)

        available_numbers = tuple(fold.fold_number for fold in source_folds)

        selected_numbers = available_numbers[-self.config.search.maximum_folds :]

        folds = tuple(
            AdvancedPaceOptimizationFold(
                train=fold.train,
                validation=fold.validation,
            )
            for fold in source_folds
        )

        optimizer = AdvancedPaceOptimizer(self.config.search)

        optimization = optimizer.optimize(
            split.train,
            folds,
            candidates=candidates,
        )

        configurations = list(optimization.selected_configurations())

        if self.config.include_baselines:
            configurations.extend(
                AdvancedPaceModelConfig(kind=kind)
                for kind in (
                    AdvancedPaceModelKind.LAST_LAP,
                    AdvancedPaceModelKind.ROLLING_MEDIAN,
                )
            )

        trainer = AdvancedPaceTrainer(tuple(configurations))

        training = trainer.fit(split)

        return AdvancedPaceTuningResult(
            config=self.config,
            optimization=optimization,
            training=training,
            available_fold_numbers=available_numbers,
            selected_fold_numbers=selected_numbers,
        )
