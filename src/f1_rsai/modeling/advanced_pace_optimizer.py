from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from f1_rsai.data.race_context_split import (
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_metrics import (
    evaluate_advanced_pace_partition,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)
from f1_rsai.modeling.advanced_pace_search import (
    LEARNED_MODEL_KINDS,
    AdvancedPaceFoldScore,
    AdvancedPaceSearchConfig,
    AdvancedPaceSearchScore,
    build_default_search_space,
    validate_search_budget,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceOptimizationFold:
    train: RaceContextPartition
    validation: RaceContextPartition

    def __post_init__(self) -> None:
        if self.train.name != "train":
            raise AdvancedPaceModelError("Invalid fold training partition.")

        if self.validation.name != "validation":
            raise AdvancedPaceModelError("Invalid fold validation partition.")

        if not self.train.race_keys or not self.validation.race_keys:
            raise AdvancedPaceModelError("Cross-validation partitions cannot be empty.")

        if set(self.train.race_keys).intersection(self.validation.race_keys):
            raise AdvancedPaceModelError("Cross-validation race overlap.")

        if max(self.train.race_keys) >= min(self.validation.race_keys):
            raise AdvancedPaceModelError("Cross-validation chronology violation.")

        if (
            self.train.dataset.source_dataset_fingerprint
            != self.validation.dataset.source_dataset_fingerprint
        ):
            raise AdvancedPaceModelError("Cross-validation source mismatch.")


@dataclass(frozen=True, slots=True)
class AdvancedPaceOptimizationResult:
    search_config: AdvancedPaceSearchConfig
    training_partition_fingerprint: str
    scores: tuple[AdvancedPaceSearchScore, ...]
    completed_fits: int

    @property
    def candidate_count(self) -> int:
        return len(self.scores)

    def ranking(
        self,
    ) -> tuple[AdvancedPaceSearchScore, ...]:
        return tuple(
            sorted(
                self.scores,
                key=lambda score: score.ranking_key,
            )
        )

    def best_for_kind(
        self,
        kind: AdvancedPaceModelKind,
    ) -> AdvancedPaceSearchScore:
        matching = tuple(score for score in self.ranking() if score.configuration.kind is kind)

        if not matching:
            raise AdvancedPaceModelError(f"No optimized candidate for {kind.value}.")

        return matching[0]

    def selected_configurations(
        self,
    ) -> tuple[AdvancedPaceModelConfig, ...]:
        available = {score.configuration.kind for score in self.scores}

        return tuple(
            self.best_for_kind(kind).configuration
            for kind in LEARNED_MODEL_KINDS
            if kind in available
        )

    def payload(self) -> dict[str, object]:
        return {
            "search_config": self.search_config.payload(),
            "search_config_fingerprint": (self.search_config.fingerprint),
            "training_partition_fingerprint": (self.training_partition_fingerprint),
            "candidate_count": self.candidate_count,
            "completed_fits": self.completed_fits,
            "selection_metric": "mean_macro_mae_seconds",
            "secondary_metric": "mean_macro_rmse_seconds",
            "selected_configurations": [
                config.payload() for config in self.selected_configurations()
            ],
            "scores": [score.payload() for score in self.ranking()],
        }


class AdvancedPaceOptimizer:
    """Optimize learned models using training-only race folds."""

    def __init__(
        self,
        config: AdvancedPaceSearchConfig | None = None,
    ) -> None:
        self.config = AdvancedPaceSearchConfig() if config is None else config

    def _validate_folds(
        self,
        training: RaceContextPartition,
        folds: tuple[AdvancedPaceOptimizationFold, ...],
    ) -> None:
        if training.name != "train":
            raise AdvancedPaceModelError("Optimization requires a training partition.")

        allowed_races = set(training.race_keys)

        source_fingerprint = training.dataset.source_dataset_fingerprint

        allowed_rows = {row.feature_row.row_key: row for row in training.dataset.rows}

        seen_validation_races: set[tuple[int, int]] = set()

        for fold in folds:
            for partition in (
                fold.train,
                fold.validation,
            ):
                if not set(partition.race_keys).issubset(allowed_races):
                    raise AdvancedPaceModelError("Fold contains races outside training.")

                if partition.dataset.source_dataset_fingerprint != source_fingerprint:
                    raise AdvancedPaceModelError("Fold source fingerprint mismatch.")

                expected_rows = {
                    key: row
                    for key, row in allowed_rows.items()
                    if (
                        row.feature_row.session.race.season,
                        row.feature_row.session.race.round_number,
                    )
                    in partition.race_keys
                }

                actual_rows = {row.feature_row.row_key: row for row in partition.dataset.rows}

                if actual_rows != expected_rows:
                    raise AdvancedPaceModelError("Fold row inventory differs from training.")

            validation_races = set(fold.validation.race_keys)

            if seen_validation_races.intersection(validation_races):
                raise AdvancedPaceModelError("Repeated cross-validation races.")

            seen_validation_races.update(validation_races)

        for previous, current in pairwise(folds):
            if max(previous.validation.race_keys) >= min(current.validation.race_keys):
                raise AdvancedPaceModelError("Cross-validation folds are out of order.")

            if not set(previous.train.race_keys).issubset(current.train.race_keys):
                raise AdvancedPaceModelError("Training windows must expand.")

            if not set(previous.validation.race_keys).issubset(current.train.race_keys):
                raise AdvancedPaceModelError(
                    "Later training windows must include " "earlier validation races."
                )

    def optimize(
        self,
        training: RaceContextPartition,
        folds: tuple[AdvancedPaceOptimizationFold, ...],
        *,
        candidates: tuple[AdvancedPaceModelConfig, ...] | None = None,
    ) -> AdvancedPaceOptimizationResult:
        self._validate_folds(training, folds)

        inventory = build_default_search_space(self.config) if candidates is None else candidates

        if not inventory:
            raise AdvancedPaceModelError("Search candidate inventory is empty.")

        fingerprints = [candidate.fingerprint for candidate in inventory]

        if len(fingerprints) != len(set(fingerprints)):
            raise AdvancedPaceModelError("Duplicate search configurations.")

        for candidate in inventory:
            if candidate.kind not in LEARNED_MODEL_KINDS:
                raise AdvancedPaceModelError("Only learned models can be optimized.")

        for kind in LEARNED_MODEL_KINDS:
            count = sum(candidate.kind is kind for candidate in inventory)

            if count > self.config.maximum_candidates_per_model:
                raise AdvancedPaceModelError(f"Candidate budget exceeded for {kind.value}.")

        selected_folds = folds[-self.config.maximum_folds :]

        required_fits = validate_search_budget(
            candidate_count=len(inventory),
            fold_count=len(selected_folds),
            config=self.config,
        )

        scores: list[AdvancedPaceSearchScore] = []

        completed_fits = 0

        for candidate in inventory:
            fold_scores: list[AdvancedPaceFoldScore] = []

            for fold_number, fold in enumerate(
                selected_folds,
                start=1,
            ):
                model = AdvancedPaceModel(candidate)

                model.fit(fold.train)

                predictions = model.predict_partition(fold.validation)

                evaluation = evaluate_advanced_pace_partition(
                    fold.validation,
                    predictions,
                )

                fold_scores.append(
                    AdvancedPaceFoldScore(
                        fold_number=fold_number,
                        training_partition_fingerprint=(fold.train.fingerprint),
                        validation_partition_fingerprint=(fold.validation.fingerprint),
                        training_races=fold.train.race_count,
                        validation_races=fold.validation.race_count,
                        training_rows=fold.train.row_count,
                        validation_rows=fold.validation.row_count,
                        macro_mae_seconds=(evaluation.macro_mae_seconds),
                        macro_rmse_seconds=(evaluation.macro_rmse_seconds),
                    )
                )

                completed_fits += 1

            scores.append(
                AdvancedPaceSearchScore(
                    configuration=candidate,
                    folds=tuple(fold_scores),
                )
            )

        if completed_fits != required_fits:
            raise AdvancedPaceModelError("Search fit inventory mismatch.")

        return AdvancedPaceOptimizationResult(
            search_config=self.config,
            training_partition_fingerprint=training.fingerprint,
            scores=tuple(scores),
            completed_fits=completed_fits,
        )
