from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
)
from f1_rsai.data.race_context_split import (
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_metrics import (
    evaluate_advanced_pace_partition,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceImportanceConfig:
    repeats: int = 5
    random_state: int = 42

    def __post_init__(self) -> None:
        if type(self.repeats) is not int or not 1 <= self.repeats <= 100:
            raise AdvancedPaceModelError("Importance repeats must be between 1 and 100.")

        if type(self.random_state) is not int or not 0 <= self.random_state <= 2**32 - 1:
            raise AdvancedPaceModelError("Invalid importance random state.")


@dataclass(frozen=True, slots=True)
class AdvancedPaceFeatureImportance:
    feature_name: str

    mean_importance_seconds: float
    standard_deviation_seconds: float

    minimum_importance_seconds: float
    maximum_importance_seconds: float

    repeat_importances_seconds: tuple[float, ...]

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvancedPaceImportanceResult:
    configuration_fingerprint: str
    partition_fingerprint: str

    baseline_macro_mae_seconds: float

    repeats: int
    random_state: int

    features: tuple[AdvancedPaceFeatureImportance, ...]

    @property
    def feature_count(self) -> int:
        return len(self.features)

    @property
    def permutation_count(self) -> int:
        return self.feature_count * self.repeats

    def ranking(
        self,
    ) -> tuple[AdvancedPaceFeatureImportance, ...]:
        return tuple(
            sorted(
                self.features,
                key=lambda feature: (
                    -feature.mean_importance_seconds,
                    feature.feature_name,
                ),
            )
        )

    def payload(self) -> dict[str, object]:
        return {
            "configuration_fingerprint": (self.configuration_fingerprint),
            "partition_fingerprint": (self.partition_fingerprint),
            "baseline_macro_mae_seconds": (self.baseline_macro_mae_seconds),
            "repeats": self.repeats,
            "random_state": self.random_state,
            "feature_count": self.feature_count,
            "permutation_count": self.permutation_count,
            "metric": "macro_mae_seconds",
            "permutation_scope": "within_race",
            "features": [feature.payload() for feature in self.ranking()],
        }


class AdvancedPacePermutationImportance:
    def __init__(
        self,
        config: AdvancedPaceImportanceConfig | None = None,
    ) -> None:
        self.config = AdvancedPaceImportanceConfig() if config is None else config

    def evaluate(
        self,
        model: AdvancedPaceModel,
        partition: RaceContextPartition,
    ) -> AdvancedPaceImportanceResult:
        if partition.name != "validation":
            raise AdvancedPaceModelError("Feature importance requires validation data.")

        summary = model.fit_summary

        if summary.source_dataset_fingerprint != partition.dataset.source_dataset_fingerprint:
            raise AdvancedPaceModelError("Importance source dataset mismatch.")

        if summary.training_partition_fingerprint == partition.fingerprint:
            raise AdvancedPaceModelError("Importance partition matches training.")

        matrix = partition.matrix()

        features = matrix.features

        baseline = evaluate_advanced_pace_partition(
            partition,
            model.predict(features),
        ).macro_mae_seconds

        seasons = matrix.identities["season"].to_numpy()

        rounds = matrix.identities["round_number"].to_numpy()

        groups = tuple(
            np.flatnonzero((seasons == season) & (rounds == round_number))
            for season, round_number in partition.race_keys
        )

        if sum(len(group) for group in groups) != partition.row_count:
            raise AdvancedPaceModelError("Importance race inventory mismatch.")

        rng = np.random.default_rng(self.config.random_state)

        results: list[AdvancedPaceFeatureImportance] = []

        for name in RACE_CONTEXT_FEATURE_NAMES:
            original = np.asarray(
                features[name].to_numpy(),
                dtype=np.float64,
            )

            scores: list[float] = []

            for _ in range(self.config.repeats):
                shuffled = original.copy()

                for group in groups:
                    shuffled[group] = original[rng.permutation(group)]

                modified = features.copy(deep=True)

                modified[name] = shuffled

                predictions = model.predict(modified)

                evaluation = evaluate_advanced_pace_partition(
                    partition,
                    predictions,
                )

                importance = evaluation.macro_mae_seconds - baseline

                if not np.isfinite(importance):
                    raise AdvancedPaceModelError("Nonfinite permutation importance.")

                scores.append(importance)

            values = np.asarray(
                scores,
                dtype=np.float64,
            )

            result = AdvancedPaceFeatureImportance(
                feature_name=name,
                mean_importance_seconds=float(np.mean(values)),
                standard_deviation_seconds=float(np.std(values)),
                minimum_importance_seconds=float(np.min(values)),
                maximum_importance_seconds=float(np.max(values)),
                repeat_importances_seconds=tuple(scores),
            )

            for value in result.payload().values():
                if isinstance(value, float) and not np.isfinite(value):
                    raise AdvancedPaceModelError("Importance aggregation overflow.")

            results.append(result)

        return AdvancedPaceImportanceResult(
            configuration_fingerprint=(model.config.fingerprint),
            partition_fingerprint=(partition.fingerprint),
            baseline_macro_mae_seconds=baseline,
            repeats=self.config.repeats,
            random_state=self.config.random_state,
            features=tuple(results),
        )
