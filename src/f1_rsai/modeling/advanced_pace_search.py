from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from itertools import product

from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)

ADVANCED_PACE_SEARCH_VERSION = "1.0.0"

LEARNED_MODEL_KINDS = (
    AdvancedPaceModelKind.RIDGE,
    AdvancedPaceModelKind.RANDOM_FOREST,
    AdvancedPaceModelKind.EXTRA_TREES,
    AdvancedPaceModelKind.HIST_GRADIENT_BOOSTING,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceSearchConfig:
    maximum_candidates_per_model: int = 12
    maximum_folds: int = 5
    minimum_folds: int = 2
    maximum_total_fits: int = 300

    def __post_init__(self) -> None:
        for name in (
            "maximum_candidates_per_model",
            "maximum_folds",
            "minimum_folds",
            "maximum_total_fits",
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 1:
                raise AdvancedPaceModelError(f"{name} must be a positive integer.")

        if self.minimum_folds < 2:
            raise AdvancedPaceModelError("At least two cross-validation folds are required.")

        if self.minimum_folds > self.maximum_folds:
            raise AdvancedPaceModelError("Minimum folds cannot exceed maximum folds.")

    def payload(self) -> dict[str, object]:
        return {
            "search_version": ADVANCED_PACE_SEARCH_VERSION,
            "maximum_candidates_per_model": (self.maximum_candidates_per_model),
            "maximum_folds": self.maximum_folds,
            "minimum_folds": self.minimum_folds,
            "maximum_total_fits": self.maximum_total_fits,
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


def _evenly_spaced_indices(
    total: int,
    maximum: int,
) -> tuple[int, ...]:
    if total <= maximum:
        return tuple(range(total))

    if maximum == 1:
        return (0,)

    return tuple(index * (total - 1) // (maximum - 1) for index in range(maximum))


def limit_model_candidates(
    candidates: tuple[AdvancedPaceModelConfig, ...],
    maximum: int,
) -> tuple[AdvancedPaceModelConfig, ...]:
    if type(maximum) is not int or maximum < 1:
        raise AdvancedPaceModelError("Candidate limit must be a positive integer.")

    if not candidates:
        raise AdvancedPaceModelError("Search candidate inventory is empty.")

    fingerprints = [candidate.fingerprint for candidate in candidates]

    if len(fingerprints) != len(set(fingerprints)):
        raise AdvancedPaceModelError("Duplicate search configurations.")

    indices = _evenly_spaced_indices(
        len(candidates),
        maximum,
    )

    return tuple(candidates[index] for index in indices)


def default_search_candidates(
    base: AdvancedPaceModelConfig,
) -> tuple[AdvancedPaceModelConfig, ...]:
    kind = base.kind

    if kind is AdvancedPaceModelKind.RIDGE:
        return tuple(
            replace(base, ridge_alpha=alpha)
            for alpha in (
                0.01,
                0.1,
                1.0,
                10.0,
                100.0,
                1000.0,
            )
        )

    if kind in (
        AdvancedPaceModelKind.RANDOM_FOREST,
        AdvancedPaceModelKind.EXTRA_TREES,
    ):
        return tuple(
            replace(
                base,
                n_estimators=estimators,
                max_depth=depth,
                min_samples_leaf=leaf,
            )
            for estimators, depth, leaf in product(
                (100, 200, 400),
                (6, 12, None),
                (2, 5, 10),
            )
        )

    if kind is AdvancedPaceModelKind.HIST_GRADIENT_BOOSTING:
        return tuple(
            replace(
                base,
                learning_rate=rate,
                max_iter=iterations,
                max_leaf_nodes=leaves,
                l2_regularization=regularization,
            )
            for rate, iterations, leaves, regularization in product(
                (0.03, 0.05, 0.1),
                (100, 200),
                (15, 31),
                (0.0, 1.0, 10.0),
            )
        )

    raise AdvancedPaceModelError(f"Hyperparameter search is unsupported for {kind.value}.")


def build_default_search_space(
    config: AdvancedPaceSearchConfig,
) -> tuple[AdvancedPaceModelConfig, ...]:
    candidates: list[AdvancedPaceModelConfig] = []

    for kind in LEARNED_MODEL_KINDS:
        base = AdvancedPaceModelConfig(kind=kind)

        inventory = default_search_candidates(base)

        candidates.extend(
            limit_model_candidates(
                inventory,
                config.maximum_candidates_per_model,
            )
        )

    return tuple(candidates)


def validate_search_budget(
    *,
    candidate_count: int,
    fold_count: int,
    config: AdvancedPaceSearchConfig,
) -> int:
    if type(candidate_count) is not int or candidate_count < 1:
        raise AdvancedPaceModelError("Search requires at least one candidate.")

    if (
        type(fold_count) is not int
        or not config.minimum_folds <= fold_count <= config.maximum_folds
    ):
        raise AdvancedPaceModelError("Invalid cross-validation fold count.")

    required_fits = candidate_count * fold_count

    if required_fits > config.maximum_total_fits:
        raise AdvancedPaceModelError(
            f"Search budget exceeded: requires "
            f"{required_fits} fits, permits "
            f"{config.maximum_total_fits}."
        )

    return required_fits


@dataclass(frozen=True, slots=True)
class AdvancedPaceFoldScore:
    fold_number: int
    training_partition_fingerprint: str
    validation_partition_fingerprint: str
    training_races: int
    validation_races: int
    training_rows: int
    validation_rows: int
    macro_mae_seconds: float
    macro_rmse_seconds: float

    def __post_init__(self) -> None:
        for name in (
            "fold_number",
            "training_races",
            "validation_races",
            "training_rows",
            "validation_rows",
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 1:
                raise AdvancedPaceModelError(f"Invalid fold value: {name}.")

        for value in (
            self.macro_mae_seconds,
            self.macro_rmse_seconds,
        ):
            if not math.isfinite(value) or value < 0:
                raise AdvancedPaceModelError("Invalid cross-validation score.")

    def payload(self) -> dict[str, object]:
        return {
            "fold_number": self.fold_number,
            "training_partition_fingerprint": (self.training_partition_fingerprint),
            "validation_partition_fingerprint": (self.validation_partition_fingerprint),
            "training_races": self.training_races,
            "validation_races": self.validation_races,
            "training_rows": self.training_rows,
            "validation_rows": self.validation_rows,
            "macro_mae_seconds": self.macro_mae_seconds,
            "macro_rmse_seconds": self.macro_rmse_seconds,
        }


@dataclass(frozen=True, slots=True)
class AdvancedPaceSearchScore:
    configuration: AdvancedPaceModelConfig
    folds: tuple[AdvancedPaceFoldScore, ...]

    def __post_init__(self) -> None:
        if not self.folds:
            raise AdvancedPaceModelError("Candidate has no cross-validation scores.")

        numbers = tuple(fold.fold_number for fold in self.folds)

        if numbers != tuple(sorted(set(numbers))):
            raise AdvancedPaceModelError("Invalid fold ordering.")

    @property
    def mean_macro_mae_seconds(self) -> float:
        total_races = sum(fold.validation_races for fold in self.folds)

        return (
            math.fsum(fold.macro_mae_seconds * fold.validation_races for fold in self.folds)
            / total_races
        )

    @property
    def mean_macro_rmse_seconds(self) -> float:
        total_races = sum(fold.validation_races for fold in self.folds)

        return (
            math.fsum(fold.macro_rmse_seconds * fold.validation_races for fold in self.folds)
            / total_races
        )

    @property
    def ranking_key(self) -> tuple[float, float, str]:
        return (
            self.mean_macro_mae_seconds,
            self.mean_macro_rmse_seconds,
            self.configuration.fingerprint,
        )

    def payload(self) -> dict[str, object]:
        return {
            "configuration": self.configuration.payload(),
            "configuration_fingerprint": (self.configuration.fingerprint),
            "fold_count": len(self.folds),
            "mean_macro_mae_seconds": (self.mean_macro_mae_seconds),
            "mean_macro_rmse_seconds": (self.mean_macro_rmse_seconds),
            "folds": [fold.payload() for fold in self.folds],
        }
