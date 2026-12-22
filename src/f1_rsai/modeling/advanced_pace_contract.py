from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum

ADVANCED_PACE_MODEL_VERSION = "1.0.0"


class AdvancedPaceModelError(ValueError):
    """Advanced pace modeling contract violation."""


class AdvancedPaceModelKind(StrEnum):
    LAST_LAP = "last_lap"
    ROLLING_MEDIAN = "rolling_median"
    RIDGE = "ridge"
    RANDOM_FOREST = "random_forest"
    EXTRA_TREES = "extra_trees"
    HIST_GRADIENT_BOOSTING = "hist_gradient_boosting"


def _positive_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise AdvancedPaceModelError(f"{name} must be a positive integer.")


def _positive_float(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise AdvancedPaceModelError(f"{name} must be finite and positive.")


@dataclass(frozen=True, slots=True)
class AdvancedPaceModelConfig:
    kind: AdvancedPaceModelKind

    random_state: int = 42
    ridge_alpha: float = 10.0

    n_estimators: int = 200
    max_depth: int | None = 12
    min_samples_leaf: int = 5

    learning_rate: float = 0.05
    max_iter: int = 200
    max_leaf_nodes: int = 31
    l2_regularization: float = 1.0

    race_balanced_weights: bool = True
    minimum_training_rows: int = 20

    def __post_init__(self) -> None:
        if not isinstance(self.kind, AdvancedPaceModelKind):
            raise AdvancedPaceModelError("Invalid advanced model kind.")

        if type(self.random_state) is not int or not 0 <= self.random_state < 2**32:
            raise AdvancedPaceModelError("Invalid random state.")

        _positive_float(self.ridge_alpha, "ridge_alpha")
        _positive_integer(self.n_estimators, "n_estimators")

        if self.max_depth is not None:
            _positive_integer(self.max_depth, "max_depth")

        _positive_integer(
            self.min_samples_leaf,
            "min_samples_leaf",
        )

        _positive_float(
            self.learning_rate,
            "learning_rate",
        )

        _positive_integer(self.max_iter, "max_iter")

        _positive_integer(
            self.max_leaf_nodes,
            "max_leaf_nodes",
        )

        if self.max_leaf_nodes < 2:
            raise AdvancedPaceModelError("max_leaf_nodes must be at least two.")

        if (
            isinstance(self.l2_regularization, bool)
            or not isinstance(
                self.l2_regularization,
                (int, float),
            )
            or not math.isfinite(self.l2_regularization)
            or self.l2_regularization < 0
        ):
            raise AdvancedPaceModelError("Invalid L2 regularization.")

        if type(self.race_balanced_weights) is not bool:
            raise AdvancedPaceModelError("race_balanced_weights must be Boolean.")

        _positive_integer(
            self.minimum_training_rows,
            "minimum_training_rows",
        )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = asdict(self)

        payload["kind"] = self.kind.value
        payload["model_version"] = ADVANCED_PACE_MODEL_VERSION

        return payload

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.payload(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()


def default_advanced_model_configs() -> tuple[AdvancedPaceModelConfig, ...]:
    return tuple(AdvancedPaceModelConfig(kind=kind) for kind in AdvancedPaceModelKind)
