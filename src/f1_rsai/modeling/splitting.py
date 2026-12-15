from __future__ import annotations

import math
from dataclasses import dataclass

from f1_rsai.modeling.dataset import (
    ModelingDataset,
    ModelingDatasetError,
)


@dataclass(frozen=True, slots=True)
class ChronologicalSplitConfig:
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15

    def __post_init__(self) -> None:
        fractions = (
            self.train_fraction,
            self.validation_fraction,
            self.test_fraction,
        )

        if any(not math.isfinite(value) or not 0 < value < 1 for value in fractions):
            raise ValueError("Split fractions must be finite and between zero and one.")

        if not math.isclose(
            sum(fractions),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError("Split fractions must sum to one.")


@dataclass(frozen=True, slots=True)
class ChronologicalDatasetSplit:
    train: ModelingDataset
    validation: ModelingDataset
    test: ModelingDataset
    train_end_target_lap: int
    validation_end_target_lap: int


def _subset(
    dataset: ModelingDataset,
    indices: list[int],
) -> ModelingDataset:
    X = dataset.X[indices].copy()
    y = dataset.y[indices].copy()

    X.setflags(write=False)
    y.setflags(write=False)

    return ModelingDataset(
        X=X,
        y=y,
        identities=tuple(dataset.identities[index] for index in indices),
        feature_names=dataset.feature_names,
        feature_schema_version=dataset.feature_schema_version,
    )


class ChronologicalDatasetSplitter:
    """Split one race using shared chronological target-lap boundaries."""

    def __init__(
        self,
        config: ChronologicalSplitConfig | None = None,
    ) -> None:
        self.config = config or ChronologicalSplitConfig()

    def split(
        self,
        dataset: ModelingDataset,
    ) -> ChronologicalDatasetSplit:
        if dataset.sample_count == 0:
            raise ModelingDatasetError("Cannot split an empty dataset.")

        if dataset.X.shape != (
            dataset.sample_count,
            dataset.feature_count,
        ):
            raise ModelingDatasetError("Invalid predictor matrix dimensions.")

        if dataset.y.shape != (dataset.sample_count,):
            raise ModelingDatasetError("Invalid target array dimensions.")

        races = {(identity.season, identity.round) for identity in dataset.identities}

        if len(races) != 1:
            raise ModelingDatasetError(
                "Chronological splitting currently requires exactly one race."
            )

        target_laps = sorted({identity.target_lap_number for identity in dataset.identities})

        lap_count = len(target_laps)

        train_count = math.floor(lap_count * self.config.train_fraction)

        validation_count = math.floor(lap_count * self.config.validation_fraction)

        test_count = lap_count - train_count - validation_count

        if min(train_count, validation_count, test_count) < 1:
            raise ModelingDatasetError("Insufficient target laps for three non-empty partitions.")

        train_end = target_laps[train_count - 1]

        validation_end = target_laps[train_count + validation_count - 1]

        train_indices: list[int] = []
        validation_indices: list[int] = []
        test_indices: list[int] = []

        for index, identity in enumerate(dataset.identities):
            target_lap = identity.target_lap_number

            if target_lap <= train_end:
                train_indices.append(index)
            elif target_lap <= validation_end:
                validation_indices.append(index)
            else:
                test_indices.append(index)

        if not all((train_indices, validation_indices, test_indices)):
            raise ModelingDatasetError("Dataset partitions cannot be empty.")

        return ChronologicalDatasetSplit(
            train=_subset(dataset, train_indices),
            validation=_subset(dataset, validation_indices),
            test=_subset(dataset, test_indices),
            train_end_target_lap=train_end,
            validation_end_target_lap=validation_end,
        )
