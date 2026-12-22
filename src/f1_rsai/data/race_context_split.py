from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

from f1_rsai.data.race_context_contract import (
    RaceContextTrainingDataset,
    RaceContextTrainingRow,
)
from f1_rsai.data.race_context_matrix import (
    RaceContextTrainingMatrix,
    build_training_matrix,
)

RACE_SPLIT_SCHEMA_VERSION = 1

RaceKey = tuple[int, int]


class RaceContextSplitError(ValueError):
    """Raised when chronological race splitting is invalid."""


def _positive_integer(
    value: int,
    name: str,
) -> None:
    if type(value) is not int or value < 1:
        raise RaceContextSplitError(f"{name} must be a positive integer.")


def _fraction(
    value: float,
    name: str,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 < value < 1
    ):
        raise RaceContextSplitError(f"{name} must be between zero and one.")


def _row_race_key(
    row: RaceContextTrainingRow,
) -> RaceKey:
    race = row.feature_row.session.race

    return (
        race.season,
        race.round_number,
    )


def _dataset_fingerprint(
    dataset: RaceContextTrainingDataset,
) -> str:
    payload = json.dumps(
        dataset.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _group_rows(
    dataset: RaceContextTrainingDataset,
) -> dict[
    RaceKey,
    tuple[RaceContextTrainingRow, ...],
]:
    groups: dict[
        RaceKey,
        list[RaceContextTrainingRow],
    ] = defaultdict(list)

    for row in dataset.rows:
        groups[_row_race_key(row)].append(row)

    return {
        key: tuple(
            sorted(
                rows,
                key=lambda row: (
                    row.feature_row.session.session_key,
                    row.feature_row.driver_id,
                    row.feature_row.feature_lap_number,
                ),
            )
        )
        for key, rows in sorted(groups.items())
    }


def _validate_race_keys(
    keys: tuple[RaceKey, ...],
) -> None:
    if not keys:
        raise RaceContextSplitError("Race partition cannot be empty.")

    if len(keys) != len(set(keys)):
        raise RaceContextSplitError("Duplicate race identities.")

    if keys != tuple(sorted(keys)):
        raise RaceContextSplitError("Race identities are not chronological.")


@dataclass(frozen=True, slots=True)
class RaceContextSplitConfig:
    validation_fraction: float = 0.15
    test_fraction: float = 0.15

    minimum_train_races: int = 3
    minimum_validation_races: int = 1
    minimum_test_races: int = 1

    def __post_init__(self) -> None:
        _fraction(
            self.validation_fraction,
            "validation_fraction",
        )

        _fraction(
            self.test_fraction,
            "test_fraction",
        )

        if self.validation_fraction + self.test_fraction >= 1:
            raise RaceContextSplitError(
                "Validation and test fractions " "must sum to less than one."
            )

        _positive_integer(
            self.minimum_train_races,
            "minimum_train_races",
        )

        _positive_integer(
            self.minimum_validation_races,
            "minimum_validation_races",
        )

        _positive_integer(
            self.minimum_test_races,
            "minimum_test_races",
        )

    @property
    def minimum_total_races(self) -> int:
        return self.minimum_train_races + self.minimum_validation_races + self.minimum_test_races


@dataclass(frozen=True, slots=True)
class RaceContextPartition:
    name: str
    race_keys: tuple[RaceKey, ...]
    dataset: RaceContextTrainingDataset

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise RaceContextSplitError("Partition name cannot be empty.")

        _validate_race_keys(self.race_keys)

        if not self.dataset.rows:
            raise RaceContextSplitError("Partition contains no training rows.")

        actual_keys = tuple(sorted({_row_race_key(row) for row in self.dataset.rows}))

        if actual_keys != self.race_keys:
            raise RaceContextSplitError("Partition race inventory mismatch.")

    @property
    def race_count(self) -> int:
        return len(self.race_keys)

    @property
    def row_count(self) -> int:
        return self.dataset.row_count

    @property
    def seasons(self) -> tuple[int, ...]:
        return tuple(sorted({season for season, _ in self.race_keys}))

    @property
    def fingerprint(self) -> str:
        return _dataset_fingerprint(self.dataset)

    def matrix(self) -> RaceContextTrainingMatrix:
        return build_training_matrix(self.dataset)

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "race_count": self.race_count,
            "row_count": self.row_count,
            "seasons": list(self.seasons),
            "first_race": list(self.race_keys[0]),
            "last_race": list(self.race_keys[-1]),
            "race_keys": [list(key) for key in self.race_keys],
            "fingerprint": self.fingerprint,
        }


def _validate_partitions(
    partitions: tuple[RaceContextPartition, ...],
) -> None:
    names = [partition.name for partition in partitions]

    if len(names) != len(set(names)):
        raise RaceContextSplitError("Duplicate partition names.")

    sources = {partition.dataset.source_dataset_fingerprint for partition in partitions}

    if len(sources) != 1:
        raise RaceContextSplitError("Partitions originate from different datasets.")

    versions = {partition.dataset.feature_version for partition in partitions}

    if len(versions) != 1:
        raise RaceContextSplitError("Partition feature versions differ.")

    observed_races: set[RaceKey] = set()

    observed_rows: set[tuple[str, str, int]] = set()

    for partition in partitions:
        race_keys = set(partition.race_keys)

        if observed_races.intersection(race_keys):
            raise RaceContextSplitError("Race overlap between partitions.")

        observed_races.update(race_keys)

        row_keys = {row.feature_row.row_key for row in partition.dataset.rows}

        if observed_rows.intersection(row_keys):
            raise RaceContextSplitError("Row overlap between partitions.")

        observed_rows.update(row_keys)

    for previous, current in pairwise(partitions):
        if previous.race_keys[-1] >= current.race_keys[0]:
            raise RaceContextSplitError("Partitions violate chronological ordering.")


@dataclass(frozen=True, slots=True)
class RaceContextChronologicalSplit:
    train: RaceContextPartition
    validation: RaceContextPartition
    test: RaceContextPartition

    def __post_init__(self) -> None:
        if (
            self.train.name != "train"
            or self.validation.name != "validation"
            or self.test.name != "test"
        ):
            raise RaceContextSplitError("Invalid chronological partition names.")

        _validate_partitions(self.partitions)

    @property
    def partitions(
        self,
    ) -> tuple[RaceContextPartition, ...]:
        return (
            self.train,
            self.validation,
            self.test,
        )

    @property
    def race_count(self) -> int:
        return sum(partition.race_count for partition in self.partitions)

    @property
    def row_count(self) -> int:
        return sum(partition.row_count for partition in self.partitions)

    @property
    def source_dataset_fingerprint(self) -> str:
        return self.train.dataset.source_dataset_fingerprint

    @property
    def fingerprint(self) -> str:
        payload = {
            "schema_version": RACE_SPLIT_SCHEMA_VERSION,
            "source_dataset_fingerprint": (self.source_dataset_fingerprint),
            "partitions": [partition.summary() for partition in self.partitions],
        }

        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()

    def summary(self) -> dict[str, object]:
        return {
            "schema_version": RACE_SPLIT_SCHEMA_VERSION,
            "fingerprint": self.fingerprint,
            "source_dataset_fingerprint": (self.source_dataset_fingerprint),
            "race_count": self.race_count,
            "row_count": self.row_count,
            "partitions": {partition.name: partition.summary() for partition in self.partitions},
        }


def _make_partition(
    name: str,
    keys: tuple[RaceKey, ...],
    groups: dict[
        RaceKey,
        tuple[RaceContextTrainingRow, ...],
    ],
    source: RaceContextTrainingDataset,
) -> RaceContextPartition:
    rows = tuple(row for key in keys for row in groups[key])

    return RaceContextPartition(
        name=name,
        race_keys=keys,
        dataset=RaceContextTrainingDataset(
            feature_version=source.feature_version,
            source_dataset_fingerprint=(source.source_dataset_fingerprint),
            rows=rows,
        ),
    )


class RaceContextChronologicalSplitter:
    """Split complete races into chronological partitions."""

    def __init__(
        self,
        config: RaceContextSplitConfig | None = None,
    ) -> None:
        self.config = config or RaceContextSplitConfig()

    def split(
        self,
        dataset: RaceContextTrainingDataset,
    ) -> RaceContextChronologicalSplit:
        groups = _group_rows(dataset)

        keys = tuple(groups)
        total = len(keys)

        minimum = self.config.minimum_total_races

        if total < minimum:
            raise RaceContextSplitError(
                f"Insufficient historical races: " f"received {total}, require at least {minimum}."
            )

        validation_count = max(
            self.config.minimum_validation_races,
            math.floor(total * self.config.validation_fraction),
        )

        test_count = max(
            self.config.minimum_test_races,
            math.floor(total * self.config.test_fraction),
        )

        train_count = total - validation_count - test_count

        if train_count < self.config.minimum_train_races:
            raise RaceContextSplitError(
                "Configured fractions leave insufficient " "training races."
            )

        validation_end = train_count + validation_count

        train = _make_partition(
            "train",
            keys[:train_count],
            groups,
            dataset,
        )

        validation = _make_partition(
            "validation",
            keys[train_count:validation_end],
            groups,
            dataset,
        )

        test = _make_partition(
            "test",
            keys[validation_end:],
            groups,
            dataset,
        )

        result = RaceContextChronologicalSplit(
            train=train,
            validation=validation,
            test=test,
        )

        if result.row_count != dataset.row_count:
            raise RaceContextSplitError("Split did not preserve all source rows.")

        if result.race_count != total:
            raise RaceContextSplitError("Split did not preserve all source races.")

        return result


@dataclass(frozen=True, slots=True)
class RaceContextCrossValidationConfig:
    minimum_train_races: int = 3
    validation_races: int = 1
    step_races: int = 1

    def __post_init__(self) -> None:
        _positive_integer(
            self.minimum_train_races,
            "minimum_train_races",
        )

        _positive_integer(
            self.validation_races,
            "validation_races",
        )

        _positive_integer(
            self.step_races,
            "step_races",
        )

        if self.step_races < self.validation_races:
            raise RaceContextSplitError("Cross-validation assessment windows " "must not overlap.")


@dataclass(frozen=True, slots=True)
class RaceContextCrossValidationFold:
    fold_number: int
    train: RaceContextPartition
    validation: RaceContextPartition

    def __post_init__(self) -> None:
        _positive_integer(
            self.fold_number,
            "fold_number",
        )

        if self.train.name != "train" or self.validation.name != "validation":
            raise RaceContextSplitError("Invalid cross-validation partition names.")

        _validate_partitions(
            (
                self.train,
                self.validation,
            )
        )

    def summary(self) -> dict[str, object]:
        return {
            "fold_number": self.fold_number,
            "train": self.train.summary(),
            "validation": self.validation.summary(),
        }


class RaceContextExpandingWindowSplitter:
    """Build chronological CV folds without accessing test races."""

    def __init__(
        self,
        config: RaceContextCrossValidationConfig | None = None,
    ) -> None:
        self.config = config or RaceContextCrossValidationConfig()

    def split(
        self,
        holdout: RaceContextChronologicalSplit,
    ) -> tuple[RaceContextCrossValidationFold, ...]:
        source = holdout.train.dataset

        groups = _group_rows(source)

        keys = tuple(groups)

        minimum = self.config.minimum_train_races + self.config.validation_races

        if len(keys) < minimum:
            raise RaceContextSplitError(
                "Insufficient training races " "for expanding-window cross-validation."
            )

        folds: list[RaceContextCrossValidationFold] = []

        train_end = self.config.minimum_train_races

        while train_end + self.config.validation_races <= len(keys):
            validation_end = train_end + self.config.validation_races

            train = _make_partition(
                "train",
                keys[:train_end],
                groups,
                source,
            )

            validation = _make_partition(
                "validation",
                keys[train_end:validation_end],
                groups,
                source,
            )

            folds.append(
                RaceContextCrossValidationFold(
                    fold_number=len(folds) + 1,
                    train=train,
                    validation=validation,
                )
            )

            train_end += self.config.step_races

        if not folds:
            raise RaceContextSplitError("No cross-validation folds were generated.")

        return tuple(folds)
