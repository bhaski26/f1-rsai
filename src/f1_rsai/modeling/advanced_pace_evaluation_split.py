from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from f1_rsai.data.race_context_contract import (
    RaceContextTrainingDataset,
    RaceContextTrainingRow,
)
from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplit,
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)

EVALUATION_SPLIT_VERSION = "1.0.0"

RaceKey = tuple[int, int]


@dataclass(frozen=True, slots=True)
class AdvancedPaceEvaluationSplitConfig:
    validation_fraction: float = 0.15
    calibration_fraction: float = 0.15
    test_fraction: float = 0.15

    minimum_train_races: int = 5
    minimum_validation_races: int = 1
    minimum_calibration_races: int = 1
    minimum_test_races: int = 1

    def __post_init__(self) -> None:
        fractions = (
            self.validation_fraction,
            self.calibration_fraction,
            self.test_fraction,
        )

        for value in fractions:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 < value < 1
            ):
                raise AdvancedPaceModelError("Evaluation fractions must be between zero and one.")

        if sum(fractions) >= 1:
            raise AdvancedPaceModelError("Evaluation fractions must sum to less than one.")

        for name in (
            "minimum_train_races",
            "minimum_validation_races",
            "minimum_calibration_races",
            "minimum_test_races",
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 1:
                raise AdvancedPaceModelError(f"{name} must be a positive integer.")

    @property
    def minimum_total_races(self) -> int:
        return (
            self.minimum_train_races
            + self.minimum_validation_races
            + self.minimum_calibration_races
            + self.minimum_test_races
        )


@dataclass(frozen=True, slots=True)
class AdvancedPaceEvaluationSplit:
    train: RaceContextPartition
    validation: RaceContextPartition
    calibration: RaceContextPartition
    test: RaceContextPartition

    def __post_init__(self) -> None:
        expected_names = (
            "train",
            "validation",
            "calibration",
            "test",
        )

        actual_names = tuple(partition.name for partition in self.partitions)

        if actual_names != expected_names:
            raise AdvancedPaceModelError("Invalid evaluation partition names.")

        source = self.train.dataset.source_dataset_fingerprint

        version = self.train.dataset.feature_version

        seen_races: set[RaceKey] = set()

        seen_rows: set[tuple[str, str, int]] = set()

        previous_max: RaceKey | None = None

        for partition in self.partitions:
            if partition.dataset.source_dataset_fingerprint != source:
                raise AdvancedPaceModelError("Evaluation source dataset mismatch.")

            if partition.dataset.feature_version != version:
                raise AdvancedPaceModelError("Evaluation feature version mismatch.")

            keys = set(partition.race_keys)

            if seen_races.intersection(keys):
                raise AdvancedPaceModelError("Evaluation race overlap.")

            if previous_max is not None and previous_max >= min(keys):
                raise AdvancedPaceModelError("Evaluation chronology violation.")

            seen_races.update(keys)

            previous_max = max(keys)

            for row in partition.dataset.rows:
                key = row.feature_row.row_key

                if key in seen_rows:
                    raise AdvancedPaceModelError("Evaluation row overlap.")

                seen_rows.add(key)

    @property
    def partitions(
        self,
    ) -> tuple[RaceContextPartition, ...]:
        return (
            self.train,
            self.validation,
            self.calibration,
            self.test,
        )

    @property
    def race_count(self) -> int:
        return sum(partition.race_count for partition in self.partitions)

    @property
    def row_count(self) -> int:
        return sum(partition.row_count for partition in self.partitions)

    @property
    def fingerprint(self) -> str:
        payload = {
            "version": EVALUATION_SPLIT_VERSION,
            "partitions": [partition.summary() for partition in self.partitions],
        }

        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()

    def development_split(
        self,
    ) -> RaceContextChronologicalSplit:
        """Adapt to the existing tuner without exposing final test data."""

        reserved = RaceContextPartition(
            name="test",
            race_keys=self.calibration.race_keys,
            dataset=self.calibration.dataset,
        )

        return RaceContextChronologicalSplit(
            train=self.train,
            validation=self.validation,
            test=reserved,
        )

    def summary(self) -> dict[str, object]:
        return {
            "version": EVALUATION_SPLIT_VERSION,
            "fingerprint": self.fingerprint,
            "race_count": self.race_count,
            "row_count": self.row_count,
            "partitions": {partition.name: partition.summary() for partition in self.partitions},
        }


def group_evaluation_rows(
    dataset: RaceContextTrainingDataset,
) -> dict[RaceKey, list[RaceContextTrainingRow]]:
    groups: dict[
        RaceKey,
        list[RaceContextTrainingRow],
    ] = {}

    for row in dataset.rows:
        race = row.feature_row.session.race

        key = (
            race.season,
            race.round_number,
        )

        groups.setdefault(key, []).append(row)

    return {
        key: sorted(
            groups[key],
            key=lambda row: row.feature_row.row_key,
        )
        for key in sorted(groups)
    }


def make_evaluation_partition(
    name: str,
    keys: tuple[RaceKey, ...],
    groups: dict[
        RaceKey,
        list[RaceContextTrainingRow],
    ],
    source: RaceContextTrainingDataset,
) -> RaceContextPartition:
    rows = tuple(row for key in keys for row in groups[key])

    dataset = RaceContextTrainingDataset(
        feature_version=source.feature_version,
        source_dataset_fingerprint=(source.source_dataset_fingerprint),
        rows=rows,
    )

    return RaceContextPartition(
        name=name,
        race_keys=keys,
        dataset=dataset,
    )


class AdvancedPaceEvaluationSplitter:
    def __init__(
        self,
        config: AdvancedPaceEvaluationSplitConfig | None = None,
    ) -> None:
        self.config = AdvancedPaceEvaluationSplitConfig() if config is None else config

    def split(
        self,
        dataset: RaceContextTrainingDataset,
        *,
        test_season: int | None = None,
    ) -> AdvancedPaceEvaluationSplit:
        groups = group_evaluation_rows(dataset)

        keys = tuple(groups)

        total = len(keys)

        config = self.config

        if total < config.minimum_total_races:
            raise AdvancedPaceModelError(
                "Insufficient races for independent evaluation: "
                f"received {total}, require "
                f"{config.minimum_total_races}."
            )

        if test_season is None:
            test_count = max(
                config.minimum_test_races,
                math.floor(total * config.test_fraction),
            )

            test_keys = keys[-test_count:]

            development_keys = keys[:-test_count]

        else:
            if type(test_season) is not int or test_season < 1950:
                raise AdvancedPaceModelError("Invalid test season.")

            if any(season > test_season for season, _ in keys):
                raise AdvancedPaceModelError("Dataset contains races after the test season.")

            test_keys = tuple(key for key in keys if key[0] == test_season)

            development_keys = tuple(key for key in keys if key[0] < test_season)

            if len(test_keys) < config.minimum_test_races:
                raise AdvancedPaceModelError("Insufficient races in requested test season.")

        development_count = len(development_keys)

        calibration_count = max(
            config.minimum_calibration_races,
            math.floor(development_count * config.calibration_fraction),
        )

        validation_count = max(
            config.minimum_validation_races,
            math.floor(development_count * config.validation_fraction),
        )

        train_count = development_count - calibration_count - validation_count

        if train_count < config.minimum_train_races:
            raise AdvancedPaceModelError("Insufficient training races after evaluation split.")

        validation_end = train_count + validation_count

        train_keys = development_keys[:train_count]

        validation_keys = development_keys[train_count:validation_end]

        calibration_keys = development_keys[validation_end:]

        result = AdvancedPaceEvaluationSplit(
            train=make_evaluation_partition(
                "train",
                train_keys,
                groups,
                dataset,
            ),
            validation=make_evaluation_partition(
                "validation",
                validation_keys,
                groups,
                dataset,
            ),
            calibration=make_evaluation_partition(
                "calibration",
                calibration_keys,
                groups,
                dataset,
            ),
            test=make_evaluation_partition(
                "test",
                test_keys,
                groups,
                dataset,
            ),
        )

        if result.row_count != dataset.row_count or result.race_count != total:
            raise AdvancedPaceModelError("Evaluation split inventory mismatch.")

        return result
