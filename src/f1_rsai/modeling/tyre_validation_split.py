"""Chronological race partitions for tyre degradation evaluation."""

from dataclasses import asdict, dataclass
from enum import StrEnum

from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

TYRE_VALIDATION_VERSION = "1.0.0"

RaceKey = tuple[int, int]


class TyreValidationPartition(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    CALIBRATION = "calibration"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class TyreValidationSplitConfig:
    validation_fraction: float = 0.15
    calibration_fraction: float = 0.25
    test_fraction: float = 0.15

    minimum_training_races: int = 5
    minimum_validation_races: int = 3
    minimum_calibration_races: int = 10
    minimum_test_races: int = 3

    def __post_init__(self) -> None:
        fractions = (
            self.validation_fraction,
            self.calibration_fraction,
            self.test_fraction,
        )

        for fraction in fractions:
            validate_finite_number(
                "partition_fraction",
                fraction,
                minimum=0.0,
                maximum=1.0,
            )

            if not 0.0 < fraction < 1.0:
                raise TyreDegradationError(
                    "Partition fractions must be strictly between zero and one."
                )

        if sum(fractions) >= 1.0:
            raise TyreDegradationError("Non-training fractions must sum to less than one.")

        for count in (
            self.minimum_training_races,
            self.minimum_validation_races,
            self.minimum_calibration_races,
            self.minimum_test_races,
        ):
            validate_integer(
                "minimum_partition_races",
                count,
                minimum=1,
            )

    @property
    def minimum_total_races(self) -> int:
        return (
            self.minimum_training_races
            + self.minimum_validation_races
            + self.minimum_calibration_races
            + self.minimum_test_races
        )

    def payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload["version"] = TYRE_VALIDATION_VERSION
        return payload

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def dataset_race_keys(
    dataset: AdjustedTyreDataset,
) -> tuple[RaceKey, ...]:
    return tuple(sorted({row.observation.identity.race_key for row in dataset.observations}))


@dataclass(frozen=True, slots=True)
class TyreValidationSplit:
    configuration: TyreValidationSplitConfig
    dataset_fingerprint: str

    training_races: tuple[RaceKey, ...]
    validation_races: tuple[RaceKey, ...]
    calibration_races: tuple[RaceKey, ...]
    test_races: tuple[RaceKey, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "dataset_fingerprint",
            self.dataset_fingerprint,
        )

        partitions = (
            (
                self.training_races,
                self.configuration.minimum_training_races,
            ),
            (
                self.validation_races,
                self.configuration.minimum_validation_races,
            ),
            (
                self.calibration_races,
                self.configuration.minimum_calibration_races,
            ),
            (
                self.test_races,
                self.configuration.minimum_test_races,
            ),
        )

        for keys, minimum in partitions:
            if len(keys) < minimum:
                raise TyreDegradationError("Partition has insufficient race evidence.")

            for season, round_number in keys:
                validate_integer(
                    "season",
                    season,
                    minimum=1950,
                )

                validate_integer(
                    "round_number",
                    round_number,
                    minimum=1,
                )

        combined = self.all_races

        if combined != tuple(sorted(set(combined))):
            raise TyreDegradationError("Race partitions overlap or violate chronological ordering.")

    @property
    def all_races(self) -> tuple[RaceKey, ...]:
        return (
            self.training_races + self.validation_races + self.calibration_races + self.test_races
        )

    def races_for(
        self,
        partition: TyreValidationPartition,
    ) -> tuple[RaceKey, ...]:
        if partition == TyreValidationPartition.TRAIN:
            return self.training_races

        if partition == TyreValidationPartition.VALIDATION:
            return self.validation_races

        if partition == TyreValidationPartition.CALIBRATION:
            return self.calibration_races

        if partition == TyreValidationPartition.TEST:
            return self.test_races

        raise TyreDegradationError("Unknown validation partition.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_VALIDATION_VERSION,
            "configuration": self.configuration.payload(),
            "dataset_fingerprint": self.dataset_fingerprint,
            "training_races": [list(key) for key in self.training_races],
            "validation_races": [list(key) for key in self.validation_races],
            "calibration_races": [list(key) for key in self.calibration_races],
            "test_races": [list(key) for key in self.test_races],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreChronologicalSplitter:
    def __init__(
        self,
        configuration: TyreValidationSplitConfig | None = None,
    ) -> None:
        self.configuration = configuration or TyreValidationSplitConfig()

    def split(
        self,
        dataset: AdjustedTyreDataset,
    ) -> TyreValidationSplit:
        keys = dataset_race_keys(dataset)
        count = len(keys)
        config = self.configuration

        if count < config.minimum_total_races:
            raise TyreDegradationError(
                "Insufficient races for independent chronological evaluation: "
                f"available={count}, "
                f"required={config.minimum_total_races}."
            )

        validation_count = max(
            config.minimum_validation_races,
            int(count * config.validation_fraction),
        )

        calibration_count = max(
            config.minimum_calibration_races,
            int(count * config.calibration_fraction),
        )

        test_count = max(
            config.minimum_test_races,
            int(count * config.test_fraction),
        )

        training_count = count - validation_count - calibration_count - test_count

        if training_count < config.minimum_training_races:
            raise TyreDegradationError(
                "Configured partition allocation leaves insufficient training races."
            )

        validation_end = training_count + validation_count
        calibration_end = validation_end + calibration_count

        return TyreValidationSplit(
            configuration=config,
            dataset_fingerprint=dataset.fingerprint,
            training_races=keys[:training_count],
            validation_races=keys[training_count:validation_end],
            calibration_races=keys[validation_end:calibration_end],
            test_races=keys[calibration_end:],
        )


def partition_dataset(
    dataset: AdjustedTyreDataset,
    split: TyreValidationSplit,
    partition: TyreValidationPartition,
) -> AdjustedTyreDataset:
    if dataset.fingerprint != split.dataset_fingerprint:
        raise TyreDegradationError("Validation split dataset fingerprint mismatch.")

    if dataset_race_keys(dataset) != split.all_races:
        raise TyreDegradationError("Validation split race inventory mismatch.")

    selected = frozenset(split.races_for(partition))

    observations = tuple(
        row for row in dataset.observations if row.observation.identity.race_key in selected
    )

    result = AdjustedTyreDataset(
        source_dataset_fingerprint=(dataset.source_dataset_fingerprint),
        feature_dataset_fingerprint=(dataset.feature_dataset_fingerprint),
        extraction_fingerprint=(dataset.extraction_fingerprint),
        configuration_fingerprint=(dataset.configuration_fingerprint),
        observations=observations,
    )

    if dataset_race_keys(result) != tuple(sorted(selected)):
        raise TyreDegradationError("Partition observation inventory mismatch.")

    return result
