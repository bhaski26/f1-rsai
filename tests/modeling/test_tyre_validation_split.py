from dataclasses import replace

import pytest
from test_tyre_compound_nonlinear_model import (
    make_mixed_dataset,
)

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_validation_split import (
    TyreChronologicalSplitter,
    TyreValidationPartition,
    TyreValidationSplitConfig,
    dataset_race_keys,
    partition_dataset,
)


@pytest.fixture
def dataset():
    return make_mixed_dataset(
        races=40,
        laps=22,
    )


@pytest.fixture
def split(dataset):
    return TyreChronologicalSplitter().split(dataset)


def test_default_minimum_race_requirement():
    assert TyreValidationSplitConfig().minimum_total_races == 21


def test_partition_inventory(split):
    assert len(split.training_races) == 18
    assert len(split.validation_races) == 6
    assert len(split.calibration_races) == 10
    assert len(split.test_races) == 6

    assert len(split.all_races) == 40


def test_chronological_order(split):
    assert split.training_races[-1] < split.validation_races[0]

    assert split.validation_races[-1] < split.calibration_races[0]

    assert split.calibration_races[-1] < split.test_races[0]


def test_no_partition_overlap(split):
    assert len(set(split.all_races)) == 40


def test_complete_race_inventory(dataset, split):
    assert split.all_races == dataset_race_keys(dataset)


def test_deterministic_split(dataset, split):
    repeated = TyreChronologicalSplitter().split(dataset)

    assert repeated == split
    assert repeated.fingerprint() == split.fingerprint()


@pytest.mark.parametrize(
    "partition",
    list(TyreValidationPartition),
)
def test_partition_dataset(dataset, split, partition):
    selected = partition_dataset(
        dataset,
        split,
        partition,
    )

    assert dataset_race_keys(selected) == split.races_for(partition)

    assert selected.source_dataset_fingerprint == dataset.source_dataset_fingerprint

    assert selected.configuration_fingerprint == dataset.configuration_fingerprint


def test_partition_observations_reconcile(dataset, split):
    total = sum(
        partition_dataset(
            dataset,
            split,
            partition,
        ).observation_count
        for partition in TyreValidationPartition
    )

    assert total == dataset.observation_count


def test_single_race_rejected():
    dataset = make_mixed_dataset(
        races=1,
    )

    with pytest.raises(
        TyreDegradationError,
        match="Insufficient races",
    ):
        TyreChronologicalSplitter().split(dataset)


def test_overlapping_partition_rejected(split):
    with pytest.raises(
        TyreDegradationError,
        match="overlap",
    ):
        replace(
            split,
            validation_races=(
                split.training_races[-1],
                *split.validation_races[1:],
            ),
        )


def test_reversed_partition_rejected(split):
    with pytest.raises(
        TyreDegradationError,
        match="chronological",
    ):
        replace(
            split,
            test_races=tuple(reversed(split.test_races)),
        )


def test_missing_partition_rejected(split):
    with pytest.raises(
        TyreDegradationError,
        match="insufficient",
    ):
        replace(
            split,
            calibration_races=(),
        )


def test_dataset_provenance_mismatch(dataset, split):
    with pytest.raises(
        TyreDegradationError,
        match="fingerprint mismatch",
    ):
        partition_dataset(
            dataset,
            replace(
                split,
                dataset_fingerprint="f" * 64,
            ),
            TyreValidationPartition.TRAIN,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"validation_fraction": 0.0},
        {"calibration_fraction": 1.0},
        {"test_fraction": -0.1},
        {"test_fraction": float("nan")},
        {"validation_fraction": 0.9},
        {"minimum_training_races": 0},
        {"minimum_validation_races": True},
        {"minimum_calibration_races": 0},
        {"minimum_test_races": -1},
    ],
)
def test_invalid_split_configuration(kwargs):
    with pytest.raises(TyreDegradationError):
        TyreValidationSplitConfig(**kwargs)


def test_allocation_cannot_starve_training():
    dataset = make_mixed_dataset(
        races=21,
    )

    configuration = TyreValidationSplitConfig(
        validation_fraction=0.4,
        calibration_fraction=0.3,
        test_fraction=0.2,
    )

    with pytest.raises(
        TyreDegradationError,
        match="insufficient training",
    ):
        TyreChronologicalSplitter(configuration).split(dataset)
