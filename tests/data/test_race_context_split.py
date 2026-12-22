from dataclasses import replace

import pytest

from f1_rsai.data.canonical_race import (
    RaceIdentity,
    SessionIdentity,
    SessionType,
    TyreCompound,
)
from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
    RaceContextFeatureRow,
    RaceContextFeatures,
    RaceContextTrainingDataset,
    RaceContextTrainingRow,
)
from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplitter,
    RaceContextCrossValidationConfig,
    RaceContextExpandingWindowSplitter,
    RaceContextPartition,
    RaceContextSplitConfig,
    RaceContextSplitError,
)


def make_training_dataset(
    race_count=10,
    rows_per_race=4,
):
    rows = []

    for index in range(race_count):
        season = 2023 + index // 5
        round_number = index % 5 + 1

        session = SessionIdentity(
            race=RaceIdentity(
                season=season,
                round_number=round_number,
            )
        )

        for lap in range(1, rows_per_race + 1):
            elapsed = float(lap * 90)

            features = RaceContextFeatures(
                lap_number=lap,
                current_lap_time_seconds=90.0,
                personal_best_so_far=90.0,
                delta_to_person_best=0.0,
                consecutive_history_laps=lap,
                compound=TyreCompound.MEDIUM,
                current_pit_lap=False,
                observed_pit_entries=0,
                track_status_green=True,
                track_status_yellow=False,
                track_status_safety_car=False,
                track_status_virtual_safety_car=False,
                track_status_red=False,
                track_status_unknown=False,
                session_elapsed_seconds=elapsed,
            )

            feature_row = RaceContextFeatureRow(
                session=session,
                driver_id="driver_1",
                feature_lap_number=lap,
                target_lap_number=lap + 1,
                prediction_at_seconds=elapsed,
                features=features,
            )

            rows.append(
                RaceContextTrainingRow(
                    feature_row=feature_row,
                    target_lap_time_seconds=91.0,
                    target_completed_at_seconds=(elapsed + 91),
                )
            )

    return RaceContextTrainingDataset(
        source_dataset_fingerprint="a" * 64,
        rows=tuple(rows),
    )


@pytest.fixture
def dataset():
    return make_training_dataset()


@pytest.fixture
def splitter():
    return RaceContextChronologicalSplitter()


@pytest.fixture
def holdout(dataset, splitter):
    return splitter.split(dataset)


def test_default_configuration():
    config = RaceContextSplitConfig()

    assert config.minimum_total_races == 5
    assert config.validation_fraction == 0.15
    assert config.test_fraction == 0.15


@pytest.mark.parametrize(
    "changes",
    [
        {"validation_fraction": 0},
        {"validation_fraction": -0.1},
        {"validation_fraction": 1},
        {"validation_fraction": True},
        {"validation_fraction": float("nan")},
        {"test_fraction": float("inf")},
        {"test_fraction": 0},
        {"test_fraction": 1},
        {
            "validation_fraction": 0.5,
            "test_fraction": 0.5,
        },
        {"minimum_train_races": 0},
        {"minimum_train_races": True},
        {"minimum_validation_races": -1},
        {"minimum_test_races": 1.5},
    ],
)
def test_invalid_split_configuration(changes):
    with pytest.raises(RaceContextSplitError):
        RaceContextSplitConfig(**changes)


def test_default_split_counts(holdout):
    assert holdout.train.race_count == 8
    assert holdout.validation.race_count == 1
    assert holdout.test.race_count == 1

    assert holdout.train.row_count == 32
    assert holdout.validation.row_count == 4
    assert holdout.test.row_count == 4


def test_all_rows_preserved(
    dataset,
    holdout,
):
    assert holdout.row_count == dataset.row_count

    expected = {row.feature_row.row_key for row in dataset.rows}

    actual = {
        row.feature_row.row_key
        for partition in holdout.partitions
        for row in partition.dataset.rows
    }

    assert actual == expected


def test_all_races_preserved(holdout):
    assert holdout.race_count == 10


def test_race_disjointness(holdout):
    train = set(holdout.train.race_keys)
    validation = set(holdout.validation.race_keys)
    test = set(holdout.test.race_keys)

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_chronological_order(holdout):
    assert holdout.train.race_keys[-1] < holdout.validation.race_keys[0]

    assert holdout.validation.race_keys[-1] < holdout.test.race_keys[0]


def test_season_boundaries(holdout):
    assert holdout.train.seasons == (2023, 2024)
    assert holdout.validation.seasons == (2024,)
    assert holdout.test.seasons == (2024,)


def test_custom_fractions(dataset):
    splitter = RaceContextChronologicalSplitter(
        RaceContextSplitConfig(
            validation_fraction=0.2,
            test_fraction=0.2,
        )
    )

    result = splitter.split(dataset)

    assert result.train.race_count == 6
    assert result.validation.race_count == 2
    assert result.test.race_count == 2


def test_minimum_supported_inventory(splitter):
    dataset = make_training_dataset(5)

    result = splitter.split(dataset)

    assert result.train.race_count == 3
    assert result.validation.race_count == 1
    assert result.test.race_count == 1


@pytest.mark.parametrize(
    "race_count",
    [0, 1, 2, 3, 4],
)
def test_insufficient_races(
    splitter,
    race_count,
):
    dataset = make_training_dataset(race_count)

    with pytest.raises(
        RaceContextSplitError,
        match="Insufficient historical races",
    ):
        splitter.split(dataset)


def test_insufficient_train_fraction(dataset):
    splitter = RaceContextChronologicalSplitter(
        RaceContextSplitConfig(
            validation_fraction=0.4,
            test_fraction=0.4,
        )
    )

    with pytest.raises(
        RaceContextSplitError,
        match="insufficient training races",
    ):
        splitter.split(dataset)


def test_source_provenance(
    dataset,
    holdout,
):
    for partition in holdout.partitions:
        assert partition.dataset.source_dataset_fingerprint == dataset.source_dataset_fingerprint

        assert partition.dataset.feature_version == dataset.feature_version


def test_deterministic_split(
    dataset,
    splitter,
):
    first = splitter.split(dataset)
    second = splitter.split(dataset)

    assert first == second
    assert first.fingerprint == second.fingerprint


def test_input_order_independence(
    dataset,
    splitter,
):
    reversed_dataset = dataset.model_copy(update={"rows": tuple(reversed(dataset.rows))})

    first = splitter.split(dataset)
    second = splitter.split(reversed_dataset)

    assert first == second
    assert first.fingerprint == second.fingerprint


def test_fingerprint_changes_with_target(
    dataset,
    splitter,
):
    modified_row = dataset.rows[0].model_copy(update={"target_lap_time_seconds": 92.0})

    modified = dataset.model_copy(
        update={
            "rows": (
                modified_row,
                *dataset.rows[1:],
            )
        }
    )

    assert splitter.split(dataset).fingerprint != splitter.split(modified).fingerprint


def test_fingerprint_changes_with_split(dataset):
    first = RaceContextChronologicalSplitter().split(dataset)

    second = RaceContextChronologicalSplitter(
        RaceContextSplitConfig(
            validation_fraction=0.2,
            test_fraction=0.2,
        )
    ).split(dataset)

    assert first.fingerprint != second.fingerprint


def test_partition_matrix_alignment(holdout):
    for partition in holdout.partitions:
        matrix = partition.matrix()

        assert matrix.features.shape == (
            partition.row_count,
            len(RACE_CONTEXT_FEATURE_NAMES),
        )

        assert len(matrix.target) == partition.row_count
        assert len(matrix.identities) == partition.row_count

        for index, row in enumerate(partition.dataset.rows):
            assert matrix.target.iloc[index] == row.target_lap_time_seconds

            assert matrix.identities.iloc[index]["driver_id"] == row.feature_row.driver_id

            assert (
                matrix.identities.iloc[index]["feature_lap_number"]
                == row.feature_row.feature_lap_number
            )


def test_partition_inventory_mismatch(holdout):
    with pytest.raises(
        RaceContextSplitError,
        match="inventory mismatch",
    ):
        RaceContextPartition(
            name="train",
            race_keys=((2020, 1),),
            dataset=holdout.train.dataset,
        )


def test_empty_partition(holdout):
    with pytest.raises(
        RaceContextSplitError,
        match="cannot be empty",
    ):
        RaceContextPartition(
            name="train",
            race_keys=(),
            dataset=holdout.train.dataset,
        )


def test_overlapping_partitions_rejected(holdout):
    overlapping = replace(
        holdout.train,
        name="validation",
    )

    with pytest.raises(
        RaceContextSplitError,
        match="Race overlap",
    ):
        replace(
            holdout,
            validation=overlapping,
        )


def test_reversed_partitions_rejected(holdout):
    late_train = replace(
        holdout.test,
        name="train",
    )

    early_test = replace(
        holdout.train,
        name="test",
    )

    with pytest.raises(
        RaceContextSplitError,
        match="chronological ordering",
    ):
        replace(
            holdout,
            train=late_train,
            test=early_test,
        )


def test_different_source_rejected(holdout):
    modified_dataset = holdout.test.dataset.model_copy(
        update={"source_dataset_fingerprint": "b" * 64}
    )

    modified_test = replace(
        holdout.test,
        dataset=modified_dataset,
    )

    with pytest.raises(
        RaceContextSplitError,
        match="different datasets",
    ):
        replace(
            holdout,
            test=modified_test,
        )


def test_same_race_sessions_stay_together(
    dataset,
    splitter,
):
    original = dataset.rows[0]

    sprint_session = SessionIdentity(
        race=original.feature_row.session.race,
        session_type=SessionType.SPRINT,
    )

    sprint_row = original.model_copy(
        update={
            "feature_row": (original.feature_row.model_copy(update={"session": sprint_session}))
        }
    )

    combined = dataset.model_copy(
        update={
            "rows": (
                *dataset.rows,
                sprint_row,
            )
        }
    )

    result = splitter.split(combined)

    assert result.race_count == 10
    assert result.row_count == 41

    sessions = {row.feature_row.session.session_type for row in result.train.dataset.rows}

    assert SessionType.RACE in sessions
    assert SessionType.SPRINT in sessions


def test_summary(holdout):
    summary = holdout.summary()

    assert summary["race_count"] == 10
    assert summary["row_count"] == 40
    assert summary["fingerprint"] == holdout.fingerprint


@pytest.mark.parametrize(
    "changes",
    [
        {"minimum_train_races": 0},
        {"validation_races": 0},
        {"step_races": 0},
        {"step_races": True},
        {
            "validation_races": 2,
            "step_races": 1,
        },
    ],
)
def test_invalid_cv_configuration(changes):
    with pytest.raises(RaceContextSplitError):
        RaceContextCrossValidationConfig(**changes)


def test_expanding_window_fold_count(holdout):
    folds = RaceContextExpandingWindowSplitter().split(holdout)

    assert len(folds) == 5

    assert [fold.train.race_count for fold in folds] == [3, 4, 5, 6, 7]

    assert all(fold.validation.race_count == 1 for fold in folds)


def test_cv_chronological_order(holdout):
    folds = RaceContextExpandingWindowSplitter().split(holdout)

    for fold in folds:
        assert fold.train.race_keys[-1] < fold.validation.race_keys[0]


def test_cv_heldout_isolation(holdout):
    folds = RaceContextExpandingWindowSplitter().split(holdout)

    forbidden = set(holdout.validation.race_keys) | set(holdout.test.race_keys)

    for fold in folds:
        assert forbidden.isdisjoint(fold.train.race_keys)

        assert forbidden.isdisjoint(fold.validation.race_keys)


def test_cv_validation_windows_disjoint(holdout):
    folds = RaceContextExpandingWindowSplitter().split(holdout)

    seen = set()

    for fold in folds:
        keys = set(fold.validation.race_keys)

        assert seen.isdisjoint(keys)

        seen.update(keys)


def test_cv_expanding_training_history(holdout):
    folds = RaceContextExpandingWindowSplitter().split(holdout)

    previous = set()

    for fold in folds:
        current = set(fold.train.race_keys)

        assert previous < current

        previous = current


def test_cv_custom_window(holdout):
    splitter = RaceContextExpandingWindowSplitter(
        RaceContextCrossValidationConfig(
            minimum_train_races=4,
            validation_races=2,
            step_races=2,
        )
    )

    folds = splitter.split(holdout)

    assert len(folds) == 2

    assert folds[0].train.race_count == 4
    assert folds[1].train.race_count == 6

    assert all(fold.validation.race_count == 2 for fold in folds)


def test_cv_insufficient_training_races():
    dataset = make_training_dataset(5)

    holdout = RaceContextChronologicalSplitter().split(dataset)

    with pytest.raises(
        RaceContextSplitError,
        match="Insufficient training races",
    ):
        RaceContextExpandingWindowSplitter().split(holdout)


def test_cv_deterministic(holdout):
    splitter = RaceContextExpandingWindowSplitter()

    assert splitter.split(holdout) == splitter.split(holdout)


def test_cv_fold_summary(holdout):
    folds = RaceContextExpandingWindowSplitter().split(holdout)

    summary = folds[0].summary()

    assert summary["fold_number"] == 1
    assert "train" in summary
    assert "validation" in summary
