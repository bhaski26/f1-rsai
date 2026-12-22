from dataclasses import replace

import numpy as np
import pytest

from f1_rsai.data.canonical_race import (
    RaceIdentity,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.race_context_contract import (
    RaceContextFeatureRow,
    RaceContextFeatures,
    RaceContextTrainingDataset,
    RaceContextTrainingRow,
)
from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplit,
    RaceContextChronologicalSplitter,
    RaceContextCrossValidationConfig,
    RaceContextExpandingWindowSplitter,
    RaceContextPartition,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)
from f1_rsai.modeling.advanced_pace_optimizer import (
    AdvancedPaceOptimizationFold,
    AdvancedPaceOptimizer,
)
from f1_rsai.modeling.advanced_pace_search import (
    LEARNED_MODEL_KINDS,
    AdvancedPaceSearchConfig,
)
from f1_rsai.modeling.advanced_pace_tuning import (
    AdvancedPaceTuner,
    AdvancedPaceTuningConfig,
)


def make_dataset():
    rows = []

    for race_index in range(10):
        session = SessionIdentity(
            race=RaceIdentity(
                season=2023 + race_index // 5,
                round_number=race_index % 5 + 1,
            )
        )

        for driver in range(1, 3):
            elapsed = 0.0

            for lap in range(1, 16):
                pace = 90.0 + race_index * 0.3 + driver * 0.2 + lap * 0.07 + 0.15 * np.sin(lap)

                pace = float(pace)

                elapsed += pace

                features = RaceContextFeatures(
                    lap_number=lap,
                    current_lap_time_seconds=pace,
                    rolling_median_5=(pace - 0.14 if lap >= 5 else None),
                    personal_best_so_far=pace,
                    delta_to_person_best=0.0,
                    consecutive_history_laps=lap,
                    current_position=driver,
                    stint_number=1,
                    tyre_age_laps=lap,
                    observed_stint_laps=lap,
                    compound=TyreCompound.MEDIUM,
                    current_pit_lap=False,
                    observed_pit_entries=0,
                    track_status_green=True,
                    track_status_yellow=False,
                    track_status_safety_car=False,
                    track_status_virtual_safety_car=False,
                    track_status_red=False,
                    track_status_unknown=False,
                    air_temperature_celsius=(20.0 + race_index),
                    track_temperature_celsius=(35.0 + race_index),
                    session_elapsed_seconds=elapsed,
                )

                feature_row = RaceContextFeatureRow(
                    session=session,
                    driver_id=f"driver_{driver}",
                    feature_lap_number=lap,
                    target_lap_number=lap + 1,
                    prediction_at_seconds=elapsed,
                    features=features,
                )

                target = pace + 0.07 + 0.03 * float(np.cos(lap))

                rows.append(
                    RaceContextTrainingRow(
                        feature_row=feature_row,
                        target_lap_time_seconds=target,
                        target_completed_at_seconds=(elapsed + target),
                    )
                )

    return RaceContextTrainingDataset(
        source_dataset_fingerprint="0" * 64,
        rows=tuple(rows),
    )


def make_candidates():
    candidates = []

    for kind in LEARNED_MODEL_KINDS:
        base = AdvancedPaceModelConfig(
            kind=kind,
            n_estimators=8,
            max_iter=10,
            max_depth=4,
            min_samples_leaf=3,
        )

        if kind is AdvancedPaceModelKind.RIDGE:
            candidates.extend(
                (
                    replace(base, ridge_alpha=0.1),
                    replace(base, ridge_alpha=10.0),
                )
            )

        elif kind in (
            AdvancedPaceModelKind.RANDOM_FOREST,
            AdvancedPaceModelKind.EXTRA_TREES,
        ):
            candidates.extend(
                (
                    replace(base, max_depth=3),
                    replace(base, max_depth=6),
                )
            )

        else:
            candidates.extend(
                (
                    replace(base, learning_rate=0.05),
                    replace(base, learning_rate=0.1),
                )
            )

    return tuple(candidates)


def make_config():
    return AdvancedPaceTuningConfig(
        search=AdvancedPaceSearchConfig(
            maximum_candidates_per_model=2,
            maximum_folds=2,
            minimum_folds=2,
            maximum_total_fits=16,
        ),
    )


def convert_folds(split):
    source = RaceContextExpandingWindowSplitter().split(split)

    return tuple(
        AdvancedPaceOptimizationFold(
            train=fold.train,
            validation=fold.validation,
        )
        for fold in source
    )


def changed_targets(partition, adjustment):
    rows = tuple(
        row.model_copy(
            update={
                "target_lap_time_seconds": (row.target_lap_time_seconds + adjustment),
                "target_completed_at_seconds": (row.target_completed_at_seconds + adjustment),
            }
        )
        for row in partition.dataset.rows
    )

    dataset = RaceContextTrainingDataset(
        feature_version=partition.dataset.feature_version,
        source_dataset_fingerprint=(partition.dataset.source_dataset_fingerprint),
        rows=rows,
    )

    return RaceContextPartition(
        name=partition.name,
        race_keys=partition.race_keys,
        dataset=dataset,
    )


@pytest.fixture(scope="module")
def holdout():
    return RaceContextChronologicalSplitter().split(make_dataset())


@pytest.fixture(scope="module")
def tuning_result(holdout):
    return AdvancedPaceTuner(make_config()).fit(
        holdout,
        candidates=make_candidates(),
    )


def test_tuning_config_defaults():
    config = AdvancedPaceTuningConfig()

    assert config.include_baselines is True
    assert config.search.maximum_folds == 5
    assert config.cross_validation.minimum_train_races == 3


@pytest.mark.parametrize(
    "changes",
    [
        {"include_baselines": 1},
        {"search": None},
        {"cross_validation": None},
    ],
)
def test_invalid_tuning_config(changes):
    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceTuningConfig(**changes)


def test_configuration_fingerprint():
    config = make_config()

    assert config.fingerprint == config.fingerprint

    changed = replace(
        config,
        include_baselines=False,
    )

    assert changed.fingerprint != config.fingerprint


def test_candidate_inventory():
    candidates = make_candidates()

    assert len(candidates) == 8

    assert len({candidate.fingerprint for candidate in candidates}) == 8


def test_available_fold_count(tuning_result):
    assert tuning_result.available_fold_count == 5


def test_selected_fold_count(tuning_result):
    assert tuning_result.selected_fold_count == 2

    assert tuning_result.selected_fold_numbers == (4, 5)


def test_optimization_fit_count(tuning_result):
    assert tuning_result.optimization_fit_count == 16


def test_refitted_model_count(tuning_result):
    assert tuning_result.refitted_model_count == 6
    assert tuning_result.learned_refit_count == 4
    assert tuning_result.total_learned_fit_count == 20


def test_optimized_family_inventory(tuning_result):
    selected = tuning_result.optimization.selected_configurations()

    assert len(selected) == 4

    assert {config.kind for config in selected} == set(LEARNED_MODEL_KINDS)


@pytest.mark.parametrize(
    "kind",
    LEARNED_MODEL_KINDS,
)
def test_best_configuration_per_family(
    tuning_result,
    kind,
):
    optimization = tuning_result.optimization

    best = optimization.best_for_kind(kind)

    matching = [score for score in optimization.scores if score.configuration.kind is kind]

    assert best.ranking_key == min(score.ranking_key for score in matching)


@pytest.mark.parametrize(
    "kind",
    LEARNED_MODEL_KINDS,
)
def test_refit_uses_selected_configuration(
    tuning_result,
    kind,
):
    selected = tuning_result.optimization.best_for_kind(kind).configuration

    refitted = tuning_result.training.candidate(kind).model

    assert refitted.config == selected


def test_refit_uses_full_training_partition(
    holdout,
    tuning_result,
):
    for candidate in tuning_result.training.candidates:
        summary = candidate.model.fit_summary

        assert summary.training_rows == holdout.train.row_count

        assert summary.training_races == holdout.train.race_count

        assert summary.training_partition_fingerprint == holdout.train.fingerprint


def test_refit_preprocessing_uses_full_training(
    holdout,
    tuning_result,
):
    for candidate in tuning_result.training.candidates:
        if candidate.model.is_baseline:
            continue

        state = candidate.model.preprocessing_state

        assert state is not None

        assert state.training_rows == holdout.train.row_count


def test_fold_provenance(
    holdout,
    tuning_result,
):
    source_folds = RaceContextExpandingWindowSplitter().split(holdout)

    selected = source_folds[-2:]

    for score in tuning_result.optimization.scores:
        assert len(score.folds) == 2

        for recorded, source in zip(
            score.folds,
            selected,
            strict=True,
        ):
            assert recorded.training_partition_fingerprint == source.train.fingerprint

            assert recorded.validation_partition_fingerprint == source.validation.fingerprint

            assert recorded.training_rows == source.train.row_count

            assert recorded.validation_rows == source.validation.row_count


def test_fold_specific_preprocessing(
    holdout,
    monkeypatch,
):
    original_fit = AdvancedPaceModel.fit

    observed = []

    def recording_fit(model, partition):
        fitted = original_fit(model, partition)

        state = fitted.preprocessing_state

        if state is not None:
            observed.append(
                (
                    partition.fingerprint,
                    partition.row_count,
                    state.training_rows,
                )
            )

        return fitted

    monkeypatch.setattr(
        AdvancedPaceModel,
        "fit",
        recording_fit,
    )

    config = replace(
        make_config(),
        include_baselines=False,
    )

    AdvancedPaceTuner(config).fit(
        holdout,
        candidates=(
            AdvancedPaceModelConfig(
                kind=AdvancedPaceModelKind.RIDGE,
            ),
        ),
    )

    source_folds = RaceContextExpandingWindowSplitter().split(holdout)

    expected = [
        (
            fold.train.fingerprint,
            fold.train.row_count,
            fold.train.row_count,
        )
        for fold in source_folds[-2:]
    ]

    expected.append(
        (
            holdout.train.fingerprint,
            holdout.train.row_count,
            holdout.train.row_count,
        )
    )

    assert observed == expected


def test_validation_partition_provenance(
    holdout,
    tuning_result,
):
    for candidate in tuning_result.training.candidates:
        assert candidate.validation.partition_fingerprint == holdout.validation.fingerprint


def test_reserved_test_not_scored(
    holdout,
    monkeypatch,
):
    original_predict = AdvancedPaceModel.predict_partition

    accessed = []

    def guarded_predict(model, partition):
        assert partition.name != "test"

        assert not set(partition.race_keys).intersection(holdout.test.race_keys)

        accessed.append(partition.fingerprint)

        return original_predict(model, partition)

    monkeypatch.setattr(
        AdvancedPaceModel,
        "predict_partition",
        guarded_predict,
    )

    result = AdvancedPaceTuner(make_config()).fit(
        holdout,
        candidates=(
            AdvancedPaceModelConfig(
                kind=AdvancedPaceModelKind.RIDGE,
            ),
        ),
    )

    assert accessed

    assert holdout.test.fingerprint not in accessed

    assert result.payload()["test_evaluated"] is False


def test_test_target_changes_do_not_affect_selection(
    holdout,
):
    candidates = (
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            ridge_alpha=0.1,
        ),
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            ridge_alpha=10.0,
        ),
    )

    tuner = AdvancedPaceTuner(make_config())

    original = tuner.fit(
        holdout,
        candidates=candidates,
    )

    modified = RaceContextChronologicalSplit(
        train=holdout.train,
        validation=holdout.validation,
        test=changed_targets(
            holdout.test,
            20.0,
        ),
    )

    changed = tuner.fit(
        modified,
        candidates=candidates,
    )

    assert original.optimization.payload() == changed.optimization.payload()

    for candidate in original.training.candidates:
        counterpart = changed.training.candidate(candidate.kind)

        assert candidate.validation.payload() == counterpart.validation.payload()

        np.testing.assert_allclose(
            candidate.model.predict_partition(holdout.validation),
            counterpart.model.predict_partition(holdout.validation),
            rtol=0,
            atol=1e-10,
        )


def test_outer_validation_not_used_for_optimization(
    holdout,
):
    candidates = (
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            ridge_alpha=0.1,
        ),
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            ridge_alpha=10.0,
        ),
    )

    tuner = AdvancedPaceTuner(make_config())

    original = tuner.fit(
        holdout,
        candidates=candidates,
    )

    modified = RaceContextChronologicalSplit(
        train=holdout.train,
        validation=changed_targets(
            holdout.validation,
            20.0,
        ),
        test=holdout.test,
    )

    changed = tuner.fit(
        modified,
        candidates=candidates,
    )

    assert original.optimization.payload() == changed.optimization.payload()

    kind = AdvancedPaceModelKind.RIDGE

    assert (
        original.training.candidate(kind).validation.overall.mae_seconds
        != changed.training.candidate(kind).validation.overall.mae_seconds
    )


def test_fold_outside_training_rejected(holdout):
    external_fold = AdvancedPaceOptimizationFold(
        train=holdout.train,
        validation=holdout.validation,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="outside training",
    ):
        AdvancedPaceOptimizer().optimize(
            holdout.train,
            (external_fold,),
        )


def test_modified_fold_targets_rejected(holdout):
    source = convert_folds(holdout)

    original = source[-1]

    modified = AdvancedPaceOptimizationFold(
        train=original.train,
        validation=changed_targets(
            original.validation,
            10.0,
        ),
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="row inventory",
    ):
        AdvancedPaceOptimizer().optimize(
            holdout.train,
            (*source[:-1], modified),
        )


def test_repeated_validation_race_rejected(holdout):
    folds = convert_folds(holdout)

    with pytest.raises(
        AdvancedPaceModelError,
        match="Repeated",
    ):
        AdvancedPaceOptimizer().optimize(
            holdout.train,
            (folds[0], folds[0]),
        )


def test_reversed_folds_rejected(holdout):
    folds = convert_folds(holdout)

    with pytest.raises(
        AdvancedPaceModelError,
        match="out of order",
    ):
        AdvancedPaceOptimizer().optimize(
            holdout.train,
            tuple(reversed(folds)),
        )


def test_insufficient_folds_rejected(holdout):
    folds = convert_folds(holdout)

    with pytest.raises(
        AdvancedPaceModelError,
        match="fold count",
    ):
        AdvancedPaceOptimizer().optimize(
            holdout.train,
            folds[:1],
        )


def test_budget_rejected_before_fit(
    holdout,
    monkeypatch,
):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("Model fitting started despite exceeded budget.")

    monkeypatch.setattr(
        AdvancedPaceModel,
        "fit",
        unexpected_fit,
    )

    config = AdvancedPaceSearchConfig(
        maximum_candidates_per_model=2,
        maximum_folds=2,
        maximum_total_fits=1,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="budget exceeded",
    ):
        AdvancedPaceOptimizer(config).optimize(
            holdout.train,
            convert_folds(holdout),
            candidates=(
                AdvancedPaceModelConfig(
                    kind=AdvancedPaceModelKind.RIDGE,
                ),
            ),
        )


def test_baseline_optimization_rejected(holdout):
    with pytest.raises(
        AdvancedPaceModelError,
        match="Only learned",
    ):
        AdvancedPaceOptimizer().optimize(
            holdout.train,
            convert_folds(holdout),
            candidates=(
                AdvancedPaceModelConfig(
                    kind=AdvancedPaceModelKind.LAST_LAP,
                ),
            ),
        )


def test_baselines_can_be_disabled(holdout):
    config = replace(
        make_config(),
        include_baselines=False,
    )

    result = AdvancedPaceTuner(config).fit(
        holdout,
        candidates=(
            AdvancedPaceModelConfig(
                kind=AdvancedPaceModelKind.RIDGE,
            ),
        ),
    )

    assert result.refitted_model_count == 1
    assert result.learned_refit_count == 1


def test_custom_cross_validation(holdout):
    config = AdvancedPaceTuningConfig(
        search=AdvancedPaceSearchConfig(
            maximum_folds=2,
            maximum_candidates_per_model=1,
        ),
        cross_validation=RaceContextCrossValidationConfig(
            minimum_train_races=4,
            validation_races=2,
            step_races=2,
        ),
        include_baselines=False,
    )

    result = AdvancedPaceTuner(config).fit(
        holdout,
        candidates=(
            AdvancedPaceModelConfig(
                kind=AdvancedPaceModelKind.RIDGE,
            ),
        ),
    )

    assert result.available_fold_count == 2

    assert result.selected_fold_count == 2

    for score in result.optimization.scores:
        assert all(fold.validation_races == 2 for fold in score.folds)


def test_deterministic_optimization(holdout):
    candidates = (
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            ridge_alpha=0.1,
        ),
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            ridge_alpha=10.0,
        ),
    )

    tuner = AdvancedPaceTuner(make_config())

    first = tuner.fit(
        holdout,
        candidates=candidates,
    )

    second = tuner.fit(
        holdout,
        candidates=candidates,
    )

    assert first.optimization.payload() == second.optimization.payload()

    assert first.fingerprint == second.fingerprint


def test_result_fingerprint(tuning_result):
    assert len(tuning_result.fingerprint) == 64

    assert tuning_result.fingerprint == tuning_result.fingerprint


def test_result_payload(tuning_result):
    payload = tuning_result.payload()

    assert payload["optimization_fit_count"] == 16

    assert payload["refitted_model_count"] == 6

    assert payload["total_learned_fit_count"] == 20

    assert payload["test_evaluated"] is False
