from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from f1_rsai.data.canonical_race import (
    RaceIdentity,
    SessionIdentity,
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
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
    default_advanced_model_configs,
)
from f1_rsai.modeling.advanced_pace_metrics import (
    calculate_advanced_pace_metrics,
    evaluate_advanced_pace_partition,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
    race_balanced_sample_weights,
)
from f1_rsai.modeling.advanced_pace_preprocessing import (
    AdvancedPacePreprocessor,
    validated_feature_array,
)
from f1_rsai.modeling.advanced_pace_training import (
    AdvancedPaceTrainer,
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

            for lap in range(1, 21):
                pace = 90.0 + race_index * 0.2 + driver * 0.3 + lap * 0.08

                elapsed += pace

                features = RaceContextFeatures(
                    lap_number=lap,
                    current_lap_time_seconds=pace,
                    rolling_median_5=(pace - 0.16 if lap >= 5 else None),
                    personal_best_so_far=(pace - (lap - 1) * 0.08),
                    delta_to_person_best=((lap - 1) * 0.08),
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

                target = pace + 0.08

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


def small_config(kind):
    return AdvancedPaceModelConfig(
        kind=kind,
        n_estimators=12,
        max_iter=20,
        max_depth=5,
        min_samples_leaf=3,
    )


@pytest.fixture(scope="module")
def holdout():
    return RaceContextChronologicalSplitter().split(make_dataset())


@pytest.fixture(scope="module")
def training_result(holdout):
    return AdvancedPaceTrainer(tuple(small_config(kind) for kind in AdvancedPaceModelKind)).fit(
        holdout
    )


def test_default_candidate_inventory():
    configs = default_advanced_model_configs()

    assert len(configs) == 6

    assert {config.kind for config in configs} == set(AdvancedPaceModelKind)


@pytest.mark.parametrize(
    "changes",
    [
        {"random_state": -1},
        {"random_state": True},
        {"ridge_alpha": 0},
        {"ridge_alpha": float("nan")},
        {"n_estimators": 0},
        {"max_depth": 0},
        {"min_samples_leaf": 0},
        {"learning_rate": 0},
        {"max_iter": 0},
        {"max_leaf_nodes": 1},
        {"l2_regularization": -1},
        {"race_balanced_weights": 1},
        {"minimum_training_rows": 0},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceModelConfig(
            kind=AdvancedPaceModelKind.RIDGE,
            **changes,
        )


def test_configuration_fingerprint():
    config = small_config(AdvancedPaceModelKind.RIDGE)

    assert config.fingerprint == config.fingerprint

    changed = replace(config, ridge_alpha=20)

    assert changed.fingerprint != config.fingerprint


def test_preprocessing_dimensions(holdout):
    features = holdout.train.matrix().features

    processor = AdvancedPacePreprocessor()

    transformed = processor.fit_transform(features)

    assert transformed.shape == (
        len(features),
        len(RACE_CONTEXT_FEATURE_NAMES) * 2,
    )

    assert np.isfinite(transformed).all()


def test_entirely_missing_feature(holdout):
    processor = AdvancedPacePreprocessor()

    processor.fit(holdout.train.matrix().features)

    state = processor.state

    assert "scheduled_race_progress" in state.entirely_missing_features

    index = RACE_CONTEXT_FEATURE_NAMES.index("scheduled_race_progress")

    assert state.medians[index] == 0.0


def test_missing_indicators(holdout):
    features = holdout.train.matrix().features

    processor = AdvancedPacePreprocessor()

    transformed = processor.fit_transform(features)

    index = RACE_CONTEXT_FEATURE_NAMES.index("scheduled_race_progress")

    width = len(RACE_CONTEXT_FEATURE_NAMES)

    assert np.all(transformed[:, index] == 0)
    assert np.all(transformed[:, index + width] == 1)


def test_unseen_predictor_remains_inactive(holdout):
    processor = AdvancedPacePreprocessor(standardize=True)

    processor.fit(holdout.train.matrix().features)

    validation = holdout.validation.matrix().features.copy()

    original = processor.transform(validation)

    validation["scheduled_race_progress"] = 0.5

    changed = processor.transform(validation)

    np.testing.assert_array_equal(original, changed)


def test_training_only_statistics(holdout):
    processor = AdvancedPacePreprocessor(standardize=True)

    processor.fit(holdout.train.matrix().features)

    original = processor.state

    validation = holdout.validation.matrix().features.copy()

    validation["air_temperature_celsius"] = 1000.0

    processor.transform(validation)

    assert processor.state == original


def test_standardized_predictors(holdout):
    processor = AdvancedPacePreprocessor(standardize=True)

    transformed = processor.fit_transform(holdout.train.matrix().features)

    index = RACE_CONTEXT_FEATURE_NAMES.index("current_lap_time_seconds")

    assert np.mean(transformed[:, index]) == pytest.approx(0, abs=1e-10)

    assert np.std(transformed[:, index]) == pytest.approx(1)


def test_preprocessor_refit_rejected(holdout):
    features = holdout.train.matrix().features

    processor = AdvancedPacePreprocessor()
    processor.fit(features)

    with pytest.raises(
        AdvancedPaceModelError,
        match="already fitted",
    ):
        processor.fit(features)


def test_unfitted_preprocessor(holdout):
    processor = AdvancedPacePreprocessor()

    with pytest.raises(
        AdvancedPaceModelError,
        match="not been fitted",
    ):
        processor.transform(holdout.train.matrix().features)


def test_empty_preprocessing_fit(holdout):
    processor = AdvancedPacePreprocessor()

    with pytest.raises(
        AdvancedPaceModelError,
        match="empty data",
    ):
        processor.fit(holdout.train.matrix().features.iloc[:0])


def test_feature_schema_rejected(holdout):
    features = holdout.train.matrix().features

    modified = features.drop(columns=["lap_number"])

    with pytest.raises(
        AdvancedPaceModelError,
        match="predictor schema",
    ):
        validated_feature_array(modified)


def test_feature_order_rejected(holdout):
    features = holdout.train.matrix().features

    modified = features[list(reversed(features.columns))]

    with pytest.raises(
        AdvancedPaceModelError,
        match="predictor schema",
    ):
        validated_feature_array(modified)


def test_infinite_features_rejected(holdout):
    features = holdout.train.matrix().features.copy()

    features["lap_number"] = np.inf

    with pytest.raises(
        AdvancedPaceModelError,
        match="Infinite",
    ):
        validated_feature_array(features)


def test_race_balanced_weights():
    identities = pd.DataFrame(
        {
            "season": [2023] * 6,
            "round_number": [1, 1, 2, 2, 2, 2],
        }
    )

    weights = race_balanced_sample_weights(identities)

    assert weights[:2].sum() == pytest.approx(3)
    assert weights[2:].sum() == pytest.approx(3)
    assert weights.mean() == pytest.approx(1)


@pytest.mark.parametrize(
    "round_number",
    [0, -1, 1.5, float("nan"), float("inf")],
)
def test_invalid_weight_identity(round_number):
    identities = pd.DataFrame(
        {
            "season": [2023],
            "round_number": [round_number],
        }
    )

    with pytest.raises(AdvancedPaceModelError):
        race_balanced_sample_weights(identities)


def test_empty_weight_inventory():
    identities = pd.DataFrame(columns=["season", "round_number"])

    with pytest.raises(AdvancedPaceModelError):
        race_balanced_sample_weights(identities)


def test_missing_weight_identity_columns():
    with pytest.raises(AdvancedPaceModelError):
        race_balanced_sample_weights(pd.DataFrame({"driver_id": ["driver_1"]}))


def test_candidate_count(training_result):
    assert training_result.candidate_count == 6


@pytest.mark.parametrize(
    "kind",
    list(AdvancedPaceModelKind),
)
def test_all_models_predict(
    holdout,
    training_result,
    kind,
):
    candidate = training_result.candidate(kind)

    predictions = candidate.model.predict_partition(holdout.validation)

    assert predictions.shape == (holdout.validation.row_count,)

    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


@pytest.mark.parametrize(
    "kind",
    list(AdvancedPaceModelKind),
)
def test_model_training_provenance(
    holdout,
    training_result,
    kind,
):
    summary = training_result.candidate(kind).model.fit_summary

    assert summary.training_partition_fingerprint == holdout.train.fingerprint

    assert summary.training_rows == holdout.train.row_count
    assert summary.training_races == holdout.train.race_count


def test_last_lap_baseline(
    holdout,
    training_result,
):
    model = training_result.candidate(AdvancedPaceModelKind.LAST_LAP).model

    matrix = holdout.validation.matrix()

    np.testing.assert_array_equal(
        model.predict(matrix.features),
        matrix.features["current_lap_time_seconds"].to_numpy(),
    )


def test_rolling_median_fallback(
    holdout,
    training_result,
):
    model = training_result.candidate(AdvancedPaceModelKind.ROLLING_MEDIAN).model

    matrix = holdout.validation.matrix()

    expected = matrix.features["rolling_median_5"].fillna(
        matrix.features["current_lap_time_seconds"]
    )

    np.testing.assert_array_equal(
        model.predict(matrix.features),
        expected.to_numpy(),
    )


@pytest.mark.parametrize(
    "partition_name",
    ["validation", "test"],
)
def test_nontraining_fit_rejected(
    holdout,
    partition_name,
):
    model = AdvancedPaceModel(small_config(AdvancedPaceModelKind.RIDGE))

    with pytest.raises(
        AdvancedPaceModelError,
        match="training partition",
    ):
        model.fit(getattr(holdout, partition_name))


def test_unfitted_model_rejected(holdout):
    model = AdvancedPaceModel(small_config(AdvancedPaceModelKind.RIDGE))

    with pytest.raises(
        AdvancedPaceModelError,
        match="not been fitted",
    ):
        model.predict_partition(holdout.validation)


def test_model_refit_rejected(holdout):
    model = AdvancedPaceModel(small_config(AdvancedPaceModelKind.RIDGE)).fit(holdout.train)

    with pytest.raises(
        AdvancedPaceModelError,
        match="already fitted",
    ):
        model.fit(holdout.train)


def test_minimum_training_rows(holdout):
    config = AdvancedPaceModelConfig(
        kind=AdvancedPaceModelKind.RIDGE,
        minimum_training_rows=10000,
    )

    with pytest.raises(
        AdvancedPaceModelError,
        match="Insufficient training rows",
    ):
        AdvancedPaceModel(config).fit(holdout.train)


def test_empty_prediction(
    holdout,
    training_result,
):
    model = training_result.candidate(AdvancedPaceModelKind.RIDGE).model

    features = holdout.validation.matrix().features.iloc[:0]

    assert model.predict(features).shape == (0,)


@pytest.mark.parametrize(
    "kind",
    [
        AdvancedPaceModelKind.RIDGE,
        AdvancedPaceModelKind.RANDOM_FOREST,
        AdvancedPaceModelKind.EXTRA_TREES,
        AdvancedPaceModelKind.HIST_GRADIENT_BOOSTING,
    ],
)
def test_deterministic_models(holdout, kind):
    config = small_config(kind)

    first = AdvancedPaceModel(config).fit(holdout.train)
    second = AdvancedPaceModel(config).fit(holdout.train)

    np.testing.assert_allclose(
        first.predict_partition(holdout.validation),
        second.predict_partition(holdout.validation),
        rtol=0,
        atol=1e-10,
    )


def test_prediction_does_not_update_state(
    holdout,
    training_result,
):
    model = training_result.candidate(AdvancedPaceModelKind.RIDGE).model

    original = model.preprocessing_state

    model.predict_partition(holdout.validation)

    assert model.preprocessing_state == original


@pytest.mark.parametrize(
    "invalid_value",
    [0, -1, float("nan")],
)
def test_invalid_current_lap_prediction(
    holdout,
    training_result,
    invalid_value,
):
    model = training_result.candidate(AdvancedPaceModelKind.RIDGE).model

    features = holdout.validation.matrix().features.copy()

    features["current_lap_time_seconds"] = invalid_value

    with pytest.raises(AdvancedPaceModelError):
        model.predict(features)


def test_metric_calculation():
    actual = np.asarray([90.0, 92.0, 94.0])
    predicted = np.asarray([91.0, 91.0, 95.0])

    metrics = calculate_advanced_pace_metrics(
        actual,
        predicted,
    )

    assert metrics.mae_seconds == pytest.approx(1)
    assert metrics.rmse_seconds == pytest.approx(1)

    assert metrics.mean_error_seconds == pytest.approx(1 / 3)

    assert metrics.r2 == pytest.approx(0.625)


def test_constant_target_r2():
    actual = np.asarray([90.0, 90.0])

    metrics = calculate_advanced_pace_metrics(
        actual,
        actual,
    )

    assert metrics.r2 is None
    assert metrics.mae_seconds == 0


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        ([], []),
        ([90], [90, 91]),
        ([90], [float("nan")]),
        ([90], [float("inf")]),
        ([90], [0]),
        ([-90], [90]),
        ([90], [1e308]),
    ],
)
def test_invalid_metric_inputs(actual, predicted):
    with pytest.raises(AdvancedPaceModelError):
        calculate_advanced_pace_metrics(
            np.asarray(actual, dtype=float),
            np.asarray(predicted, dtype=float),
        )


def test_race_macro_metrics(
    holdout,
    training_result,
):
    model = training_result.candidate(AdvancedPaceModelKind.LAST_LAP).model

    predictions = model.predict_partition(holdout.validation)

    evaluation = evaluate_advanced_pace_partition(
        holdout.validation,
        predictions,
    )

    assert evaluation.race_count == 1

    assert evaluation.macro_mae_seconds == evaluation.overall.mae_seconds


def test_validation_ranking(training_result):
    ranked = training_result.validation_ranking()

    scores = [candidate.validation.macro_mae_seconds for candidate in ranked]

    assert scores == sorted(scores)


def test_final_test_not_evaluated(
    holdout,
    training_result,
):
    assert training_result.payload()["test_evaluated"] is False

    for candidate in training_result.candidates:
        assert candidate.validation.partition_fingerprint == holdout.validation.fingerprint


def test_empty_candidate_inventory():
    with pytest.raises(
        AdvancedPaceModelError,
        match="At least one",
    ):
        AdvancedPaceTrainer(())


def test_duplicate_candidates():
    config = small_config(AdvancedPaceModelKind.RIDGE)

    with pytest.raises(
        AdvancedPaceModelError,
        match="Duplicate",
    ):
        AdvancedPaceTrainer((config, config))
