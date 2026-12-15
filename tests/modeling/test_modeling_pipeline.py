from datetime import UTC, datetime

import numpy as np
import pytest

from f1_rsai.data.canonical import CanonicalLapRecord
from f1_rsai.features.schemas import (
    RACE_PACE_NUMERIC_FEATURE_COLUMNS,
)
from f1_rsai.features.temporal import RacePaceFeatureGenerator
from f1_rsai.modeling.baselines import (
    BaselineKind,
    BaselineRacePaceModel,
)
from f1_rsai.modeling.dataset import (
    ModelingDatasetError,
    RacePaceDatasetBuilder,
)
from f1_rsai.modeling.evaluation import (
    calculate_mae_improvement,
    evaluate_regression,
)
from f1_rsai.modeling.persistence import (
    ModelPersistenceError,
    load_model,
    save_model,
)
from f1_rsai.modeling.prediction import RacePacePredictor
from f1_rsai.modeling.splitting import (
    ChronologicalDatasetSplitter,
    ChronologicalSplitConfig,
)
from f1_rsai.modeling.training import (
    RacePaceRegressor,
    RegressionModelKind,
)


@pytest.fixture
def records():
    return [
        CanonicalLapRecord(
            season=2024,
            round=4,
            driver_id=driver,
            lap_number=lap,
            lap_time_seconds=(95.0 + offset + lap * 0.03 + (lap % 3) * 0.1),
            position=offset + 1,
            source="synthetic",
            source_record_id=f"{driver}:{lap}",
            retrieved_at=datetime(2024, 4, 7, 12, tzinfo=UTC),
        )
        for offset, driver in enumerate(("driver_a", "driver_b", "driver_c"))
        for lap in range(1, 41)
    ]


@pytest.fixture
def training_records(records):
    return RacePaceFeatureGenerator().generate_training_records(records)


@pytest.fixture
def dataset(training_records):
    return RacePaceDatasetBuilder().build(training_records)


@pytest.fixture
def split(dataset):
    return ChronologicalDatasetSplitter().split(dataset)


def test_dataset_dimensions(dataset):
    assert dataset.X.shape == (117, 14)
    assert dataset.y.shape == (117,)
    assert dataset.sample_count == 117
    assert dataset.feature_count == 14


def test_predictor_allowlist(dataset):
    assert dataset.feature_names == RACE_PACE_NUMERIC_FEATURE_COLUMNS
    assert "target_lap_time_seconds" not in dataset.feature_names
    assert "driver_id" not in dataset.feature_names
    assert "retrieved_at" not in dataset.feature_names


def test_dataset_values(dataset):
    assert not np.any(np.isinf(dataset.X))
    assert np.any(np.isnan(dataset.X))
    assert np.all(np.isfinite(dataset.y))
    assert np.all(dataset.y > 0)


def test_dataset_read_only(dataset):
    assert not dataset.X.flags.writeable
    assert not dataset.y.flags.writeable


def test_dataset_order_independence(training_records, dataset):
    reversed_dataset = RacePaceDatasetBuilder().build(list(reversed(training_records)))

    np.testing.assert_array_equal(dataset.X, reversed_dataset.X)

    np.testing.assert_array_equal(dataset.y, reversed_dataset.y)

    assert dataset.identities == reversed_dataset.identities


def test_empty_dataset_rejected():
    with pytest.raises(ModelingDatasetError):
        RacePaceDatasetBuilder().build([])


def test_duplicate_sample_rejected(training_records):
    with pytest.raises(ModelingDatasetError):
        RacePaceDatasetBuilder().build([training_records[0], training_records[0]])


def test_target_alignment(dataset):
    for identity in dataset.identities:
        assert identity.target_lap_number == identity.lap_number + 1


def test_split_complete_partition(dataset, split):
    partitions = (split.train, split.validation, split.test)

    assert sum(part.sample_count for part in partitions) == dataset.sample_count

    identities = [identity for part in partitions for identity in part.identities]

    assert len(identities) == len(set(identities))
    assert set(identities) == set(dataset.identities)


def test_split_chronological_boundaries(split):
    train_laps = [row.target_lap_number for row in split.train.identities]

    validation_laps = [row.target_lap_number for row in split.validation.identities]

    test_laps = [row.target_lap_number for row in split.test.identities]

    assert max(train_laps) < min(validation_laps)
    assert max(validation_laps) < min(test_laps)

    assert max(train_laps) == split.train_end_target_lap
    assert max(validation_laps) == split.validation_end_target_lap


def test_split_preserves_feature_contract(dataset, split):
    for part in (split.train, split.validation, split.test):
        assert part.feature_names == dataset.feature_names
        assert part.feature_schema_version == dataset.feature_schema_version
        assert not part.X.flags.writeable
        assert not part.y.flags.writeable


@pytest.mark.parametrize(
    "fractions",
    [
        (0.0, 0.5, 0.5),
        (-0.1, 0.6, 0.5),
        (0.7, 0.2, 0.2),
        (float("nan"), 0.2, 0.1),
        (float("inf"), 0.2, 0.1),
    ],
)
def test_invalid_split_config(fractions):
    with pytest.raises(ValueError):
        ChronologicalSplitConfig(*fractions)


@pytest.mark.parametrize("kind", list(BaselineKind))
def test_baseline_predictions(kind, split):
    model = BaselineRacePaceModel(kind).fit(split.train)
    predictions = model.predict(split.validation)

    assert predictions.shape == split.validation.y.shape
    assert np.all(np.isfinite(predictions))
    assert np.all(predictions > 0)


def test_last_lap_exact_predictions(split):
    model = BaselineRacePaceModel(BaselineKind.LAST_LAP).fit(split.train)

    index = split.validation.feature_names.index("current_lap_time_seconds")

    np.testing.assert_array_equal(
        model.predict(split.validation),
        split.validation.X[:, index],
    )


def test_rolling_median_fallback(dataset):
    model = BaselineRacePaceModel(BaselineKind.ROLLING_MEDIAN_5).fit(dataset)

    median_index = dataset.feature_names.index("rolling_median_5")

    current_index = dataset.feature_names.index("current_lap_time_seconds")

    missing = np.isnan(dataset.X[:, median_index])

    assert np.any(missing)

    predictions = model.predict(dataset)

    np.testing.assert_array_equal(
        predictions[missing],
        dataset.X[missing, current_index],
    )

    np.testing.assert_array_equal(
        predictions[~missing],
        dataset.X[~missing, median_index],
    )


def test_training_median_uses_training_targets(split):
    model = BaselineRacePaceModel(BaselineKind.TRAINING_MEDIAN).fit(split.train)

    expected = np.median(split.train.y)

    assert np.all(model.predict(split.validation) == expected)


def test_unfitted_baseline_rejected(dataset):
    model = BaselineRacePaceModel(BaselineKind.LAST_LAP)

    with pytest.raises(RuntimeError):
        model.predict(dataset)


@pytest.mark.parametrize("kind", list(RegressionModelKind))
def test_regression_predictions(kind, split):
    model = RacePaceRegressor(kind).fit(split.train)

    predictions = model.predict(split.validation)

    assert predictions.shape == split.validation.y.shape
    assert np.all(np.isfinite(predictions))


@pytest.mark.parametrize("kind", list(RegressionModelKind))
def test_regression_reproducibility(kind, split):
    first = RacePaceRegressor(kind, random_state=42).fit(split.train)

    second = RacePaceRegressor(kind, random_state=42).fit(split.train)

    np.testing.assert_allclose(
        first.predict(split.validation),
        second.predict(split.validation),
        rtol=1e-12,
        atol=1e-12,
    )


def test_unfitted_regressor_rejected(dataset):
    model = RacePaceRegressor(RegressionModelKind.RIDGE)

    with pytest.raises(RuntimeError):
        model.predict(dataset)


def test_perfect_regression_metrics():
    actual = np.array([95.0, 96.0, 97.0])

    metrics = evaluate_regression(actual, actual)

    assert metrics.sample_count == 3
    assert metrics.mae == 0.0
    assert metrics.rmse == 0.0
    assert metrics.r2 == 1.0
    assert metrics.mean_error == 0.0


def test_known_regression_metrics():
    actual = np.array([95.0, 96.0, 97.0])
    predicted = np.array([96.0, 94.0, 100.0])

    metrics = evaluate_regression(actual, predicted)

    assert metrics.mae == pytest.approx(2.0)
    assert metrics.rmse == pytest.approx(np.sqrt(14 / 3))
    assert metrics.median_absolute_error == 2.0
    assert metrics.mean_error == pytest.approx(2 / 3)
    assert metrics.maximum_absolute_error == 3.0
    assert metrics.r2 == pytest.approx(-6.0)


def test_constant_target_r2():
    actual = np.array([95.0, 95.0, 95.0])
    predicted = np.array([96.0, 96.0, 96.0])

    assert evaluate_regression(actual, predicted).r2 is None


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([], []),
        ([95.0], [95.0, 96.0]),
        ([float("nan")], [95.0]),
        ([95.0], [float("inf")]),
        ([0.0], [95.0]),
    ],
)
def test_invalid_evaluation_inputs(actual, predicted):
    with pytest.raises(ValueError):
        evaluate_regression(
            np.asarray(actual, dtype=np.float64),
            np.asarray(predicted, dtype=np.float64),
        )


@pytest.mark.parametrize(
    "baseline,model,expected",
    [
        (2.0, 1.0, 50.0),
        (2.0, 2.0, 0.0),
        (2.0, 3.0, -50.0),
        (0.0, 0.0, None),
    ],
)
def test_mae_improvement(baseline, model, expected):
    assert calculate_mae_improvement(baseline, model) == expected


@pytest.mark.parametrize(
    "kind",
    [
        BaselineKind.LAST_LAP,
        BaselineKind.ROLLING_MEDIAN_5,
        BaselineKind.TRAINING_MEDIAN,
    ],
)
def test_baseline_persistence(kind, split, tmp_path):
    model = BaselineRacePaceModel(kind).fit(split.train)

    destination = tmp_path / "model"

    save_model(
        model,
        destination,
        metadata={"test": True},
    )

    restored = load_model(destination, trusted=True)

    np.testing.assert_array_equal(
        model.predict(split.test),
        restored.predict(split.test),
    )


@pytest.mark.parametrize("kind", list(RegressionModelKind))
def test_regressor_persistence(kind, split, tmp_path):
    model = RacePaceRegressor(kind).fit(split.train)

    destination = tmp_path / "model"

    save_model(model, destination, metadata={})

    restored = load_model(destination, trusted=True)

    np.testing.assert_array_equal(
        model.predict(split.test),
        restored.predict(split.test),
    )


def test_untrusted_artifact_rejected(split, tmp_path):
    model = BaselineRacePaceModel(BaselineKind.LAST_LAP).fit(split.train)

    destination = tmp_path / "model"

    save_model(model, destination, metadata={})

    with pytest.raises(ModelPersistenceError):
        load_model(destination)


def test_model_overwrite_rejected(split, tmp_path):
    model = BaselineRacePaceModel(BaselineKind.LAST_LAP).fit(split.train)

    destination = tmp_path / "model"

    save_model(model, destination, metadata={})

    with pytest.raises(ModelPersistenceError):
        save_model(model, destination, metadata={})


def test_corrupted_model_rejected(split, tmp_path):
    model = BaselineRacePaceModel(BaselineKind.LAST_LAP).fit(split.train)

    destination = tmp_path / "model"

    save_model(model, destination, metadata={})

    with (destination / "model.joblib").open("ab") as file:
        file.write(b"corruption")

    with pytest.raises(
        ModelPersistenceError,
        match="checksum",
    ):
        load_model(destination, trusted=True)


def test_unfitted_model_persistence_rejected(tmp_path):
    model = BaselineRacePaceModel(BaselineKind.LAST_LAP)

    with pytest.raises(ModelPersistenceError):
        save_model(
            model,
            tmp_path / "model",
            metadata={},
        )


@pytest.mark.parametrize(
    "kind",
    [
        BaselineKind.ROLLING_MEDIAN_5,
        RegressionModelKind.RANDOM_FOREST,
    ],
)
def test_target_free_inference(kind, records, split):
    if isinstance(kind, BaselineKind):
        model = BaselineRacePaceModel(kind).fit(split.train)
    else:
        model = RacePaceRegressor(kind).fit(split.train)

    features = RacePaceFeatureGenerator().generate_features(records)

    lookup = {(row.season, row.round, row.driver_id, row.lap_number): row for row in features}

    selected = [
        lookup[
            (
                identity.season,
                identity.round,
                identity.driver_id,
                identity.lap_number,
            )
        ]
        for identity in split.test.identities
    ]

    predictions = RacePacePredictor(model).predict(selected)

    assert len(predictions) == split.test.sample_count

    np.testing.assert_array_equal(
        np.array([row.predicted_lap_time_seconds for row in predictions]),
        model.predict(split.test),
    )

    for prediction, identity in zip(
        predictions,
        split.test.identities,
        strict=True,
    ):
        assert prediction.driver_id == identity.driver_id
        assert prediction.target_lap_number == identity.target_lap_number
        assert prediction.model_name == kind.value


def test_inference_without_future_observation(records, split):
    model = BaselineRacePaceModel(BaselineKind.ROLLING_MEDIAN_5).fit(split.train)

    features = RacePaceFeatureGenerator().generate_features(records)

    terminal_features = [row for row in features if row.lap_number == 40]

    predictions = RacePacePredictor(model).predict(terminal_features)

    assert len(predictions) == 3
    assert all(row.target_lap_number == 41 for row in predictions)


def test_duplicate_inference_rejected(records, split):
    model = BaselineRacePaceModel(BaselineKind.LAST_LAP).fit(split.train)

    feature = RacePaceFeatureGenerator().generate_features(records)[0]

    with pytest.raises(ModelingDatasetError):
        RacePacePredictor(model).predict([feature, feature])


def test_empty_inference(split):
    model = BaselineRacePaceModel(BaselineKind.LAST_LAP).fit(split.train)

    assert RacePacePredictor(model).predict([]) == []
