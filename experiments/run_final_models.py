from dataclasses import asdict
from pathlib import Path

import numpy as np

from f1_rsai.data.persistence.parquet import read_canonical_laps
from f1_rsai.features.temporal import RacePaceFeatureGenerator
from f1_rsai.modeling.baselines import (
    BaselineKind,
    BaselineRacePaceModel,
)
from f1_rsai.modeling.dataset import RacePaceDatasetBuilder
from f1_rsai.modeling.evaluation import (
    calculate_mae_improvement,
    evaluate_regression,
)
from f1_rsai.modeling.persistence import load_model, save_model
from f1_rsai.modeling.prediction import RacePacePredictor
from f1_rsai.modeling.splitting import ChronologicalDatasetSplitter
from f1_rsai.modeling.training import (
    RacePaceRegressor,
    RegressionModelKind,
)

source = "data/processed/jolpica/2024_4_laps/v1"

records = read_canonical_laps(source)
generator = RacePaceFeatureGenerator()

training_records = generator.generate_training_records(records)

dataset = RacePaceDatasetBuilder().build(training_records)
split = ChronologicalDatasetSplitter().split(dataset)

models = {
    "reference": BaselineRacePaceModel(BaselineKind.LAST_LAP).fit(split.train),
    "champion": BaselineRacePaceModel(BaselineKind.ROLLING_MEDIAN_5).fit(split.train),
    "challenger": RacePaceRegressor(
        RegressionModelKind.RANDOM_FOREST,
        random_state=42,
    ).fit(split.train),
}

reference_metrics = evaluate_regression(
    split.test.y,
    models["reference"].predict(split.test),
)

output_root = Path("data/processed/models/race_pace/2024_4/v1")

features = generator.generate_features(records)

feature_lookup = {
    (
        row.season,
        row.round,
        row.driver_id,
        row.lap_number,
    ): row
    for row in features
}

test_features = [
    feature_lookup[
        (
            identity.season,
            identity.round,
            identity.driver_id,
            identity.lap_number,
        )
    ]
    for identity in split.test.identities
]

print("=" * 100)
print("F1-RSAI FINAL HELD-OUT MODEL EVALUATION")
print("=" * 100)

print("Training samples:", split.train.sample_count)
print("Validation samples:", split.validation.sample_count)
print("Test samples:", split.test.sample_count)
print("Test target laps: 45-53")
print()

for role, model in models.items():
    predictions = model.predict(split.test)

    assert np.all(np.isfinite(predictions))
    assert np.all(predictions > 0)

    validation_metrics = evaluate_regression(
        split.validation.y,
        model.predict(split.validation),
    )

    metrics = evaluate_regression(
        split.test.y,
        predictions,
    )

    improvement = calculate_mae_improvement(
        reference_metrics.mae,
        metrics.mae,
    )

    print(f"Role: {role}")
    print(f"Model: {model.kind.value}")
    print(f"MAE: {metrics.mae:.4f}s")
    print(f"RMSE: {metrics.rmse:.4f}s")
    print(f"Median AE: {metrics.median_absolute_error:.4f}s")
    print(f"R2: {metrics.r2}")
    print(f"Bias: {metrics.mean_error:.4f}s")
    print(f"Improvement vs last lap: {improvement:.2f}%")

    artifact_dir = output_root / role

    save_model(
        model,
        artifact_dir,
        metadata={
            "role": role,
            "source_dataset": source,
            "training_samples": split.train.sample_count,
            "validation_samples": split.validation.sample_count,
            "test_samples": split.test.sample_count,
            "train_end_target_lap": split.train_end_target_lap,
            "validation_end_target_lap": (split.validation_end_target_lap),
            "validation_metrics": asdict(validation_metrics),
            "test_metrics": asdict(metrics),
        },
    )

    restored = load_model(
        artifact_dir,
        trusted=True,
    )

    restored_predictions = restored.predict(split.test)

    np.testing.assert_array_equal(
        predictions,
        restored_predictions,
    )

    inference = RacePacePredictor(restored).predict(test_features)

    inference_values = np.asarray(
        [row.predicted_lap_time_seconds for row in inference],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(
        predictions,
        inference_values,
    )

    print("Persistence round-trip: PASSED")
    print("Target-free inference: PASSED")
    print("Artifact:", artifact_dir)
    print("-" * 100)

print()
print("FINAL MODEL EXPERIMENT: COMPLETED")
