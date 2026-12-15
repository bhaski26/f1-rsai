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
from f1_rsai.modeling.splitting import ChronologicalDatasetSplitter
from f1_rsai.modeling.training import (
    RacePaceRegressor,
    RegressionModelKind,
)

records = read_canonical_laps("data/processed/jolpica/2024_4_laps/v1")

training_records = RacePaceFeatureGenerator().generate_training_records(records)

dataset = RacePaceDatasetBuilder().build(training_records)
split = ChronologicalDatasetSplitter().split(dataset)

reference = BaselineRacePaceModel(BaselineKind.ROLLING_MEDIAN_5).fit(split.train)

reference_metrics = evaluate_regression(
    split.validation.y,
    reference.predict(split.validation),
)

results = []

print("=" * 110)
print("F1-RSAI MACHINE LEARNING MODEL COMPARISON")
print("=" * 110)

print("Training samples:", split.train.sample_count)
print("Validation samples:", split.validation.sample_count)
print("Reserved test samples:", split.test.sample_count)
print("Numerical predictors:", dataset.feature_count)
print("Random seed: 42")
print()

for kind in BaselineKind:
    model = BaselineRacePaceModel(kind).fit(split.train)
    predictions = model.predict(split.validation)

    metrics = evaluate_regression(
        split.validation.y,
        predictions,
    )

    results.append(
        (
            kind.value,
            "baseline",
            metrics,
            int(np.sum(predictions <= 0)),
        )
    )

for kind in RegressionModelKind:
    print(f"Training {kind.value}...")

    model = RacePaceRegressor(
        kind,
        random_state=42,
    ).fit(split.train)

    predictions = model.predict(split.validation)

    metrics = evaluate_regression(
        split.validation.y,
        predictions,
    )

    results.append(
        (
            kind.value,
            "machine_learning",
            metrics,
            int(np.sum(predictions <= 0)),
        )
    )

results.sort(key=lambda item: item[2].mae)

print()
print("VALIDATION PERFORMANCE")
print("-" * 110)

print(
    f"{'Model':<26}"
    f"{'MAE':>10}"
    f"{'RMSE':>10}"
    f"{'Median AE':>12}"
    f"{'R2':>10}"
    f"{'Bias':>10}"
    f"{'Improvement':>14}"
    f"{'Invalid':>10}"
)

print("-" * 110)

for name, category, metrics, invalid in results:
    improvement = calculate_mae_improvement(
        reference_metrics.mae,
        metrics.mae,
    )

    improvement_text = f"{improvement:.2f}%" if improvement is not None else "N/A"

    r2 = f"{metrics.r2:.4f}" if metrics.r2 is not None else "N/A"

    print(
        f"{name:<26}"
        f"{metrics.mae:>10.4f}"
        f"{metrics.rmse:>10.4f}"
        f"{metrics.median_absolute_error:>12.4f}"
        f"{r2:>10}"
        f"{metrics.mean_error:>10.4f}"
        f"{improvement_text:>14}"
        f"{invalid:>10}"
    )

best = next(result for result in results if result[3] == 0)

best_ml = next(result for result in results if result[1] == "machine_learning")

print()
print("=" * 110)
print("MODEL COMPARISON SUMMARY")
print("=" * 110)

print("Models evaluated:", len(results))
print("Best eligible overall model:", best[0])
print(f"Best overall MAE: {best[2].mae:.4f}s")
print("Best ML model by MAE:", best_ml[0])
print(f"Best ML MAE: {best_ml[2].mae:.4f}s")
print("Best ML invalid predictions:", best_ml[3])
print(f"Reference baseline MAE: {reference_metrics.mae:.4f}s")

improvement = calculate_mae_improvement(
    reference_metrics.mae,
    best_ml[2].mae,
)

if improvement is not None:
    print(f"ML improvement over best baseline: {improvement:.2f}%")

if best_ml[2].mae < reference_metrics.mae and best_ml[3] == 0:
    print("RESULT: Machine learning outperformed the best baseline.")
else:
    print("RESULT: Best baseline remains the preferred benchmark.")

print()
print("Test partition remains reserved.")
print("MODEL COMPARISON: COMPLETED")
