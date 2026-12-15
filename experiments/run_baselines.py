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

records = read_canonical_laps("data/processed/jolpica/2024_4_laps/v1")

training_records = RacePaceFeatureGenerator().generate_training_records(records)

dataset = RacePaceDatasetBuilder().build(training_records)
split = ChronologicalDatasetSplitter().split(dataset)

reference_model = BaselineRacePaceModel(BaselineKind.LAST_LAP).fit(split.train)

reference_metrics = evaluate_regression(
    split.validation.y,
    reference_model.predict(split.validation),
)

results = []

print("=" * 100)
print("F1-RSAI BASELINE RACE PACE MODELING")
print("=" * 100)

print("Training samples:", split.train.sample_count)
print("Validation samples:", split.validation.sample_count)
print("Reserved test samples:", split.test.sample_count)
print("Numerical predictors:", dataset.feature_count)
print()

for kind in BaselineKind:
    model = BaselineRacePaceModel(kind).fit(split.train)

    predictions = model.predict(split.validation)

    metrics = evaluate_regression(
        split.validation.y,
        predictions,
    )

    improvement = calculate_mae_improvement(
        reference_metrics.mae,
        metrics.mae,
    )

    results.append((kind, metrics, improvement))

results.sort(key=lambda item: item[1].mae)

print(
    f"{'Model':<22}"
    f"{'MAE':>10}"
    f"{'RMSE':>10}"
    f"{'Median AE':>12}"
    f"{'R2':>10}"
    f"{'Bias':>10}"
    f"{'Improvement':>14}"
)

print("-" * 100)

for kind, metrics, improvement in results:
    r2 = f"{metrics.r2:.4f}" if metrics.r2 is not None else "N/A"

    improvement_text = f"{improvement:.2f}%" if improvement is not None else "N/A"

    print(
        f"{kind.value:<22}"
        f"{metrics.mae:>10.4f}"
        f"{metrics.rmse:>10.4f}"
        f"{metrics.median_absolute_error:>12.4f}"
        f"{r2:>10}"
        f"{metrics.mean_error:>10.4f}"
        f"{improvement_text:>14}"
    )

best_kind, best_metrics, _ = results[0]

print()
print("Best validation baseline:", best_kind.value)
print(f"Best validation MAE: {best_metrics.mae:.4f} seconds")

print()
print("FIRST RACE PACE PREDICTIONS")
print("-" * 75)

best_model = BaselineRacePaceModel(best_kind).fit(split.train)
predictions = best_model.predict(split.validation)

for identity, actual, predicted in zip(
    split.validation.identities[:10],
    split.validation.y[:10],
    predictions[:10],
    strict=True,
):
    print(
        f"{identity.driver_id:<20}"
        f"Lap {identity.target_lap_number:>2} | "
        f"Actual: {actual:>8.3f}s | "
        f"Predicted: {predicted:>8.3f}s | "
        f"Error: {predicted - actual:>+8.3f}s"
    )

print()
print("Test partition remains reserved.")
print("BASELINE EXPERIMENT: COMPLETED")
