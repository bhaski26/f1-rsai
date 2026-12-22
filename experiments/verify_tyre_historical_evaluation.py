"""Verify chronological tyre evaluation without online acquisition."""

from pathlib import Path

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
    TyreContextConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreStintIdentity,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_feature_contract import (
    TyreFeatureDataset,
    TyrePaceObservation,
)
from f1_rsai.modeling.tyre_historical_evaluation import (
    CANDIDATE_KINDS,
    TyreHistoricalEvaluator,
    select_validation_candidate,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreUncertaintyStatus,
)
from f1_rsai.modeling.tyre_validation_split import (
    TyreValidationSplitConfig,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

ADJUSTED_DIGEST = "e3a9234f13b856ba7ab182c646432c2238" "e03e07e3330971c6b0f3bbbef46957"


def synthetic_dataset() -> AdjustedTyreDataset:
    observations: list[TyrePaceObservation] = []

    compounds = (
        (TyreDegradationCompound.HARD, 0.04),
        (TyreDegradationCompound.MEDIUM, 0.09),
        (TyreDegradationCompound.SOFT, 0.16),
    )

    for round_number in range(1, 25):
        for compound_index, (compound, rate) in enumerate(compounds):
            for driver_index in range(2):
                identity = TyreStintIdentity(
                    season=2024,
                    round_number=round_number,
                    driver_id=(f"S{compound_index}{driver_index}"),
                    stint_number=1,
                )

                reference_age = 3 + driver_index

                for elapsed in range(22):
                    observations.append(
                        TyrePaceObservation(
                            identity=identity,
                            compound=compound,
                            reference_race_lap=10,
                            race_lap=10 + elapsed,
                            reference_age_laps=reference_age,
                            tyre_age_laps=reference_age + elapsed,
                            reference_lap_time_seconds=95.0,
                            lap_time_seconds=(95.0 + elapsed * rate),
                            reference_completed_at_seconds=1000.0,
                            completed_at_seconds=(1000.0 + elapsed * 100.0),
                        )
                    )

    features = TyreFeatureDataset(
        source_dataset_fingerprint="a" * 64,
        extraction_fingerprint="b" * 64,
        configuration_fingerprint="c" * 64,
        observations=tuple(
            sorted(
                observations,
                key=lambda row: row.row_key,
            )
        ),
        feature_rows=(),
        training_rows=(),
    )

    return TyreContextAdjuster(
        TyreContextConfig(
            enable_fuel_adjustment=False,
            enable_track_adjustment=False,
        )
    ).adjust(features)


def main() -> None:
    checks = 0

    def check(
        condition: bool,
        description: str,
    ) -> None:
        nonlocal checks

        if not condition:
            raise AssertionError(description)

        checks += 1
        print(f"PASS: {description}")

    print("=" * 72)
    print("CHRONOLOGICAL TYRE EVALUATION VERIFICATION")
    print("=" * 72)

    synthetic = synthetic_dataset()

    check(
        synthetic.race_count == 24,
        "Synthetic race inventory",
    )

    check(
        synthetic.observation_count == 3168,
        "Synthetic observation inventory",
    )

    evaluator = TyreHistoricalEvaluator()

    result = evaluator.evaluate(synthetic)

    split = result.split

    check(
        len(split.training_races) == 8,
        "Independent training partition",
    )

    check(
        len(split.validation_races) == 3,
        "Independent validation partition",
    )

    check(
        len(split.calibration_races) == 10,
        "Independent calibration partition",
    )

    check(
        len(split.test_races) == 3,
        "Independent test partition",
    )

    check(
        len(set(split.all_races)) == 24,
        "No chronological partition overlap",
    )

    check(
        split.all_races == tuple(sorted(split.all_races)),
        "Strict chronological partition ordering",
    )

    check(
        tuple(candidate.kind for candidate in result.validation_candidates) == CANDIDATE_KINDS,
        "Complete candidate inventory",
    )

    selected = select_validation_candidate(result.validation_candidates)

    check(
        selected.kind == result.selected_kind,
        "Candidate selected exclusively from validation",
    )

    check(
        result.calibration.model_fingerprint == selected.predictions.model_fingerprint,
        "Calibration uses frozen selected model",
    )

    check(
        result.test_evaluation.predictions.model_fingerprint
        == result.calibration.model_fingerprint,
        "Test uses frozen calibrated model",
    )

    check(
        result.calibration.pooled.status == TyreUncertaintyStatus.CALIBRATED,
        "Independent synthetic calibration available",
    )

    check(
        result.test_evaluation.predictions.prediction_coverage == 1.0,
        "Complete supported synthetic test coverage",
    )

    check(
        result.test_evaluation.metrics.race_balanced_rmse_seconds < 1e-5,
        "Synthetic degradation recovered",
    )

    check(
        result.test_evaluation.metrics.observations == 378,
        "Held-out test observation inventory",
    )

    check(
        result.test_evaluation.metrics.races == 3,
        "Held-out test race inventory",
    )

    check(
        result.test_coverage.observations == 378,
        "Calibrated test interval inventory",
    )

    check(
        result.test_coverage.fully_evaluable_races == 3,
        "Complete evaluable test race inventory",
    )

    check(
        result.fingerprint() == evaluator.evaluate(synthetic).fingerprint(),
        "Deterministic chronological evaluation",
    )

    print()
    print("SYNTHETIC VALIDATION CANDIDATES")
    print("-" * 72)

    for candidate in result.validation_candidates:
        print(
            candidate.kind.value,
            "race-balanced RMSE:",
            candidate.metrics.race_balanced_rmse_seconds,
            "coverage:",
            candidate.predictions.prediction_coverage,
        )

    print()
    print("SELECTED CANDIDATE:", result.selected_kind.value)

    print(
        "Test race-balanced RMSE:",
        result.test_evaluation.metrics.race_balanced_rmse_seconds,
    )

    print(
        "Test race-balanced MAE:",
        result.test_evaluation.metrics.race_balanced_mae_seconds,
    )

    print(
        "Zero baseline improvement:",
        result.test_evaluation.metrics.baseline_improvement_fraction,
    )

    print(
        "Calibration radius:",
        result.calibration.pooled.radius_seconds,
    )

    print(
        "Observation interval coverage:",
        result.test_coverage.observation_coverage,
    )

    print(
        "Simultaneous race coverage:",
        result.test_coverage.simultaneous_race_coverage,
    )

    print()
    print("HISTORICAL EVIDENCE")
    print("-" * 72)

    store = CanonicalRaceStore(Path("data/processed/fastf1/canonical"))

    canonical = store.load(CANONICAL_DIGEST)

    extracted = TyreStintExtractor().extract(canonical)

    features = TyreFeatureBuilder().build(extracted)

    adjusted = TyreContextAdjuster().adjust(features)

    check(
        adjusted.fingerprint == ADJUSTED_DIGEST,
        "Historical dataset fingerprint preserved",
    )

    check(
        adjusted.observation_count == 747,
        "Historical observation inventory preserved",
    )

    check(
        adjusted.race_count == 1,
        "Historical race inventory preserved",
    )

    rejected = False

    try:
        evaluator.evaluate(adjusted)

    except TyreDegradationError as error:
        if "Insufficient races" not in str(error):
            raise

        rejected = True
        print("Expected evidence rejection:", error)

    check(
        rejected,
        "Single-race historical evaluation correctly rejected",
    )

    check(
        result.payload()["historical_acceptance_established"] is False,
        "No unsupported historical acceptance claim",
    )

    check(
        result.payload()["deployment_authorized"] is False,
        "Deployment remains unauthorized",
    )

    check(
        adjusted.fingerprint == ADJUSTED_DIGEST,
        "Historical dataset remains unchanged",
    )

    print()
    print(
        "Minimum required races:",
        TyreValidationSplitConfig().minimum_total_races,
    )

    print(
        "Available historical races:",
        adjusted.race_count,
    )

    print(
        "Synthetic evaluation fingerprint:",
        result.fingerprint(),
    )

    print()
    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Chronological evaluation verified synthetically.")
    print("Independent historical evaluation remains unavailable.")
    print("=" * 72)


if __name__ == "__main__":
    main()
