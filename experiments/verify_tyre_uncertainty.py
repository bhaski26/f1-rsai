"""Verify conformal tyre uncertainty and competitive-life sensitivity."""

from pathlib import Path

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_life_estimator import (
    TyreLifeEstimator,
)
from f1_rsai.modeling.tyre_life_uncertainty import (
    competitive_life_sensitivity,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)
from f1_rsai.modeling.tyre_uncertainty_calibration import (
    TyreUncertaintyCalibrator,
    degradation_interval,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreCalibrationDataset,
    TyreCalibrationObservation,
    TyreUncertaintyConfig,
    TyreUncertaintyStatus,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

ADJUSTED_DIGEST = "e3a9234f13b856ba7ab182c646432c2238" "e03e07e3330971c6b0f3bbbef46957"

HARD = TyreDegradationCompound.HARD
SOFT = TyreDegradationCompound.SOFT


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
    print("TYRE UNCERTAINTY VERIFICATION")
    print("=" * 72)

    curve = TyreDegradationCurve(
        kind=TyreDegradationModelKind.LINEAR,
        linear_rate_seconds_per_lap=0.1,
    )

    model_digest = curve.fingerprint

    synthetic_rows = tuple(
        TyreCalibrationObservation(
            season=2024,
            round_number=round_number,
            driver_id="synthetic_driver",
            stint_number=1,
            race_lap=lap,
            compound=HARD,
            observed_degradation_seconds=(1.0 + round_number / 100),
            predicted_degradation_seconds=1.0,
            model_fingerprint=model_digest,
        )
        for round_number in range(1, 21)
        for lap in range(1, 11)
    )

    synthetic_dataset = TyreCalibrationDataset(
        model_fingerprint=model_digest,
        source_dataset_fingerprint="a" * 64,
        training_races=((2023, 22),),
        observations=synthetic_rows,
    )

    calibrator = TyreUncertaintyCalibrator()

    calibration = calibrator.fit(synthetic_dataset)

    check(
        synthetic_dataset.race_count == 20,
        "Synthetic calibration race inventory",
    )

    check(
        synthetic_dataset.observation_count == 200,
        "Synthetic calibration observation inventory",
    )

    check(
        calibration.pooled.status == TyreUncertaintyStatus.CALIBRATED,
        "Finite pooled calibration available",
    )

    check(
        calibration.pooled.conformal_rank == 19,
        "Exact finite-sample conformal rank",
    )

    radius = calibration.pooled.radius_seconds

    check(
        radius is not None and abs(radius - 0.19) < 1e-12,
        "Exact race-grouped conformal radius",
    )

    check(
        calibration.estimate_for(HARD).status == TyreUncertaintyStatus.CALIBRATED,
        "Compound-specific calibration available",
    )

    check(
        calibration.estimate_for(SOFT).status == TyreUncertaintyStatus.POOLED_FALLBACK,
        "Sparse compound uses explicit pooled fallback",
    )

    check(
        calibration == calibrator.fit(synthetic_dataset),
        "Deterministic calibration",
    )

    interval = degradation_interval(
        calibration,
        HARD,
        prediction_seconds=2.0,
        model_fingerprint=model_digest,
    )

    check(
        interval.lower_seconds is not None and abs(interval.lower_seconds - 1.81) < 1e-12,
        "Synthetic degradation lower bound",
    )

    check(
        interval.upper_seconds is not None and abs(interval.upper_seconds - 2.19) < 1e-12,
        "Synthetic degradation upper bound",
    )

    life = TyreLifeEstimator().estimate(
        curve,
        current_age_laps=10,
        reference_age_laps=5,
        observed_minimum_age_laps=3,
        observed_maximum_age_laps=50,
    )

    sensitivity = competitive_life_sensitivity(
        life,
        calibration,
        HARD,
        model_fingerprint=model_digest,
    )

    check(
        sensitivity.nominal_competitive_laps == 19,
        "Nominal competitive life preserved",
    )

    check(
        sensitivity.conservative_competitive_laps == 16,
        "Conservative degradation scenario",
    )

    check(
        sensitivity.optimistic_competitive_laps == 20,
        "Optimistic scenario respects forecast inventory",
    )

    check(
        sensitivity.optimistic_censored,
        "Optimistic scenario censoring preserved",
    )

    print()
    print("SYNTHETIC UNCERTAINTY SCENARIO")
    print("-" * 72)
    print("Calibration races:", synthetic_dataset.race_count)
    print("Nominal coverage:", interval.nominal_coverage)
    print("Conformal radius:", radius)
    print("Prediction:", interval.prediction_seconds)
    print("Lower bound:", interval.lower_seconds)
    print("Upper bound:", interval.upper_seconds)
    print("Nominal life:", sensitivity.nominal_competitive_laps)
    print(
        "Conservative life:",
        sensitivity.conservative_competitive_laps,
    )
    print(
        "Optimistic life:",
        sensitivity.optimistic_competitive_laps,
    )
    print("Optimistic censored:", sensitivity.optimistic_censored)

    strict = TyreUncertaintyCalibrator(
        TyreUncertaintyConfig(
            miscoverage=0.01,
        )
    ).fit(synthetic_dataset)

    check(
        strict.pooled.radius_seconds is None,
        "Unsupported finite-sample coverage rejected",
    )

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
        "Historical evidence remains single-race",
    )

    historical_races = tuple(
        sorted({row.observation.identity.race_key for row in adjusted.observations})
    )

    historical_row = adjusted.observations[0]
    identity = historical_row.observation.identity

    # Deliberately construct a forbidden overlapping
    # calibration candidate to verify rejection.
    overlapping_row = TyreCalibrationObservation(
        season=identity.season,
        round_number=identity.round_number,
        driver_id=identity.driver_id,
        stint_number=identity.stint_number,
        race_lap=historical_row.observation.race_lap,
        compound=historical_row.observation.compound,
        observed_degradation_seconds=(historical_row.adjusted_pace_change_seconds),
        predicted_degradation_seconds=0.0,
        model_fingerprint=model_digest,
    )

    overlap_rejected = False

    try:
        TyreCalibrationDataset(
            model_fingerprint=model_digest,
            source_dataset_fingerprint=adjusted.fingerprint,
            training_races=historical_races,
            observations=(overlapping_row,),
        )
    except TyreDegradationError as error:
        if "overlap" not in str(error):
            raise

        overlap_rejected = True

    check(
        overlap_rejected,
        "Historical training-calibration overlap rejected",
    )

    unavailable_dataset = TyreCalibrationDataset(
        model_fingerprint=model_digest,
        source_dataset_fingerprint=adjusted.fingerprint,
        training_races=historical_races,
        observations=(),
    )

    unavailable = calibrator.fit(unavailable_dataset)

    check(
        unavailable.pooled.radius_seconds is None,
        "No fabricated historical calibration radius",
    )

    check(
        unavailable.pooled.status == TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE,
        "Historical calibration correctly unavailable",
    )

    unavailable_interval = degradation_interval(
        unavailable,
        HARD,
        prediction_seconds=1.0,
        model_fingerprint=model_digest,
    )

    check(
        unavailable_interval.lower_seconds is None and unavailable_interval.upper_seconds is None,
        "Unsupported historical interval has no bounds",
    )

    unavailable_life = competitive_life_sensitivity(
        life,
        unavailable,
        HARD,
        model_fingerprint=model_digest,
    )

    check(
        unavailable_life.conservative_competitive_laps is None
        and unavailable_life.optimistic_competitive_laps is None,
        "Unsupported historical life uncertainty has no bounds",
    )

    check(
        calibration.payload()["historically_validated"] is False,
        "No unsupported historical validation claim",
    )

    check(
        sensitivity.payload()["remaining_life_coverage_calibrated"] is False,
        "No unsupported remaining-life coverage claim",
    )

    check(
        calibration.payload()["deployment_authorized"] is False,
        "Deployment remains unauthorized",
    )

    check(
        adjusted.fingerprint == ADJUSTED_DIGEST,
        "Historical dataset remains unchanged",
    )

    print()
    print(
        "Calibration fingerprint:",
        calibration.fingerprint(),
    )

    print(
        "Life sensitivity fingerprint:",
        sensitivity.fingerprint(),
    )

    print()
    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Finite-sample mathematics verified synthetically.")
    print("Independent historical calibration remains unavailable.")
    print("=" * 72)


if __name__ == "__main__":
    main()
