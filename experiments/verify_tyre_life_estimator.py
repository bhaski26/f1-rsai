"""Offline verification of remaining competitive tyre life."""

from pathlib import Path

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_compound_model import (
    TyreCompoundFitConfig,
    TyreCompoundModel,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCurve,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_life_contract import (
    TyreLifeConfig,
    TyreLifeLimitReason,
    TyreLifeStatus,
)
from f1_rsai.modeling.tyre_life_estimator import (
    TyreLifeEstimator,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearFitConfig,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

ADJUSTED_DIGEST = "e3a9234f13b856ba7ab182c646432c2238" "e03e07e3330971c6b0f3bbbef46957"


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
    print("REMAINING COMPETITIVE TYRE LIFE VERIFICATION")
    print("=" * 72)

    estimator = TyreLifeEstimator()

    synthetic_curve = TyreDegradationCurve(
        kind=TyreDegradationModelKind.LINEAR,
        linear_rate_seconds_per_lap=0.1,
    )

    synthetic = estimator.estimate(
        synthetic_curve,
        current_age_laps=10,
        reference_age_laps=5,
        observed_minimum_age_laps=3,
        observed_maximum_age_laps=50,
    )

    check(
        synthetic.status == TyreLifeStatus.THRESHOLD_PREDICTED,
        "Synthetic threshold crossing established",
    )

    check(
        synthetic.first_threshold_crossing_laps == 20,
        "Exact synthetic threshold crossing",
    )

    check(
        synthetic.remaining_competitive_laps == 19,
        "Competitive lap count excludes crossing lap",
    )

    check(
        synthetic.limiting_reasons == (TyreLifeLimitReason.ADDITIONAL_DEGRADATION,),
        "Synthetic limiting reason",
    )

    check(
        synthetic.forecast[-1].threshold_reached,
        "Forecast terminates at first crossing",
    )

    censored = estimator.estimate(
        synthetic_curve,
        current_age_laps=10,
        reference_age_laps=5,
        observed_minimum_age_laps=3,
        observed_maximum_age_laps=15,
    )

    check(
        censored.status == TyreLifeStatus.HORIZON_CENSORED,
        "Observed-domain censoring",
    )

    check(
        censored.remaining_competitive_laps == 5,
        "Censored lower bound",
    )

    check(
        censored.first_threshold_crossing_laps is None,
        "No fabricated threshold crossing",
    )

    check(
        censored.is_lower_bound,
        "Censored result explicitly identified",
    )

    store = CanonicalRaceStore(Path("data/processed/fastf1/canonical"))

    canonical = store.load(CANONICAL_DIGEST)

    extracted = TyreStintExtractor().extract(canonical)

    features = TyreFeatureBuilder().build(extracted)

    dataset = TyreContextAdjuster().adjust(features)

    check(
        dataset.fingerprint == ADJUSTED_DIGEST,
        "Historical dataset fingerprint preserved",
    )

    check(
        dataset.observation_count == 747,
        "Historical observation inventory",
    )

    configuration = TyreCompoundFitConfig(
        linear_configuration=TyreLinearFitConfig(
            minimum_training_races=1,
        )
    )

    fitted = TyreCompoundModel(configuration).fit(dataset)

    print()
    print("HISTORICAL COMPETITIVE LIFE SCENARIOS")
    print("-" * 72)

    evaluated = 0

    for compound_estimate in fitted.estimates:
        if compound_estimate.fit is None:
            raise AssertionError("Expected exploratory compound fit.")

        summary = compound_estimate.fit.summary

        reference_age = summary.minimum_observed_age_laps

        current_age = min(
            reference_age + 5,
            summary.maximum_observed_age_laps,
        )

        result = estimator.estimate(
            compound_estimate.curve,
            current_age_laps=current_age,
            reference_age_laps=reference_age,
            observed_minimum_age_laps=(summary.minimum_observed_age_laps),
            observed_maximum_age_laps=(summary.maximum_observed_age_laps),
        )

        repeated = estimator.estimate(
            compound_estimate.curve,
            current_age_laps=current_age,
            reference_age_laps=reference_age,
            observed_minimum_age_laps=(summary.minimum_observed_age_laps),
            observed_maximum_age_laps=(summary.maximum_observed_age_laps),
        )

        name = compound_estimate.compound.value

        check(
            result == repeated,
            f"{name}: deterministic estimate",
        )

        check(
            result.fingerprint() == repeated.fingerprint(),
            f"{name}: deterministic fingerprint",
        )

        check(
            bool(result.forecast),
            f"{name}: supported forecast available",
        )

        check(
            not result.extrapolated,
            f"{name}: no unauthorized extrapolation",
        )

        check(
            all(
                point.tyre_age_laps <= summary.maximum_observed_age_laps
                for point in result.forecast
            ),
            f"{name}: observed age domain respected",
        )

        check(
            result.curve_fingerprint == compound_estimate.curve.fingerprint,
            f"{name}: curve provenance",
        )

        check(
            result.remaining_competitive_laps >= 0,
            f"{name}: nonnegative competitive life",
        )

        check(
            result.payload()["historically_validated"] is False,
            f"{name}: no unsupported validation claim",
        )

        print()
        print("Compound:", name)
        print("Fit status:", compound_estimate.status.value)
        print("Reference age:", reference_age)
        print("Current age:", current_age)
        print(
            "Degradation rate:",
            compound_estimate.fit.rate_seconds_per_lap,
        )
        print("Life status:", result.status.value)
        print(
            "Competitive laps:",
            result.remaining_competitive_laps,
        )
        print(
            "First threshold crossing:",
            result.first_threshold_crossing_laps,
        )
        print("Lower bound:", result.is_lower_bound)
        print(
            "Limiting reasons:",
            [reason.value for reason in result.limiting_reasons],
        )

        evaluated += 1

    check(
        evaluated == 3,
        "All dry compounds evaluated",
    )

    strict_estimator = TyreLifeEstimator(
        TyreLifeConfig(
            maximum_additional_degradation_seconds=1.0,
        )
    )

    strict_result = strict_estimator.estimate(
        synthetic_curve,
        current_age_laps=10,
        reference_age_laps=5,
        observed_minimum_age_laps=3,
        observed_maximum_age_laps=50,
    )

    check(
        strict_result.remaining_competitive_laps < synthetic.remaining_competitive_laps,
        "Stricter competitive budget shortens life",
    )

    check(
        synthetic.payload()["physical_tyre_life_established"] is False,
        "No unsupported physical tyre life claim",
    )

    check(
        synthetic.payload()["deployment_authorized"] is False,
        "Deployment remains unauthorized",
    )

    check(
        dataset.fingerprint == ADJUSTED_DIGEST,
        "Historical dataset remains unchanged",
    )

    print()
    print("Synthetic result fingerprint:", synthetic.fingerprint())

    print()
    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Competitive life is conditional on configured thresholds.")
    print("Historical scenarios are exploratory, not validated forecasts.")
    print("=" * 72)


if __name__ == "__main__":
    main()
