"""Offline verification of compound-specific tyre degradation."""

from collections import Counter
from pathlib import Path

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_compound_model import (
    TyreCompoundFitConfig,
    TyreCompoundFitStatus,
    TyreCompoundModel,
)
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearConfig,
    TyreCompoundNonlinearModel,
    compound_subset,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearFitConfig,
)
from f1_rsai.modeling.tyre_nonlinear_contract import (
    NONLINEAR_MODEL_KINDS,
    TyreNonlinearFitConfig,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

ADJUSTED_DIGEST = "e3a9234f13b856ba7ab182c646432c2238" "e03e07e3330971c6b0f3bbbef46957"


def main() -> None:
    checks = 0

    def check(condition: bool, description: str) -> None:
        nonlocal checks

        if not condition:
            raise AssertionError(description)

        checks += 1

        print(f"PASS: {description}")

    store = CanonicalRaceStore(Path("data/processed/fastf1/canonical"))

    canonical = store.load(CANONICAL_DIGEST)

    extracted = TyreStintExtractor().extract(canonical)

    features = TyreFeatureBuilder().build(extracted)

    dataset = TyreContextAdjuster().adjust(features)

    print("=" * 72)
    print("COMPOUND-SPECIFIC TYRE DEGRADATION VERIFICATION")
    print("=" * 72)

    check(
        dataset.fingerprint == ADJUSTED_DIGEST,
        "Adjusted historical dataset fingerprint",
    )

    check(
        dataset.observation_count == 747,
        "Historical observation inventory",
    )

    check(
        dataset.stint_count == 48,
        "Historical stint inventory",
    )

    check(
        dataset.race_count == 1,
        "Single-race evidence explicitly identified",
    )

    original = dataset.fingerprint

    try:
        TyreCompoundModel().fit(dataset)
    except TyreDegradationError:
        check(
            True,
            "Default multi-race evidence requirement enforced",
        )
    else:
        raise AssertionError("Single race unexpectedly accepted by default.")

    selection = TyreLinearFitConfig(minimum_training_races=1)

    linear_configuration = TyreCompoundFitConfig(linear_configuration=selection)

    nonlinear_configuration = TyreCompoundNonlinearConfig(
        nonlinear_configuration=TyreNonlinearFitConfig(selection=selection)
    )

    linear = TyreCompoundModel(linear_configuration).fit(dataset)

    nonlinear_model = TyreCompoundNonlinearModel(nonlinear_configuration)

    result = nonlinear_model.fit(dataset)

    repeated = nonlinear_model.fit(dataset)

    check(
        result == repeated,
        "Deterministic compound nonlinear fitting",
    )

    check(
        result.fingerprint() == repeated.fingerprint(),
        "Deterministic result fingerprint",
    )

    check(
        result.linear_result == linear,
        "Shared linear fitting result",
    )

    check(
        linear.pooled_fit.summary.training_observations == 570,
        "Verified pooled training observations preserved",
    )

    check(
        linear.pooled_fit.summary.training_stints == 40,
        "Verified pooled training stints preserved",
    )

    check(
        result.pooled_fit.candidate_count == 3,
        "Complete pooled nonlinear candidate inventory",
    )

    check(
        {estimate.compound for estimate in result.estimates} == DRY_TYRE_COMPOUNDS,
        "Complete dry-compound inventory",
    )

    source_counts = Counter(row.observation.compound for row in dataset.observations)

    print()
    print("COMPOUND EVIDENCE AND FITTED PARAMETERS")
    print("-" * 72)

    for estimate in result.estimates:
        compound = estimate.compound

        linear_estimate = linear.estimate_for(compound)

        print()
        print(f"Compound: {compound.value.upper()}")
        print(
            "  Source observations:",
            linear_estimate.source_observations,
        )
        print(
            "  Training observations:",
            linear_estimate.training_observations,
        )
        print(
            "  Training stints:",
            linear_estimate.training_stints,
        )
        print(
            "  Training races:",
            linear_estimate.training_races,
        )
        print(
            "  Linear status:",
            linear_estimate.status.value,
        )
        print(
            "  Nonlinear status:",
            estimate.status.value,
        )
        print(
            "  Fallback reason:",
            estimate.fallback_reason,
        )
        print(
            "  Distinct training ages:",
            estimate.distinct_training_ages,
        )
        print(
            "  Supported breakpoints:",
            estimate.supported_breakpoints,
        )

        check(
            linear_estimate.source_observations == source_counts[compound],
            f"{compound.value}: source inventory",
        )

        subset = compound_subset(
            dataset,
            compound,
        )

        check(
            subset is not None,
            f"{compound.value}: historical subset available",
        )

        if subset is None:
            raise AssertionError("Expected historical compound subset.")

        check(
            estimate.subset_fingerprint == subset.fingerprint,
            f"{compound.value}: subset provenance",
        )

        if linear_estimate.status == TyreCompoundFitStatus.COMPOUND_SPECIFIC:
            check(
                linear_estimate.fit is not None,
                f"{compound.value}: independent linear fit",
            )

        else:
            check(
                linear_estimate.fit == linear.pooled_fit,
                f"{compound.value}: explicit linear fallback",
            )

        if estimate.status == TyreCompoundFitStatus.COMPOUND_SPECIFIC:
            check(
                estimate.fit is not None
                and estimate.fit.adjusted_dataset_fingerprint == subset.fingerprint,
                f"{compound.value}: independent nonlinear provenance",
            )

        else:
            check(
                estimate.fit == result.pooled_fit and estimate.fallback_reason is not None,
                f"{compound.value}: explicit nonlinear fallback",
            )

        print(
            "  Linear rate:",
            linear_estimate.curve.linear_rate_seconds_per_lap,
        )

        if estimate.fit is not None:
            for kind in NONLINEAR_MODEL_KINDS:
                candidate = estimate.fit.candidate(kind)

                print(f"  {kind.value}:")
                print(
                    "    Training MAE:",
                    candidate.weighted_mae_seconds,
                )
                print(
                    "    Training RMSE:",
                    candidate.weighted_rmse_seconds,
                )
                print(
                    "    Parameters:",
                    candidate.curve.payload(),
                )

    soft = linear.estimate_for(
        next(compound for compound in DRY_TYRE_COMPOUNDS if compound.value == "soft")
    )

    check(
        soft.status == TyreCompoundFitStatus.POOLED_FALLBACK,
        "Sparse soft compound uses explicit pooled fallback",
    )

    check(
        sum(estimate.source_observations for estimate in linear.estimates)
        == dataset.observation_count,
        "Compound source inventory reconciled",
    )

    check(
        sum(estimate.training_observations for estimate in linear.estimates)
        == linear.pooled_fit.summary.training_observations,
        "Compound training inventory reconciled",
    )

    check(
        dataset.fingerprint == original,
        "Source dataset remains unchanged",
    )

    payload = result.payload()

    check(
        payload["champion_selected"] is False,
        "No training-only champion selection",
    )

    check(
        payload["historically_validated"] is False,
        "No unsupported historical validation claim",
    )

    check(
        payload["deployment_authorized"] is False,
        "Deployment remains unauthorized",
    )

    print()
    print("Result fingerprint:", result.fingerprint())
    print()
    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Evidence scope: single-race exploratory fitting")
    print("No chronological validation or deployment authorization.")
    print("=" * 72)


if __name__ == "__main__":
    main()
