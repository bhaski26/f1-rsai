"""Offline historical verification of hierarchical tyre degradation."""

from collections import Counter
from pathlib import Path

from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_circuit_inventory import (
    build_tyre_circuit_inventory,
)
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearConfig,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_hierarchical_contract import (
    TyreHierarchicalConfig,
    TyreHierarchyLevel,
    TyreHierarchyStatus,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalModel,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearFitConfig,
)
from f1_rsai.modeling.tyre_nonlinear_contract import (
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

    print("=" * 72)
    print("HIERARCHICAL TYRE DEGRADATION VERIFICATION")
    print("=" * 72)

    store = CanonicalRaceStore(Path("data/processed/fastf1/canonical"))

    canonical = store.load(CANONICAL_DIGEST)

    multi = CanonicalMultiRaceDataset(races=(canonical,))

    inventory = build_tyre_circuit_inventory(multi)

    extracted = TyreStintExtractor().extract_multi_race(multi)

    features = TyreFeatureBuilder().build(extracted)

    dataset = TyreContextAdjuster().adjust(features)

    check(
        dataset.fingerprint == ADJUSTED_DIGEST,
        "Verified adjusted dataset preserved",
    )

    check(
        inventory.source_dataset_fingerprint == dataset.source_dataset_fingerprint,
        "Circuit inventory provenance",
    )

    check(
        len(inventory.races) == 1,
        "Single historical circuit mapping",
    )

    circuit = inventory.races[0]

    print()
    print("Circuit identifier:", circuit.circuit_id)
    print("Race:", circuit.race_key)
    print()

    try:
        TyreHierarchicalModel().fit(
            dataset,
            inventory,
        )
    except TyreDegradationError:
        check(
            True,
            "Default multi-race baseline evidence enforced",
        )
    else:
        raise AssertionError("Single-race baseline unexpectedly accepted.")

    configuration = TyreHierarchicalConfig(
        baseline_configuration=TyreCompoundNonlinearConfig(
            nonlinear_configuration=TyreNonlinearFitConfig(
                selection=TyreLinearFitConfig(minimum_training_races=1)
            )
        )
    )

    model = TyreHierarchicalModel(configuration)

    result = model.fit(
        dataset,
        inventory,
    )

    repeated = model.fit(
        dataset,
        inventory,
    )

    check(
        result == repeated,
        "Deterministic hierarchical result",
    )

    check(
        result.fingerprint() == repeated.fingerprint(),
        "Deterministic hierarchical fingerprint",
    )

    check(
        result.summary.training_observations == 570,
        "Verified training observation inventory",
    )

    check(
        result.summary.training_stints == 40,
        "Verified training stint inventory",
    )

    check(
        result.summary.training_races == 1,
        "Verified training race inventory",
    )

    check(
        bool(result.effects),
        "Driver and circuit groups discovered",
    )

    check(
        {effect.level for effect in result.effects}
        == {
            TyreHierarchyLevel.CIRCUIT,
            TyreHierarchyLevel.DRIVER,
        },
        "Both hierarchy levels represented",
    )

    check(
        all(
            effect.status == TyreHierarchyStatus.INSUFFICIENT_EVIDENCE for effect in result.effects
        ),
        "Single-race hierarchy effects remain unsupported",
    )

    check(
        all(effect.adjustment_seconds_per_lap == 0.0 for effect in result.effects),
        "Unsupported hierarchy effects shrink to zero",
    )

    check(
        result.summary.converged,
        "Hierarchical optimization converged",
    )

    check(
        result.summary.baseline_weighted_rmse_seconds
        == result.summary.hierarchical_weighted_rmse_seconds,
        "Unsupported effects preserve baseline predictions",
    )

    check(
        result.summary.baseline_objective == result.summary.hierarchical_objective,
        "Unsupported effects preserve baseline objective",
    )

    print()
    print("HIERARCHICAL EVIDENCE")
    print("-" * 72)

    counts = Counter(
        (
            effect.level.value,
            effect.status.value,
        )
        for effect in result.effects
    )

    for key, count in sorted(counts.items()):
        print(f"{key[0]} / {key[1]}: {count}")

    print()
    print("Baseline RMSE:", (result.summary.baseline_weighted_rmse_seconds))

    print("Hierarchical RMSE:", (result.summary.hierarchical_weighted_rmse_seconds))

    print("Optimization iterations:", (result.summary.iterations))

    prediction = result.predict(
        TyreDegradationCompound.HARD,
        driver_id="unseen_driver",
        circuit_id="unseen_circuit",
        tyre_age_laps=15.0,
        reference_age_laps=5.0,
    )

    check(
        prediction.driver_effect.status == TyreHierarchyStatus.UNKNOWN_GROUP,
        "Unknown-driver fallback",
    )

    check(
        prediction.circuit_effect.status == TyreHierarchyStatus.UNKNOWN_GROUP,
        "Unknown-circuit fallback",
    )

    check(
        prediction.degradation_seconds == prediction.baseline_degradation_seconds,
        "Unknown groups preserve baseline",
    )

    check(
        prediction.degradation_seconds >= 0,
        "Nonnegative degradation prediction",
    )

    check(
        prediction.marginal_rate_seconds_per_lap >= 0,
        "Nonnegative marginal degradation rate",
    )

    check(
        prediction.model_fingerprint == result.fingerprint(),
        "Prediction provenance",
    )

    check(
        dataset.fingerprint == ADJUSTED_DIGEST,
        "Historical dataset remains unchanged",
    )

    payload = result.payload()

    check(
        payload["historically_validated"] is False,
        "No unsupported historical validation claim",
    )

    check(
        payload["causal_driver_effects_established"] is False,
        "No unsupported causal driver claim",
    )

    check(
        payload["deployment_authorized"] is False,
        "Deployment remains unauthorized",
    )

    print()
    print("Illustrative hard-compound prediction:")
    print("  Reference age: 5 laps")
    print("  Prediction age: 15 laps")
    print(
        "  Degradation:",
        prediction.degradation_seconds,
    )

    print()
    print("Result fingerprint:", result.fingerprint())

    print()
    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Evidence scope: single-race exploratory fitting")
    print("Driver and circuit effects require multi-race evidence.")
    print("=" * 72)


if __name__ == "__main__":
    main()
