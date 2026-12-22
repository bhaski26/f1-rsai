"""Verify matched compound offsets and counterfactual pace integration."""

import math
import sys
from pathlib import Path

from f1_rsai.modeling.tyre_artifact_store import (
    TyreArtifactStore,
)
from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetConfig,
    TyreCompoundOffsetStatus,
)
from f1_rsai.modeling.tyre_compound_offset_model import (
    TyreCompoundOffsetModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    degradation_fingerprint,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
    TyreInferenceRequest,
)
from f1_rsai.modeling.tyre_pace_adapter import (
    TyrePacePredictorAdapter,
)

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "tests" / "modeling"),
)

from tyre_offset_fixtures import make_offset_dataset

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT

ARTIFACT_DIGEST = "cbe986a9d3bce8a13142c1fb357973684" "3519ee7ae5c201de25cd16d024888b3"


def main() -> None:
    checks = 0

    def check(condition: bool, description: str) -> None:
        nonlocal checks

        if not condition:
            raise AssertionError(description)

        checks += 1
        print(f"PASS: {description}")

    print("=" * 72)
    print("COMPOUND OFFSETS AND PACE ADAPTER VERIFICATION")
    print("=" * 72)

    dataset, context = make_offset_dataset()

    original_digest = dataset.fingerprint

    config = TyreCompoundOffsetConfig(
        maximum_race_lap_distance=60,
        minimum_matched_races=3,
        minimum_matched_drivers=2,
        minimum_matched_pairs=6,
    )

    model = TyreCompoundOffsetModel(
        config,
        context_config=context,
    )

    offsets = model.fit(dataset)

    check(
        offsets.estimate_for(HARD).offset_seconds == 0.0,
        "Reference compound offset",
    )

    check(
        offsets.adjusted_dataset_fingerprint == original_digest,
        "Offset dataset provenance",
    )

    check(
        offsets == model.fit(dataset),
        "Deterministic offset estimation",
    )

    for compound in (MEDIUM, SOFT):
        estimate = offsets.estimate_for(compound)

        check(
            estimate.status == TyreCompoundOffsetStatus.ESTIMATED,
            f"{compound.value}: supported synthetic estimate",
        )

        check(
            estimate.matched_races == 5,
            f"{compound.value}: matched race inventory",
        )

        check(
            estimate.matched_pairs == 10,
            f"{compound.value}: matched pair inventory",
        )

        check(
            offsets.difference(HARD, compound) < 0.0,
            f"{compound.value}: expected synthetic pace ordering",
        )

        print(
            "Compound:",
            compound.value,
            "| Offset:",
            estimate.offset_seconds,
            "| Pairs:",
            estimate.matched_pairs,
        )

    adjusted, adjusted_context = make_offset_dataset(
        fuel_adjustment=True,
    )

    adjusted_offsets = TyreCompoundOffsetModel(
        config,
        context_config=adjusted_context,
    ).fit(adjusted)

    for compound in (MEDIUM, SOFT):
        check(
            math.isclose(
                offsets.difference(HARD, compound),
                adjusted_offsets.difference(HARD, compound),
                abs_tol=1e-9,
            ),
            f"{compound.value}: fuel adjustment equivalence",
        )

    store = TyreArtifactStore(Path("data/processed/tyre_models"))

    artifact = store.load(ARTIFACT_DIGEST)

    engine = TyreInferenceEngine(artifact)

    check(
        artifact.fingerprint() == ARTIFACT_DIGEST,
        "Historical degradation artifact provenance",
    )

    adapter = TyrePacePredictorAdapter(
        lambda features: features["pace"],
        engine,
        model_fingerprint="a" * 64,
        feature_fingerprint=degradation_fingerprint,
        offsets=offsets,
    )

    baseline = TyreInferenceRequest(
        compound=HARD,
        tyre_age_laps=15.0,
        reference_age_laps=5.0,
    )

    unchanged = adapter.predict(
        {"pace": 90.0},
        baseline,
        baseline,
    )

    check(
        unchanged.predicted_lap_time_seconds == 90.0,
        "Identical scenario preserves baseline pace",
    )

    for compound in (MEDIUM, SOFT):
        scenario = TyreInferenceRequest(
            compound=compound,
            tyre_age_laps=8.0,
            reference_age_laps=5.0,
        )

        result = adapter.predict(
            {"pace": 90.0},
            baseline,
            scenario,
            fuel_change_seconds=-0.2,
        )

        expected = (
            90.0
            + offsets.difference(HARD, compound)
            + engine.predict(scenario).degradation_seconds
            - engine.predict(baseline).degradation_seconds
            - 0.2
        )

        check(
            math.isclose(
                result.predicted_lap_time_seconds,
                expected,
                abs_tol=1e-9,
            ),
            f"{compound.value}: exact counterfactual composition",
        )

        check(
            result.compound_offset_fingerprint == offsets.fingerprint(),
            f"{compound.value}: offset provenance",
        )

        check(
            result.deployment_authorized is False,
            f"{compound.value}: deployment restriction",
        )

        print()
        print("Scenario compound:", compound.value)
        print("Compound adjustment:", result.compound_change_seconds)
        print("Degradation adjustment:", result.degradation_change_seconds)
        print("Context adjustment:", result.context_change_seconds)
        print("Counterfactual pace:", result.predicted_lap_time_seconds)
        print("Result fingerprint:", result.fingerprint())
        print()

    sparse, sparse_context = make_offset_dataset(races=1)

    unsupported = TyreCompoundOffsetModel(
        config,
        context_config=sparse_context,
    ).fit(sparse)

    check(
        unsupported.estimate_for(SOFT).offset_seconds is None,
        "Insufficient race evidence produces unavailable offset",
    )

    rejected = False

    try:
        unsupported.difference(HARD, SOFT)

    except TyreDegradationError:
        rejected = True

    check(
        rejected,
        "Unsupported cross-compound comparison rejected",
    )

    check(
        dataset.fingerprint == original_digest,
        "Synthetic training dataset remains unchanged",
    )

    check(
        store.load(ARTIFACT_DIGEST) == artifact,
        "Historical degradation artifact remains unchanged",
    )

    check(
        offsets.payload()["causal_compound_effect_established"] is False,
        "No unsupported causal compound claim",
    )

    print()
    print("Offset fingerprint:", offsets.fingerprint())
    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Matched compound offset mathematics verified.")
    print("Baseline predictor and compound offsets are synthetic.")
    print("Historical degradation artifact is exploratory.")
    print("Deployment remains unauthorized.")
    print("=" * 72)


if __name__ == "__main__":
    main()
