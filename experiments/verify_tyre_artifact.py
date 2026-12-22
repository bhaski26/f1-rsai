"""Verify portable tyre artifacts and deterministic offline inference."""

import tempfile
from dataclasses import replace
from pathlib import Path

from verify_tyre_historical_evaluation import (
    synthetic_dataset,
)

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_artifact_builder import (
    TyreArtifactBuilder,
)
from f1_rsai.modeling.tyre_artifact_contract import (
    TyreArtifactError,
    TyreArtifactEvidence,
)
from f1_rsai.modeling.tyre_artifact_store import (
    TyreArtifactStore,
    decode_tyre_artifact,
    encode_tyre_artifact,
)
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearConfig,
    TyreCompoundNonlinearModel,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_degradation_math import (
    relative_degradation,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_historical_evaluation import (
    TyreHistoricalEvaluator,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
    TyreInferenceRequest,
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
    print("TYRE ARTIFACT AND INFERENCE VERIFICATION")
    print("=" * 72)

    canonical_store = CanonicalRaceStore(Path("data/processed/fastf1/canonical"))

    canonical = canonical_store.load(CANONICAL_DIGEST)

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

    base_config = TyreCompoundNonlinearConfig()

    config = replace(
        base_config,
        nonlinear_configuration=replace(
            base_config.nonlinear_configuration,
            selection=replace(
                base_config.nonlinear_configuration.selection,
                minimum_training_races=1,
            ),
        ),
    )

    fitted = TyreCompoundNonlinearModel(config).fit(adjusted)

    builder = TyreArtifactBuilder()

    artifact_store = TyreArtifactStore(Path("data/processed/tyre_models"))

    print()
    print("HISTORICAL EXPLORATORY ARTIFACTS")
    print("-" * 72)

    for kind in TyreDegradationModelKind:
        artifact = builder.build(
            fitted,
            kind,
        )

        fingerprint = artifact_store.save(artifact)

        restored = artifact_store.load(fingerprint)

        check(
            restored == artifact,
            f"{kind.value}: persistent artifact roundtrip",
        )

        check(
            restored.fingerprint() == fingerprint,
            f"{kind.value}: content-addressed fingerprint",
        )

        check(
            artifact_store.save(artifact) == fingerprint,
            f"{kind.value}: idempotent artifact persistence",
        )

        check(
            decode_tyre_artifact(encode_tyre_artifact(artifact)) == artifact,
            f"{kind.value}: strict JSON roundtrip",
        )

        check(
            artifact.evidence == TyreArtifactEvidence.EXPLORATORY,
            f"{kind.value}: exploratory evidence preserved",
        )

        check(
            artifact.training_dataset_fingerprint == adjusted.fingerprint,
            f"{kind.value}: training provenance preserved",
        )

        engine = TyreInferenceEngine.from_store(
            artifact_store,
            fingerprint,
        )

        print()
        print("Model family:", kind.value)
        print("Artifact fingerprint:", fingerprint)

        for entry in artifact.curves:
            reference = float(entry.minimum_observed_age_laps)

            age = min(
                reference + 10.0,
                float(entry.maximum_observed_age_laps),
            )

            request = TyreInferenceRequest(
                compound=entry.compound,
                tyre_age_laps=age,
                reference_age_laps=reference,
            )

            prediction = engine.predict(request)

            expected = relative_degradation(
                fitted.curve_for(
                    entry.compound,
                    kind,
                ),
                age,
                reference_age_laps=reference,
            )

            check(
                prediction.degradation_seconds == expected,
                f"{kind.value}/{entry.compound.value}: fitted inference equivalence",
            )

            check(
                prediction.extrapolated is False,
                f"{kind.value}/{entry.compound.value}: bounded inference",
            )

            check(
                prediction.artifact_fingerprint == fingerprint,
                f"{kind.value}/{entry.compound.value}: inference provenance",
            )

            check(
                prediction.deployment_authorized is False,
                f"{kind.value}/{entry.compound.value}: deployment restriction",
            )

            print(
                "Compound:",
                entry.compound.value,
                "| Status:",
                entry.status.value,
                "| Degradation:",
                prediction.degradation_seconds,
                "| Marginal rate:",
                prediction.marginal_rate_seconds_per_lap,
            )

    print()
    print("SYNTHETIC EVALUATION ARTIFACT")
    print("-" * 72)

    synthetic = synthetic_dataset()

    evaluation = TyreHistoricalEvaluator().evaluate(synthetic)

    evaluated_artifact = builder.build_from_synthetic_evaluation(evaluation)

    check(
        evaluated_artifact.model_kind == evaluation.selected_kind,
        "Selected model family preserved",
    )

    check(
        evaluated_artifact.evaluation_fingerprint == evaluation.fingerprint(),
        "Evaluation provenance preserved",
    )

    check(
        evaluated_artifact.evidence == TyreArtifactEvidence.SYNTHETIC_EVALUATION,
        "Synthetic evidence explicitly identified",
    )

    check(
        evaluated_artifact.deployment_authorized is False,
        "Synthetic evaluation does not authorize deployment",
    )

    with tempfile.TemporaryDirectory() as directory:
        temporary_store = TyreArtifactStore(Path(directory))

        digest = temporary_store.save(evaluated_artifact)

        check(
            temporary_store.load(digest) == evaluated_artifact,
            "Evaluated artifact roundtrip",
        )

        temporary_store.path_for(digest).write_bytes(b"corrupted artifact")

        rejected = False

        try:
            temporary_store.load(digest)

        except TyreArtifactError:
            rejected = True

        check(
            rejected,
            "Corrupted artifact rejected",
        )

    check(
        adjusted.fingerprint == ADJUSTED_DIGEST,
        "Historical dataset remains unchanged",
    )

    print()
    print(
        "Synthetic evaluated artifact fingerprint:",
        evaluated_artifact.fingerprint(),
    )

    print(
        "Persistent historical artifact directory:",
        artifact_store.directory,
    )

    print()
    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Portable tyre curve inference verified.")
    print("Historical deployment remains unauthorized.")
    print("=" * 72)


if __name__ == "__main__":
    main()
