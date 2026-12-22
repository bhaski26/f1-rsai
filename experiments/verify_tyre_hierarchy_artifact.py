"""Verify frozen hierarchical tyre artifacts and inference equivalence."""

import math
import sys
from pathlib import Path

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_hierarchical_contract import (
    TyreHierarchyStatus,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalModel,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyArtifactBuilder,
)
from f1_rsai.modeling.tyre_hierarchy_artifact_store import (
    TyreHierarchyArtifactStore,
    decode_hierarchy_artifact,
    encode_hierarchy_artifact,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
)

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "tests" / "modeling"),
)

from test_tyre_hierarchical_model import (
    make_config,
    make_hierarchy_dataset,
    make_inventory,
)

HARD = TyreDegradationCompound.HARD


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
    print("HIERARCHICAL TYRE ARTIFACT VERIFICATION")
    print("=" * 72)

    dataset = make_hierarchy_dataset()

    original_digest = dataset.fingerprint

    inventory = make_inventory(dataset)

    store = TyreHierarchyArtifactStore(Path("data/processed/tyre_hierarchy_models"))

    for kind in TyreDegradationModelKind:
        fitted = TyreHierarchicalModel(make_config(model_kind=kind)).fit(
            dataset,
            inventory,
        )

        artifact = TyreHierarchyArtifactBuilder().build(fitted)

        check(
            artifact.model_fingerprint == fitted.fingerprint(),
            f"{kind.value}: fitted model provenance",
        )

        check(
            artifact.adjusted_dataset_fingerprint == original_digest,
            f"{kind.value}: training dataset provenance",
        )

        check(
            artifact.effects == fitted.effects,
            f"{kind.value}: complete hierarchy effect inventory",
        )

        check(
            decode_hierarchy_artifact(encode_hierarchy_artifact(artifact)) == artifact,
            f"{kind.value}: canonical serialization roundtrip",
        )

        digest = store.save(artifact)

        check(
            store.load(digest) == artifact,
            f"{kind.value}: persisted artifact roundtrip",
        )

        check(
            store.save(artifact) == digest,
            f"{kind.value}: idempotent persistence",
        )

        engine = TyreHierarchyInferenceEngine.from_store(
            store,
            digest,
        )

        for driver_id, circuit_id in (
            ("D00", "circuit_a"),
            ("D01", "circuit_b"),
            ("unknown_driver", "unknown_circuit"),
        ):
            request = TyreHierarchyInferenceRequest(
                compound=HARD,
                driver_id=driver_id,
                circuit_id=circuit_id,
                tyre_age_laps=15.0,
                reference_age_laps=5.0,
            )

            result = engine.predict(request)

            expected = fitted.predict(
                HARD,
                driver_id=driver_id,
                circuit_id=circuit_id,
                tyre_age_laps=15.0,
                reference_age_laps=5.0,
            )

            check(
                math.isclose(
                    result.degradation_seconds,
                    expected.degradation_seconds,
                    abs_tol=1e-12,
                ),
                f"{kind.value}/{driver_id}: degradation equivalence",
            )

            check(
                math.isclose(
                    result.marginal_rate_seconds_per_lap,
                    expected.marginal_rate_seconds_per_lap,
                    abs_tol=1e-12,
                ),
                f"{kind.value}/{driver_id}: marginal rate equivalence",
            )

            check(
                result.prediction.driver_effect == expected.driver_effect
                and result.prediction.circuit_effect == expected.circuit_effect,
                f"{kind.value}/{driver_id}: effect equivalence",
            )

            check(
                result == engine.predict(request),
                f"{kind.value}/{driver_id}: deterministic inference",
            )

            if driver_id == "unknown_driver":
                check(
                    result.prediction.driver_effect.status == TyreHierarchyStatus.UNKNOWN_GROUP
                    and result.prediction.circuit_effect.status
                    == TyreHierarchyStatus.UNKNOWN_GROUP,
                    f"{kind.value}: explicit unknown-group fallback",
                )

                check(
                    result.degradation_seconds == result.prediction.baseline_degradation_seconds,
                    f"{kind.value}: unknown groups preserve baseline",
                )

            print()
            print("Model family:", kind.value)
            print("Driver:", driver_id)
            print("Circuit:", circuit_id)
            print("Degradation:", result.degradation_seconds)
            print("Marginal rate:", result.marginal_rate_seconds_per_lap)
            print("Inference fingerprint:", result.fingerprint())
            print()

        check(
            artifact.deployment_authorized is False,
            f"{kind.value}: deployment restriction preserved",
        )

        print("Storage digest:", digest)
        print("Artifact fingerprint:", artifact.fingerprint())
        print()

    check(
        dataset.fingerprint == original_digest,
        "Training dataset remains unchanged",
    )

    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("All four hierarchical model families verified.")
    print("Frozen inference requires no model retraining.")
    print("Synthetic evidence only.")
    print("Deployment remains unauthorized.")
    print("=" * 72)


if __name__ == "__main__":
    main()
