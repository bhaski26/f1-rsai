"""Verify calibration persistence and conservative uncertainty propagation."""

import math
import sys
from pathlib import Path

from f1_rsai.modeling.tyre_calibrated_inference import (
    TyreCalibratedInferenceEngine,
)
from f1_rsai.modeling.tyre_calibration_artifact_store import (
    TyreCalibrationArtifactStore,
    decode_calibration_artifact,
    encode_calibration_artifact,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_uncertainty_propagation import (
    propagate_tyre_pace_uncertainty,
)

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "tests" / "modeling"),
)

from tyre_calibration_fixtures import (
    HARD,
    SOFT,
    make_calibration_artifact,
    make_inference_engine,
    make_request,
)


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
    print("TYRE CALIBRATION ARTIFACT VERIFICATION")
    print("=" * 72)

    inference = make_inference_engine()

    original_digest = inference.artifact.fingerprint()

    artifact = make_calibration_artifact(inference)

    check(
        artifact.model_fingerprint == inference.artifact.model_fingerprint,
        "Frozen model provenance",
    )

    check(
        artifact.inference_artifact_fingerprint == original_digest,
        "Frozen inference artifact provenance",
    )

    check(
        artifact.dataset.race_count == 20,
        "Calibration race inventory",
    )

    check(
        artifact.dataset.observation_count == 200,
        "Calibration observation inventory",
    )

    check(
        artifact.calibration.calibration_dataset_fingerprint == artifact.dataset.fingerprint(),
        "Calibration dataset provenance",
    )

    check(
        artifact.calibration.estimate_for(HARD).radius_seconds == 0.25,
        "Exact synthetic calibration radius",
    )

    check(
        artifact.calibration.estimate_for(SOFT).radius_seconds == 0.25,
        "Explicit pooled fallback radius",
    )

    check(
        decode_calibration_artifact(encode_calibration_artifact(artifact)) == artifact,
        "Canonical serialization roundtrip",
    )

    store = TyreCalibrationArtifactStore(Path("data/processed/tyre_calibration_models"))

    digest = store.save(artifact)

    check(
        digest == artifact.fingerprint(),
        "Content-addressed artifact fingerprint",
    )

    check(
        store.load(digest) == artifact,
        "Persisted calibration roundtrip",
    )

    check(
        store.save(artifact) == digest,
        "Idempotent calibration persistence",
    )

    engine = TyreCalibratedInferenceEngine.from_store(
        inference,
        store,
        digest,
    )

    baseline_request = make_request(age=10.0)
    scenario_request = make_request(age=15.0)

    baseline = engine.predict(baseline_request)
    scenario = engine.predict(scenario_request)

    check(
        baseline.inference == inference.predict(baseline_request),
        "Baseline nominal inference preserved",
    )

    check(
        scenario.inference == inference.predict(scenario_request),
        "Scenario nominal inference preserved",
    )

    check(
        baseline.interval.radius_seconds == 0.25,
        "Baseline uncertainty preserved",
    )

    check(
        scenario.interval.radius_seconds == 0.25,
        "Scenario uncertainty preserved",
    )

    result = propagate_tyre_pace_uncertainty(
        baseline,
        scenario,
        nominal_pace_seconds=90.0,
    )

    check(
        result.radius_seconds == 0.5,
        "Exact conservative propagated radius",
    )

    check(
        result.lower_pace_seconds == 89.5,
        "Exact lower pace sensitivity bound",
    )

    check(
        result.upper_pace_seconds == 90.5,
        "Exact upper pace sensitivity bound",
    )

    check(
        math.isclose(
            result.degradation_delta_seconds,
            scenario.inference.degradation_seconds - baseline.inference.degradation_seconds,
            abs_tol=1e-12,
        ),
        "Exact degradation difference",
    )

    check(
        result
        == propagate_tyre_pace_uncertainty(
            baseline,
            scenario,
            nominal_pace_seconds=90.0,
        ),
        "Deterministic uncertainty propagation",
    )

    print()
    print("SYNTHETIC UNCERTAINTY SCENARIO")
    print("-" * 72)
    print("Calibration races:", artifact.dataset.race_count)
    print("Baseline radius:", result.baseline_radius_seconds)
    print("Scenario radius:", result.scenario_radius_seconds)
    print("Propagated radius:", result.radius_seconds)
    print("Nominal pace:", result.nominal_pace_seconds)
    print("Lower pace sensitivity:", result.lower_pace_seconds)
    print("Upper pace sensitivity:", result.upper_pace_seconds)
    print()

    unavailable_artifact = make_calibration_artifact(
        inference,
        races=1,
    )

    unavailable_engine = TyreCalibratedInferenceEngine(
        inference,
        unavailable_artifact,
    )

    unavailable = propagate_tyre_pace_uncertainty(
        unavailable_engine.predict(baseline_request),
        unavailable_engine.predict(scenario_request),
        nominal_pace_seconds=90.0,
    )

    check(
        unavailable.radius_seconds is None,
        "Insufficient calibration remains unavailable",
    )

    check(
        unavailable.lower_pace_seconds is None and unavailable.upper_pace_seconds is None,
        "Unavailable uncertainty produces no fabricated bounds",
    )

    zero_engine = TyreCalibratedInferenceEngine(
        inference,
        make_calibration_artifact(
            inference,
            radius=0.0,
        ),
    )

    zero = propagate_tyre_pace_uncertainty(
        zero_engine.predict(baseline_request),
        zero_engine.predict(scenario_request),
        nominal_pace_seconds=90.0,
    )

    check(
        zero.uncertainty_available and zero.radius_seconds == 0.0,
        "Zero uncertainty distinguished from unavailable uncertainty",
    )

    try:
        propagate_tyre_pace_uncertainty(
            baseline,
            zero_engine.predict(scenario_request),
            nominal_pace_seconds=90.0,
        )

    except TyreDegradationError:
        check(
            True,
            "Mixed calibration artifacts rejected",
        )

    else:
        raise AssertionError("Mixed calibration artifacts were accepted.")

    check(
        result.payload()["joint_coverage_established"] is False,
        "No unsupported joint coverage claim",
    )

    check(
        result.payload()["pace_coverage_calibrated"] is False,
        "No unsupported pace coverage claim",
    )

    check(
        result.payload()["historically_validated"] is False,
        "No unsupported historical validation claim",
    )

    check(
        result.deployment_authorized is False,
        "Deployment restriction preserved",
    )

    check(
        inference.artifact.fingerprint() == original_digest,
        "Frozen inference artifact remains unchanged",
    )

    print()
    print("Calibration artifact fingerprint:", digest)
    print("Uncertainty result fingerprint:", result.fingerprint())
    print()
    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Calibration persistence verified synthetically.")
    print("Conservative degradation sensitivity verified.")
    print("Full predictive pace uncertainty is not established.")
    print("Deployment remains unauthorized.")
    print("=" * 72)


if __name__ == "__main__":
    main()
