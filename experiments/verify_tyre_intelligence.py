"""Offline verification of unified tyre intelligence."""

import math
import sys
from pathlib import Path

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalModel,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyArtifactBuilder,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
)
from f1_rsai.modeling.tyre_intelligence import (
    TyreIntelligenceEngine,
)
from f1_rsai.modeling.tyre_intelligence_contract import (
    TyreIntelligenceLimit,
    TyreIntelligenceRequest,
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
from tyre_calibration_fixtures import (
    HARD,
    make_calibrated_engine,
    make_request,
)


def main() -> None:
    checks = 0

    def check(condition: bool, description: str) -> None:
        nonlocal checks

        if not condition:
            raise AssertionError(description)

        checks += 1

        print(f"PASS: {description}")

    print("=" * 72)
    print("UNIFIED TYRE INTELLIGENCE VERIFICATION")
    print("=" * 72)

    dataset = make_hierarchy_dataset()

    inventory = make_inventory(dataset)

    for kind in TyreDegradationModelKind:
        fitted = TyreHierarchicalModel(make_config(model_kind=kind)).fit(
            dataset,
            inventory,
        )

        artifact = TyreHierarchyArtifactBuilder().build(fitted)

        original_digest = artifact.fingerprint()

        inference = TyreHierarchyInferenceEngine(artifact)

        calibration = make_calibrated_engine(inference)

        engine = TyreIntelligenceEngine(
            inference,
            calibration=calibration,
        )

        request = TyreIntelligenceRequest(
            compound=HARD,
            driver_id="D00",
            circuit_id="circuit_a",
            current_age_laps=10,
            reference_age_laps=5,
            remaining_race_laps=10,
        )

        result = engine.assess(request)

        check(
            len(result.forecast) == 11,
            f"{kind.value}: complete forecast inventory",
        )

        check(
            result.current_prediction == inference.predict(make_request(age=10.0)),
            f"{kind.value}: current inference equivalence",
        )

        check(
            TyreIntelligenceLimit.RACE_DISTANCE in result.terminal_reasons,
            f"{kind.value}: race-distance constraint",
        )

        check(
            result.uncertainty_available,
            f"{kind.value}: calibration available",
        )

        check(
            result.calibration_artifact_fingerprint == calibration.calibration.fingerprint(),
            f"{kind.value}: calibration provenance",
        )

        check(
            all(
                math.isclose(
                    point.radius_seconds or 0.0,
                    0.25,
                    abs_tol=1e-12,
                )
                for point in result.forecast
            ),
            f"{kind.value}: calibration radius preserved",
        )

        for point in result.forecast:
            prediction = inference.predict(make_request(age=float(point.tyre_age_laps)))

            if not math.isclose(
                point.total_degradation_seconds,
                prediction.degradation_seconds,
                abs_tol=1e-12,
            ):
                raise AssertionError("Composite degradation mismatch.")

            if not math.isclose(
                point.marginal_rate_seconds_per_lap,
                prediction.prediction.marginal_rate_seconds_per_lap,
                abs_tol=1e-12,
            ):
                raise AssertionError("Composite marginal rate mismatch.")

        check(
            True,
            f"{kind.value}: exact composite forecast equivalence",
        )

        conservative = result.conservative_life
        optimistic = result.optimistic_life

        if conservative is None or optimistic is None:
            raise AssertionError("Expected available life sensitivity.")

        check(
            conservative.remaining_competitive_laps
            <= result.nominal_life.remaining_competitive_laps
            <= optimistic.remaining_competitive_laps,
            f"{kind.value}: ordered life sensitivity",
        )

        check(
            result == engine.assess(request),
            f"{kind.value}: deterministic intelligence",
        )

        check(
            result.deployment_authorized is False,
            f"{kind.value}: deployment restriction",
        )

        check(
            artifact.fingerprint() == original_digest,
            f"{kind.value}: frozen artifact unchanged",
        )

        print()
        print("Model family:", kind.value)
        print("Driver:", request.driver_id)
        print("Circuit:", request.circuit_id)
        print("Current tyre age:", request.current_age_laps)
        print(
            "Current degradation:",
            result.current_prediction.degradation_seconds,
        )
        print(
            "Nominal competitive laps:",
            result.nominal_life.remaining_competitive_laps,
        )
        print(
            "Conservative competitive laps:",
            conservative.remaining_competitive_laps,
        )
        print(
            "Optimistic competitive laps:",
            optimistic.remaining_competitive_laps,
        )
        print(
            "Nominal life censored:",
            result.nominal_life.censored,
        )
        print(
            "Observed cliff:",
            result.cliff.assessment.cliff_detected,
        )
        print(
            "Intelligence fingerprint:",
            result.fingerprint(),
        )
        print()

        uncalibrated = TyreIntelligenceEngine(inference).assess(request)

        check(
            uncalibrated.conservative_life is None and uncalibrated.optimistic_life is None,
            f"{kind.value}: unavailable uncertainty preserved",
        )

    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("All four composite model families verified.")
    print("Race-aware competitive-life forecasting verified.")
    print("Synthetic degradation sensitivity verified.")
    print("Physical tyre life and deployment remain unestablished.")
    print("=" * 72)


if __name__ == "__main__":
    main()
