"""Verify tyre-aware pace composition using persisted artifacts."""

import math
from pathlib import Path

from f1_rsai.modeling.tyre_artifact_store import (
    TyreArtifactStore,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
    TyreInferenceRequest,
)
from f1_rsai.modeling.tyre_pace_contract import (
    TyrePaceBaselineKind,
    TyrePaceError,
    TyrePaceRequest,
)
from f1_rsai.modeling.tyre_pace_integration import (
    TyrePaceIntegrator,
)

ARTIFACT_DIGEST = "cbe986a9d3bce8a13142c1fb357973684" "3519ee7ae5c201de25cd16d024888b3"

SCENARIO_SOURCE_DIGEST = "a" * 64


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
    print("TYRE-AWARE PACE INTEGRATION VERIFICATION")
    print("=" * 72)

    store = TyreArtifactStore(Path("data/processed/tyre_models"))

    artifact = store.load(ARTIFACT_DIGEST)

    engine = TyreInferenceEngine(artifact)

    integrator = TyrePaceIntegrator(engine)

    check(
        artifact.fingerprint() == ARTIFACT_DIGEST,
        "Persisted artifact provenance",
    )

    check(
        artifact.deployment_authorized is False,
        "Exploratory artifact restriction preserved",
    )

    check(
        len(artifact.curves) == 3,
        "Complete dry compound inventory",
    )

    for compound in sorted(
        DRY_TYRE_COMPOUNDS,
        key=lambda item: item.value,
    ):
        entry = artifact.curve_for(compound)

        reference = float(entry.minimum_observed_age_laps)

        baseline_age = min(
            reference + 5.0,
            float(entry.maximum_observed_age_laps),
        )

        scenario_age = min(
            reference + 10.0,
            float(entry.maximum_observed_age_laps),
        )

        baseline_state = TyreInferenceRequest(
            compound=compound,
            tyre_age_laps=baseline_age,
            reference_age_laps=reference,
        )

        scenario_state = TyreInferenceRequest(
            compound=compound,
            tyre_age_laps=scenario_age,
            reference_age_laps=reference,
        )

        request = TyrePaceRequest(
            baseline_lap_time_seconds=90.0,
            baseline_kind=(TyrePaceBaselineKind.TYRE_INCLUSIVE),
            scenario=scenario_state,
            baseline_tyre=baseline_state,
            baseline_source_fingerprint=(SCENARIO_SOURCE_DIGEST),
            fuel_change_seconds=-0.315,
            track_change_seconds=-0.05,
        )

        result = integrator.predict(request)

        baseline = engine.predict(baseline_state)

        scenario = engine.predict(scenario_state)

        expected_delta = scenario.degradation_seconds - baseline.degradation_seconds

        check(
            math.isclose(
                result.tyre_change_seconds,
                expected_delta,
                abs_tol=1e-12,
            ),
            f"{compound.value}: exact degradation delta",
        )

        check(
            math.isclose(
                result.predicted_lap_time_seconds,
                90.0 + expected_delta - 0.365,
                abs_tol=1e-12,
            ),
            f"{compound.value}: exact composed pace",
        )

        check(
            result.artifact_fingerprint == ARTIFACT_DIGEST,
            f"{compound.value}: artifact provenance",
        )

        check(
            result == integrator.predict(request),
            f"{compound.value}: deterministic composition",
        )

        check(
            result.deployment_authorized is False,
            f"{compound.value}: deployment restriction",
        )

        unchanged = integrator.predict(
            TyrePaceRequest(
                baseline_lap_time_seconds=90.0,
                baseline_kind=(TyrePaceBaselineKind.TYRE_INCLUSIVE),
                scenario=baseline_state,
                baseline_tyre=baseline_state,
                baseline_source_fingerprint=(SCENARIO_SOURCE_DIGEST),
            )
        )

        check(
            unchanged.tyre_change_seconds == 0.0,
            f"{compound.value}: no tyre double-counting",
        )

        check(
            unchanged.predicted_lap_time_seconds == 90.0,
            f"{compound.value}: unchanged baseline pace",
        )

        context_only = integrator.predict(
            TyrePaceRequest(
                baseline_lap_time_seconds=90.0,
                baseline_kind=(TyrePaceBaselineKind.CONTEXT_ONLY),
                scenario=scenario_state,
                baseline_source_fingerprint=(SCENARIO_SOURCE_DIGEST),
            )
        )

        check(
            context_only.tyre_change_seconds == scenario.degradation_seconds,
            f"{compound.value}: context-only composition",
        )

        print()
        print("Compound:", compound.value)
        print("Baseline age:", baseline_age)
        print("Scenario age:", scenario_age)
        print("Baseline pace:", 90.0)
        print("Tyre adjustment:", result.tyre_change_seconds)
        print("Fuel adjustment:", request.fuel_change_seconds)
        print("Track adjustment:", request.track_change_seconds)
        print("Composed pace:", result.predicted_lap_time_seconds)
        print("Result fingerprint:", result.fingerprint())
        print()

    cross_compound_rejected = False

    try:
        TyrePaceRequest(
            baseline_lap_time_seconds=90.0,
            baseline_kind=(TyrePaceBaselineKind.TYRE_INCLUSIVE),
            scenario=TyreInferenceRequest(
                compound=TyreDegradationCompound.SOFT,
                tyre_age_laps=15.0,
                reference_age_laps=5.0,
            ),
            baseline_tyre=TyreInferenceRequest(
                compound=TyreDegradationCompound.HARD,
                tyre_age_laps=15.0,
                reference_age_laps=5.0,
            ),
            baseline_source_fingerprint=(SCENARIO_SOURCE_DIGEST),
        )

    except TyrePaceError:
        cross_compound_rejected = True

    check(
        cross_compound_rejected,
        "Unsupported cross-compound comparison rejected",
    )

    domain_rejected = False

    try:
        integrator.predict(
            TyrePaceRequest(
                baseline_lap_time_seconds=90.0,
                baseline_kind=(TyrePaceBaselineKind.CONTEXT_ONLY),
                scenario=TyreInferenceRequest(
                    compound=TyreDegradationCompound.HARD,
                    tyre_age_laps=100.0,
                    reference_age_laps=5.0,
                ),
                baseline_source_fingerprint=(SCENARIO_SOURCE_DIGEST),
            )
        )

    except TyreDegradationError:
        domain_rejected = True

    check(
        domain_rejected,
        "Unsupported tyre age rejected",
    )

    check(
        store.load(ARTIFACT_DIGEST) == artifact,
        "Persisted artifact remains unchanged",
    )

    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Tyre-aware pace composition verified.")
    print("Baseline pace and context scenarios are synthetic.")
    print("Historical predictive acceptance remains unavailable.")
    print("=" * 72)


if __name__ == "__main__":
    main()
