from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import fmean

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
    restore_observed_pace_change,
)
from f1_rsai.modeling.tyre_context_contract import (
    TyreContextConfig,
    TyreContextEvidence,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

FEATURE_DIGEST = "8885c443b8daf14cb169df16cf16cec9d" "95462013315035e957ff2263acb6712"


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    canonical = CanonicalRaceStore(root / "data/processed/fastf1/canonical").load(CANONICAL_DIGEST)

    extracted = TyreStintExtractor().extract(canonical)

    features = TyreFeatureBuilder().build(extracted)

    adjuster = TyreContextAdjuster()

    adjusted = adjuster.adjust(features)
    repeated = adjuster.adjust(features)

    disabled = TyreContextAdjuster(TyreContextConfig(enable_fuel_adjustment=False)).adjust(features)

    low = TyreContextAdjuster(
        TyreContextConfig(
            fuel_burn_kg_per_lap=1.5,
            fuel_sensitivity_seconds_per_kg=0.025,
        )
    ).adjust(features)

    high = TyreContextAdjuster(
        TyreContextConfig(
            fuel_burn_kg_per_lap=2.0,
            fuel_sensitivity_seconds_per_kg=0.045,
        )
    ).adjust(features)

    references = tuple(
        row for row in adjusted.observations if row.observation.age_since_reference == 0
    )

    checks = {
        "pinned feature fingerprint": (features.fingerprint == FEATURE_DIGEST),
        "historical observation inventory": (adjusted.observation_count == 747),
        "historical stint inventory": (adjusted.stint_count == 48),
        "historical race inventory": (adjusted.race_count == 1),
        "reference observation inventory": (len(references) == 48),
        "reference adjustments are zero": all(
            row.adjusted_pace_change_seconds == 0.0 for row in references
        ),
        "original observations preserved": (
            tuple(row.observation for row in adjusted.observations) == features.observations
        ),
        "finite adjusted observations": all(
            math.isfinite(row.adjusted_pace_change_seconds) for row in adjusted.observations
        ),
        "nonpositive fuel effects": all(
            row.context.fuel_change_seconds <= 0.0 for row in adjusted.observations
        ),
        "analytical fuel formula": all(
            math.isclose(
                row.context.fuel_change_seconds,
                -row.observation.age_since_reference * 1.8 * 0.035,
                abs_tol=1e-12,
            )
            for row in adjusted.observations
        ),
        "default track adjustment disabled": all(
            row.context.track_change_seconds == 0.0 for row in adjusted.observations
        ),
        "fuel adjustment increases pace change": all(
            row.adjusted_pace_change_seconds >= row.observed_pace_change_seconds
            for row in adjusted.observations
        ),
        "fuel evidence explicitly assumed": all(
            row.context.fuel_evidence is TyreContextEvidence.ASSUMED
            for row in adjusted.observations
        ),
        "weather and traffic unavailable": all(
            row.context.weather_change_seconds is None
            and row.context.traffic_change_seconds is None
            for row in adjusted.observations
        ),
        "context completeness not overstated": all(
            not row.context.complete_context for row in adjusted.observations
        ),
        "adjustment round trip": all(
            math.isclose(
                restore_observed_pace_change(
                    row.adjusted_pace_change_seconds,
                    row.context,
                ),
                row.observed_pace_change_seconds,
                abs_tol=1e-12,
            )
            for row in adjusted.observations
        ),
        "disabled adjustment identity": all(
            row.adjusted_pace_change_seconds == row.observed_pace_change_seconds
            for row in disabled.observations
        ),
        "fuel sensitivity scenario ordering": all(
            lower.adjusted_pace_change_seconds
            <= default.adjusted_pace_change_seconds
            <= upper.adjusted_pace_change_seconds
            for lower, default, upper in zip(
                low.observations,
                adjusted.observations,
                high.observations,
                strict=True,
            )
        ),
        "source provenance preserved": (
            adjusted.source_dataset_fingerprint == features.source_dataset_fingerprint
        ),
        "feature provenance preserved": (
            adjusted.feature_dataset_fingerprint == features.fingerprint
        ),
        "extraction provenance preserved": (
            adjusted.extraction_fingerprint == features.extraction_fingerprint
        ),
        "configuration provenance preserved": (
            adjusted.configuration_fingerprint == adjuster.config.fingerprint
        ),
        "deterministic adjustment": (adjusted == repeated),
        "deterministic fingerprint": (adjusted.fingerprint == repeated.fingerprint),
        "deployment remains unauthorized": (adjusted.payload()["deployment_authorized"] is False),
    }

    print("=" * 90)
    print("F1-RSAI TYRE RACE-CONTEXT ADJUSTMENT")
    print("=" * 90)
    print("Race: 2024 Japanese Grand Prix")
    print("Execution: offline")
    print("Fuel coefficients: assumed")
    print("Historical coefficient calibration: not performed")
    print("Weather and traffic adjustment: unavailable")
    print()

    print("ADJUSTMENT CONFIGURATION")
    print("-" * 90)

    print(
        json.dumps(
            adjuster.config.payload(),
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("ADJUSTMENT SUMMARY")
    print("-" * 90)

    print(
        json.dumps(
            adjusted.summary(),
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("SAMPLE ADJUSTED OBSERVATIONS")
    print("-" * 90)

    print(
        f"{'Driver':<18}"
        f"{'Lap':>6}"
        f"{'Age':>6}"
        f"{'Observed':>12}"
        f"{'Fuel effect':>14}"
        f"{'Adjusted':>12}"
    )

    for row in adjusted.observations[:20]:
        observation = row.observation

        print(
            f"{observation.identity.driver_id:<18}"
            f"{observation.race_lap:>6}"
            f"{observation.tyre_age_laps:>6}"
            f"{row.observed_pace_change_seconds:>12.3f}"
            f"{row.context.fuel_change_seconds:>14.3f}"
            f"{row.adjusted_pace_change_seconds:>12.3f}"
        )

    print()
    print("FUEL SENSITIVITY SCENARIOS")
    print("-" * 90)

    for name, dataset in (
        ("Disabled", disabled),
        ("Low", low),
        ("Default", adjusted),
        ("High", high),
    ):
        mean_change = fmean(row.adjusted_pace_change_seconds for row in dataset.observations)

        print(f"{name:<12}" f" Mean adjusted change: {mean_change:>9.6f} s")

    print()
    print("PROVENANCE")
    print("-" * 90)

    print(
        json.dumps(
            {
                "source_dataset_fingerprint": (adjusted.source_dataset_fingerprint),
                "feature_dataset_fingerprint": (adjusted.feature_dataset_fingerprint),
                "extraction_fingerprint": (adjusted.extraction_fingerprint),
                "configuration_fingerprint": (adjusted.configuration_fingerprint),
                "adjusted_dataset_fingerprint": (adjusted.fingerprint),
                "deployment_authorized": False,
            },
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("VERIFICATION RESULTS")
    print("-" * 90)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("-" * 90)

    print(f"Passed: {sum(checks.values())}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)

    print("HISTORICAL TYRE CONTEXT ADJUSTMENT: PASS")


if __name__ == "__main__":
    main()
