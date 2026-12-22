from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_degradation_math import (
    relative_degradation,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearExclusionReason,
    TyreLinearFitConfig,
    TyreLinearFitMethod,
)
from f1_rsai.modeling.tyre_linear_model import (
    TyreLinearModel,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

ADJUSTED_DIGEST = "e3a9234f13b856ba7ab182c646432c223" "8e03e07e3330971c6b0f3bbbef46957"


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    canonical = CanonicalRaceStore(root / "data/processed/fastf1/canonical").load(CANONICAL_DIGEST)

    extracted = TyreStintExtractor().extract(canonical)

    features = TyreFeatureBuilder().build(extracted)

    adjusted = TyreContextAdjuster().adjust(features)

    original_fingerprint = adjusted.fingerprint

    default_rejected = False

    try:
        TyreLinearModel().fit(adjusted)

    except TyreDegradationError as error:
        default_rejected = "Insufficient training races" in str(error)

    config = TyreLinearFitConfig(
        minimum_training_races=1,
    )

    model = TyreLinearModel(config)

    result = model.fit(adjusted)
    repeated = model.fit(adjusted)

    ordinary = TyreLinearModel(
        TyreLinearFitConfig(
            method=TyreLinearFitMethod.LEAST_SQUARES,
            minimum_training_races=1,
        )
    ).fit(adjusted)

    summary = result.summary

    exclusions = Counter(row.reason.value for row in summary.excluded)

    excluded_keys = {row.row_key for row in summary.excluded}

    retained = tuple(row for row in adjusted.observations if row.row_key not in excluded_keys)

    retained_keys = {row.row_key for row in retained}

    original_keys = {row.row_key for row in adjusted.observations}

    abnormal_reference_keys = {
        row.row_key
        for row in summary.excluded
        if row.reason is TyreLinearExclusionReason.ABNORMAL_REFERENCE
    }

    rate = result.rate_seconds_per_lap

    checks = {
        "pinned adjusted dataset fingerprint": (original_fingerprint == ADJUSTED_DIGEST),
        "source observation inventory": (adjusted.observation_count == 747),
        "default historical race minimum enforced": (default_rejected),
        "explicit exploratory configuration": (config.minimum_training_races == 1),
        "nonempty retained observations": bool(retained),
        "minimum retained observations": (
            summary.training_observations >= config.minimum_training_observations
        ),
        "minimum retained stints": (summary.training_stints >= config.minimum_training_stints),
        "single historical race": (summary.training_races == 1),
        "complete fitting inventory": (
            summary.training_observations + summary.excluded_observations
            == adjusted.observation_count
        ),
        "retained and excluded identities disjoint": (retained_keys.isdisjoint(excluded_keys)),
        "exact source identity accounting": (retained_keys | excluded_keys == original_keys),
        "reference rows excluded from fitting": all(
            row.observation.age_since_reference > 0 for row in retained
        ),
        "extreme pace changes excluded": all(
            abs(row.adjusted_pace_change_seconds) <= config.maximum_absolute_pace_change_seconds
            for row in retained
        ),
        "abnormal reference diagnostics available": (
            abnormal_reference_keys.issubset(excluded_keys)
        ),
        "linear curve kind": (result.curve.kind is TyreDegradationModelKind.LINEAR),
        "finite nonnegative coefficient": (math.isfinite(rate) and rate >= 0.0),
        "coefficient upper bound respected": (rate <= config.maximum_rate_seconds_per_lap),
        "robust fitting converged": summary.converged,
        "finite training metrics": all(
            math.isfinite(value)
            for value in (
                summary.weighted_mae_seconds,
                summary.weighted_rmse_seconds,
                summary.weighted_bias_seconds,
            )
        ),
        "reference-relative degradation identity": (
            relative_degradation(
                result.curve,
                10.0,
                reference_age_laps=10.0,
            )
            == 0.0
        ),
        "linear prediction formula": math.isclose(
            relative_degradation(
                result.curve,
                20.0,
                reference_age_laps=5.0,
            ),
            15.0 * rate,
            abs_tol=1e-12,
        ),
        "ordinary and robust fitting inventory matches": (
            ordinary.summary.excluded == summary.excluded
        ),
        "original adjusted dataset unchanged": (adjusted.fingerprint == original_fingerprint),
        "source provenance preserved": (
            summary.source_dataset_fingerprint == adjusted.source_dataset_fingerprint
        ),
        "adjusted provenance preserved": (
            summary.adjusted_dataset_fingerprint == original_fingerprint
        ),
        "configuration provenance preserved": (
            summary.configuration_fingerprint == config.fingerprint
        ),
        "deterministic linear fit": (result == repeated),
        "deterministic model fingerprint": (result.fingerprint == repeated.fingerprint),
        "training metrics explicitly identified": (
            summary.payload()["metrics_scope"] == "training_only"
        ),
        "deployment remains unauthorized": (result.payload()["deployment_authorized"] is False),
    }

    print("=" * 90)
    print("F1-RSAI ROBUST LINEAR TYRE DEGRADATION BASELINE")
    print("=" * 90)
    print("Race: 2024 Japanese Grand Prix")
    print("Execution: offline")
    print("Evidence: single-race exploratory historical fit")
    print("Out-of-sample validation: not performed")
    print()

    print("RAW ADJUSTED PACE DIAGNOSTICS")
    print("-" * 90)

    raw_values = tuple(row.adjusted_pace_change_seconds for row in adjusted.observations)

    print(f"Minimum: {min(raw_values):.6f} s")
    print(f"Maximum: {max(raw_values):.6f} s")
    print(f"Mean:    {fmean(raw_values):.6f} s")
    print(f"Median:  {median(raw_values):.6f} s")

    print()
    print("MOST EXTREME HISTORICAL OBSERVATIONS")
    print("-" * 90)

    print(
        f"{'Driver':<18}"
        f"{'Stint':>6}"
        f"{'Lap':>6}"
        f"{'Reference':>12}"
        f"{'Lap time':>12}"
        f"{'Adjusted':>12}"
    )

    extreme = sorted(
        adjusted.observations,
        key=lambda row: abs(row.adjusted_pace_change_seconds),
        reverse=True,
    )

    for row in extreme[:15]:
        observation = row.observation

        print(
            f"{observation.identity.driver_id:<18}"
            f"{observation.identity.stint_number:>6}"
            f"{observation.race_lap:>6}"
            f"{observation.reference_lap_time_seconds:>12.3f}"
            f"{observation.lap_time_seconds:>12.3f}"
            f"{row.adjusted_pace_change_seconds:>12.3f}"
        )

    print()
    print("FITTING INVENTORY")
    print("-" * 90)

    print(
        json.dumps(
            {
                "source_observations": (summary.source_observations),
                "training_observations": (summary.training_observations),
                "training_stints": summary.training_stints,
                "training_races": summary.training_races,
                "excluded_observations": (summary.excluded_observations),
                "retention_fraction": (summary.retention_fraction),
                "exclusion_reasons": dict(exclusions),
                "retained_mean_adjusted_change": fmean(
                    row.adjusted_pace_change_seconds for row in retained
                ),
                "retained_median_adjusted_change": median(
                    row.adjusted_pace_change_seconds for row in retained
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("LINEAR MODEL COMPARISON")
    print("-" * 90)

    for name, fitted in (
        ("Ordinary least squares", ordinary),
        ("Robust Huber", result),
    ):
        print(name)
        print(f"  Rate: " f"{fitted.rate_seconds_per_lap:.8f} s/lap")
        print(f"  Training MAE: " f"{fitted.summary.weighted_mae_seconds:.6f} s")
        print(f"  Training RMSE: " f"{fitted.summary.weighted_rmse_seconds:.6f} s")
        print(f"  Training bias: " f"{fitted.summary.weighted_bias_seconds:.6f} s")
        print(f"  Iterations: " f"{fitted.summary.iterations}")
        print(f"  Lower bound active: " f"{fitted.summary.lower_bound_active}")
        print(f"  Upper bound active: " f"{fitted.summary.upper_bound_active}")

    print()
    print("ILLUSTRATIVE RELATIVE DEGRADATION")
    print("-" * 90)

    for elapsed in (0, 5, 10, 15, 20):
        change = relative_degradation(
            result.curve,
            5.0 + elapsed,
            reference_age_laps=5.0,
        )

        print(f"{elapsed:>3} additional tyre laps:" f" {change:.6f} s")

    print()
    print("PROVENANCE")
    print("-" * 90)

    print(
        json.dumps(
            {
                "source_dataset_fingerprint": (summary.source_dataset_fingerprint),
                "adjusted_dataset_fingerprint": (summary.adjusted_dataset_fingerprint),
                "configuration_fingerprint": (summary.configuration_fingerprint),
                "linear_model_fingerprint": result.fingerprint,
                "historically_validated": False,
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

    print("ROBUST LINEAR TYRE DEGRADATION BASELINE: PASS")


if __name__ == "__main__":
    main()
