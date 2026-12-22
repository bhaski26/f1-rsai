from __future__ import annotations

import json
import math
from pathlib import Path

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
    TyreLinearFitConfig,
)
from f1_rsai.modeling.tyre_linear_model import (
    TyreLinearModel,
)
from f1_rsai.modeling.tyre_nonlinear_contract import (
    NONLINEAR_MODEL_KINDS,
    TyreNonlinearFitConfig,
)
from f1_rsai.modeling.tyre_nonlinear_model import (
    TyreNonlinearModel,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

ADJUSTED_DIGEST = "e3a9234f13b856ba7ab182c646432c223" "8e03e07e3330971c6b0f3bbbef46957"

LINEAR_DIGEST = "2b21982fa3375ff50bc1bc80d6f537214" "5112feb9809f523f1323ce6fd76d04a"


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    canonical = CanonicalRaceStore(root / "data/processed/fastf1/canonical").load(CANONICAL_DIGEST)

    extracted = TyreStintExtractor().extract(canonical)

    features = TyreFeatureBuilder().build(extracted)

    adjusted = TyreContextAdjuster().adjust(features)

    original_fingerprint = adjusted.fingerprint

    default_rejected = False

    try:
        TyreNonlinearModel().fit(adjusted)

    except TyreDegradationError as error:
        default_rejected = "Insufficient training races" in str(error)

    selection = TyreLinearFitConfig(minimum_training_races=1)

    config = TyreNonlinearFitConfig(selection=selection)

    baseline = TyreLinearModel(selection).fit(adjusted)

    model = TyreNonlinearModel(config)

    result = model.fit(adjusted)
    repeated = model.fit(adjusted)

    quadratic = result.candidate(TyreDegradationModelKind.QUADRATIC)

    exponential = result.candidate(TyreDegradationModelKind.EXPONENTIAL)

    piecewise = result.candidate(TyreDegradationModelKind.PIECEWISE)

    cliff = piecewise.curve.cliff_age_laps

    checks = {
        "pinned adjusted dataset fingerprint": (original_fingerprint == ADJUSTED_DIGEST),
        "pinned linear baseline fingerprint": (baseline.fingerprint == LINEAR_DIGEST),
        "default race minimum enforced": (default_rejected),
        "explicit exploratory configuration": (selection.minimum_training_races == 1),
        "source observation inventory": (adjusted.observation_count == 747),
        "shared retained observation inventory": (
            result.linear_summary.training_observations == 570
        ),
        "shared retained stint inventory": (result.linear_summary.training_stints == 40),
        "shared exclusion inventory": (result.linear_summary.excluded_observations == 177),
        "identical baseline fitting summary": (result.linear_summary == baseline.summary),
        "all nonlinear candidates fitted": (result.candidate_count == 3),
        "candidate kinds match contract": (
            tuple(candidate.kind for candidate in result.candidates) == NONLINEAR_MODEL_KINDS
        ),
        "quadratic coefficients nonnegative": (
            quadratic.curve.linear_rate_seconds_per_lap >= 0.0
            and quadratic.curve.quadratic_rate_seconds_per_lap_squared >= 0.0
        ),
        "quadratic coefficient bound": (
            quadratic.curve.quadratic_rate_seconds_per_lap_squared <= config.maximum_quadratic_rate
        ),
        "exponential scale bound": (
            0.0 <= exponential.curve.exponential_scale_seconds <= config.maximum_exponential_scale
        ),
        "exponential growth bound": (
            config.minimum_exponential_growth
            <= exponential.curve.exponential_growth_per_lap
            <= config.maximum_exponential_growth
        ),
        "piecewise breakpoint bound": (
            cliff is not None
            and config.minimum_cliff_age_laps <= cliff <= config.maximum_cliff_age_laps
        ),
        "piecewise rate bound": (
            0.0 <= piecewise.curve.cliff_rate_seconds_per_lap <= config.maximum_cliff_rate
        ),
        "finite training metrics": all(
            math.isfinite(value)
            for candidate in result.candidates
            for value in (
                candidate.weighted_mae_seconds,
                candidate.weighted_rmse_seconds,
                candidate.weighted_bias_seconds,
                candidate.weighted_objective,
            )
        ),
        "successful optimization inventory": all(
            1 <= candidate.successful_searches <= candidate.attempted_searches
            for candidate in result.candidates
        ),
        "reference-relative identity": all(
            relative_degradation(
                candidate.curve,
                10.0,
                reference_age_laps=10.0,
            )
            == 0.0
            for candidate in result.candidates
        ),
        "nonnegative relative predictions": all(
            relative_degradation(
                candidate.curve,
                float(age),
                reference_age_laps=5.0,
            )
            >= 0.0
            for candidate in result.candidates
            for age in range(5, 26)
        ),
        "monotonic relative predictions": all(
            relative_degradation(
                candidate.curve,
                float(age + 1),
                reference_age_laps=5.0,
            )
            >= relative_degradation(
                candidate.curve,
                float(age),
                reference_age_laps=5.0,
            )
            for candidate in result.candidates
            for age in range(5, 25)
        ),
        "original adjusted dataset unchanged": (adjusted.fingerprint == original_fingerprint),
        "adjusted provenance preserved": (
            result.adjusted_dataset_fingerprint == original_fingerprint
        ),
        "linear provenance preserved": (result.linear_model_fingerprint == baseline.fingerprint),
        "deterministic nonlinear fitting": (result == repeated),
        "deterministic nonlinear fingerprint": (result.fingerprint == repeated.fingerprint),
        "no champion selected from training metrics": (
            result.payload()["champion_selected"] is False
        ),
        "historical validation not overstated": (
            result.payload()["historically_validated"] is False
        ),
        "deployment remains unauthorized": (result.payload()["deployment_authorized"] is False),
    }

    print("=" * 90)
    print("F1-RSAI NONLINEAR TYRE DEGRADATION FITTING")
    print("=" * 90)
    print("Race: 2024 Japanese Grand Prix")
    print("Execution: offline")
    print("Evidence: single-race exploratory historical fit")
    print("Metrics: training only")
    print()

    print("SHARED FITTING INVENTORY")
    print("-" * 90)

    print(
        json.dumps(
            {
                "source_observations": (result.linear_summary.source_observations),
                "training_observations": (result.linear_summary.training_observations),
                "training_stints": (result.linear_summary.training_stints),
                "training_races": (result.linear_summary.training_races),
                "excluded_observations": (result.linear_summary.excluded_observations),
            },
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("TRAINING MODEL COMPARISON")
    print("-" * 90)

    print(f"{'Model':<18}" f"{'MAE':>12}" f"{'RMSE':>12}" f"{'Bias':>12}")

    print(
        f"{'linear':<18}"
        f"{baseline.summary.weighted_mae_seconds:>12.6f}"
        f"{baseline.summary.weighted_rmse_seconds:>12.6f}"
        f"{baseline.summary.weighted_bias_seconds:>12.6f}"
    )

    for candidate in result.candidates:
        print(
            f"{candidate.kind.value:<18}"
            f"{candidate.weighted_mae_seconds:>12.6f}"
            f"{candidate.weighted_rmse_seconds:>12.6f}"
            f"{candidate.weighted_bias_seconds:>12.6f}"
        )

    print()
    print("FITTED NONLINEAR PARAMETERS")
    print("-" * 90)

    for candidate in result.candidates:
        print(candidate.kind.value.upper())

        print(
            json.dumps(
                candidate.curve.payload(),
                indent=2,
                sort_keys=True,
            )
        )

        print(
            f"Successful searches: "
            f"{candidate.successful_searches}/"
            f"{candidate.attempted_searches}"
        )

        print(f"Successful-search evaluations: " f"{candidate.function_evaluations}")

        print(f"Weighted objective: " f"{candidate.weighted_objective:.8f}")

        print()

    print("ILLUSTRATIVE RELATIVE DEGRADATION")
    print("-" * 90)
    print("Reference tyre age: 5 laps")

    print(
        f"{'Tyre age':>10}"
        f"{'Linear':>14}"
        f"{'Quadratic':>14}"
        f"{'Exponential':>14}"
        f"{'Piecewise':>14}"
    )

    for age in (5, 10, 15, 20, 25):
        curves = (
            baseline.curve,
            quadratic.curve,
            exponential.curve,
            piecewise.curve,
        )

        values = [
            relative_degradation(
                curve,
                float(age),
                reference_age_laps=5.0,
            )
            for curve in curves
        ]

        print(f"{age:>10}" + "".join(f"{value:>14.6f}" for value in values))

    print()
    print("PROVENANCE")
    print("-" * 90)

    print(
        json.dumps(
            {
                "adjusted_dataset_fingerprint": (result.adjusted_dataset_fingerprint),
                "linear_model_fingerprint": (result.linear_model_fingerprint),
                "configuration_fingerprint": (config.fingerprint),
                "nonlinear_model_fingerprint": (result.fingerprint),
                "lowest_training_rmse_kind": (result.lowest_training_rmse.kind.value),
                "champion_selected": False,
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

    print("NONLINEAR TYRE DEGRADATION FITTING: PASS")


if __name__ == "__main__":
    main()
