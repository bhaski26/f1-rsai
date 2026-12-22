from __future__ import annotations

import itertools
import math

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCurve,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_degradation_math import (
    degradation_at_age,
    marginal_degradation_rate,
    relative_degradation,
)


def main() -> None:
    curves = (
        TyreDegradationCurve(
            kind=TyreDegradationModelKind.LINEAR,
            linear_rate_seconds_per_lap=0.05,
        ),
        TyreDegradationCurve(
            kind=TyreDegradationModelKind.QUADRATIC,
            linear_rate_seconds_per_lap=0.04,
            quadratic_rate_seconds_per_lap_squared=0.002,
        ),
        TyreDegradationCurve(
            kind=TyreDegradationModelKind.EXPONENTIAL,
            exponential_scale_seconds=0.2,
            exponential_growth_per_lap=0.08,
        ),
        TyreDegradationCurve(
            kind=TyreDegradationModelKind.PIECEWISE,
            linear_rate_seconds_per_lap=0.04,
            cliff_age_laps=20,
            cliff_rate_seconds_per_lap=0.2,
        ),
    )

    checks: dict[str, bool] = {}

    print("=" * 80)
    print("F1-RSAI TYRE DEGRADATION MATHEMATICAL VERIFICATION")
    print("=" * 80)
    print("Evidence: synthetic mathematical parameters")
    print("Historical model fitting: not performed")
    print()

    print(
        f"{'Age':>5}"
        f"{'Linear':>15}"
        f"{'Quadratic':>15}"
        f"{'Exponential':>15}"
        f"{'Piecewise':>15}"
    )

    print("-" * 80)

    for age in range(0, 51, 5):
        values = [degradation_at_age(curve, age) for curve in curves]

        print(f"{age:>5}" + "".join(f"{value:>15.6f}" for value in values))

    for curve in curves:
        name = curve.kind.value

        values = [degradation_at_age(curve, age) for age in range(51)]

        checks[f"{name}: zero origin"] = values[0] == 0.0

        checks[f"{name}: finite predictions"] = all(math.isfinite(value) for value in values)

        checks[f"{name}: monotonic degradation"] = all(
            current <= following for current, following in itertools.pairwise(values)
        )

        checks[f"{name}: nonnegative marginal rate"] = all(
            marginal_degradation_rate(curve, age) >= 0 for age in range(51)
        )

        checks[f"{name}: relative degradation identity"] = math.isclose(
            relative_degradation(
                curve,
                30,
                reference_age_laps=10,
            ),
            degradation_at_age(curve, 30) - degradation_at_age(curve, 10),
            rel_tol=1e-10,
            abs_tol=1e-10,
        )

        age = 25.0
        step = 1e-5

        numerical = (
            degradation_at_age(curve, age + step) - degradation_at_age(curve, age - step)
        ) / (2 * step)

        analytical = marginal_degradation_rate(
            curve,
            age,
        )

        checks[f"{name}: analytical derivative"] = math.isclose(
            analytical,
            numerical,
            rel_tol=1e-6,
            abs_tol=1e-8,
        )

    print()
    print("VERIFICATION RESULTS")
    print("-" * 80)

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"

        print(f"{status} | {name}")

    print("-" * 80)

    print(f"Passed: {sum(checks.values())}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)

    print("TYRE DEGRADATION MATHEMATICAL VERIFICATION: PASS")


if __name__ == "__main__":
    main()
