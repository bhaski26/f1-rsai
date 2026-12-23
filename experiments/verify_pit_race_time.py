"""Offline verification of tyre-aware strategy race-time forecasts."""

import sys
from dataclasses import replace
from math import isclose
from pathlib import Path

from f1_rsai.modeling.pit_strategy_contract import PlannedPitStop


def main() -> int:
    tests_directory = Path(__file__).resolve().parents[1] / "tests" / "modeling"

    sys.path.insert(0, str(tests_directory))

    from test_pit_race_time import (
        make_evaluator,
        make_plan,
    )
    from tyre_calibration_fixtures import make_inference_engine

    fitted = make_inference_engine()

    hierarchy = type(fitted)(
        replace(
            fitted.artifact,
            allow_extrapolation=True,
        )
    )

    evaluator = make_evaluator(hierarchy)

    print("=" * 72)
    print("F1-RSAI PHASE 6.4 - STINT PACE AND RACE-TIME FORECASTING")
    print("=" * 72)
    print("Evidence: synthetic tyre model and assumed pit-loss profile")
    print("Race checkpoint: lap 20 of 30")
    print("Reference pace: 90.000 seconds")
    print("Reference tyre age: 10 laps")

    scenarios = (
        ("NO_STOP", (), 0.0),
        (
            "ONE_STOP",
            (PlannedPitStop(25, "H02"),),
            21.0,
        ),
        (
            "USED_TYRE_STOP",
            (PlannedPitStop(25, "H03"),),
            21.0,
        ),
        (
            "TWO_STOP",
            (
                PlannedPitStop(23, "H02"),
                PlannedPitStop(27, "H03"),
            ),
            42.0,
        ),
    )

    passed = 0
    ranking: list[tuple[float, str]] = []

    for name, stops, expected_loss in scenarios:
        plan = make_plan(*stops)
        result = evaluator.evaluate(plan)

        print()
        print(name)
        print("-" * 72)

        print(f"Future laps: {result.future_laps}")
        print(f"Future stops: {result.future_pit_stops}")

        print(f"Driving time: " f"{result.driving_time_seconds:.3f}s")

        print(f"Pit loss: " f"{result.total_pit_loss_seconds:.3f}s")

        print(f"Remaining race time: " f"{result.remaining_race_time_seconds:.3f}s")

        print(
            f"Pit-only sensitivity: "
            f"{result.pit_only_lower_seconds:.3f}s to "
            f"{result.pit_only_upper_seconds:.3f}s"
        )

        print(f"First tyre age: " f"{result.laps[0].tyre_age_laps:.0f}")

        print(f"Final tyre age: " f"{result.laps[-1].tyre_age_laps:.0f}")

        assert result.future_laps == 10
        passed += 1

        assert result.future_pit_stops == len(stops)
        passed += 1

        assert result.total_pit_loss_seconds == expected_loss
        passed += 1

        assert isclose(
            result.remaining_race_time_seconds,
            result.driving_time_seconds + expected_loss,
            abs_tol=1e-10,
        )
        passed += 1

        assert tuple(lap.race_lap for lap in result.laps) == tuple(range(21, 31))
        passed += 1

        assert (
            result.pit_only_lower_seconds
            <= result.remaining_race_time_seconds
            <= result.pit_only_upper_seconds
        )
        passed += 1

        assert result.fingerprint() == (evaluator.evaluate(plan).fingerprint())
        passed += 1

        assert not result.deployment_authorized
        passed += 1

        ranking.append((result.remaining_race_time_seconds, name))

    print()
    print("DEMONSTRATION STRATEGY RANKING")
    print("-" * 72)

    for position, (time_seconds, name) in enumerate(
        sorted(ranking),
        start=1,
    ):
        print(f"{position}. {name}: " f"{time_seconds:.3f}s")

    print()
    print("=" * 72)
    print(f"VERIFICATION: {passed}/32 CHECKS PASSED")
    print("Cross-compound historical validation: NOT ESTABLISHED")
    print("Full race-time uncertainty: NOT ESTABLISHED")
    print("Historical strategy acceptance: NOT ESTABLISHED")
    print("Deployment authorization: NOT GRANTED")
    print("=" * 72)

    assert passed == 32

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
