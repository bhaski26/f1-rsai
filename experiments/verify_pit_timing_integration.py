"""Offline verification of integrated pit-stop timing intelligence."""

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "tests" / "modeling"),
)

from test_pit_race_time import make_evaluator, make_plan
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_stop_timing import PitTimingLap
from f1_rsai.modeling.pit_strategy_contract import PlannedPitStop
from f1_rsai.modeling.pit_timing_integration import (
    PitIntegratedTimingAnalyzer,
    PitRaceTimingAdapter,
    PitTimingAdjustment,
)


def main() -> None:
    print("=" * 72)
    print("F1-RSAI PHASE 6.6D - INTEGRATED PIT TIMING")
    print("=" * 72)

    fitted = make_inference_engine()

    inference = type(fitted)(
        replace(
            fitted.artifact,
            allow_extrapolation=True,
        )
    )

    evaluator = make_evaluator(inference)

    earlier = evaluator.evaluate(make_plan(PlannedPitStop(21, "H02")))

    later = evaluator.evaluate(make_plan(PlannedPitStop(23, "H02")))

    analyzer = PitIntegratedTimingAnalyzer()
    adapter = PitRaceTimingAdapter()

    baseline = analyzer.compare(earlier, later)

    warmup = analyzer.compare(
        earlier,
        later,
        earlier_adjustments=(
            PitTimingAdjustment(
                22,
                warmup_loss_seconds=2.0,
            ),
        ),
    )

    traffic = analyzer.compare(
        earlier,
        later,
        earlier_adjustments=(
            PitTimingAdjustment(
                22,
                traffic_loss_seconds=3.0,
            ),
        ),
    )

    print("Evidence: synthetic tyre model and assumed pit loss")
    print()

    print("Earlier stop remaining time: " f"{earlier.remaining_race_time_seconds:.3f}s")

    print("Later stop remaining time: " f"{later.remaining_race_time_seconds:.3f}s")

    print("Earlier-stop advantage: " f"{baseline.earlier_advantage_seconds:.3f}s")

    print("Advantage with warm-up penalty: " f"{warmup.earlier_advantage_seconds:.3f}s")

    print("Advantage with traffic penalty: " f"{traffic.earlier_advantage_seconds:.3f}s")

    print(f"Baseline preference: {baseline.preference.value}")

    checks = 0

    assert (
        abs(adapter.build(earlier).total_time_seconds - earlier.remaining_race_time_seconds) < 1e-9
    )
    checks += 1

    assert abs(adapter.build(later).total_time_seconds - later.remaining_race_time_seconds) < 1e-9
    checks += 1

    assert (
        abs(
            baseline.earlier_advantage_seconds
            - (later.remaining_race_time_seconds - earlier.remaining_race_time_seconds)
        )
        < 1e-9
    )
    checks += 1

    assert abs(warmup.earlier_advantage_seconds - baseline.earlier_advantage_seconds + 2.0) < 1e-9
    checks += 1

    assert abs(traffic.earlier_advantage_seconds - baseline.earlier_advantage_seconds + 3.0) < 1e-9
    checks += 1

    assert (
        PitTimingLap(
            21,
            90.0,
            pit_loss_seconds=-5.0,
        ).total_time_seconds
        == 85.0
    )
    checks += 1

    assert all(lap.normalized_change is not None for lap in earlier.laps)
    checks += 1

    assert all(lap.normalized_change is not None for lap in later.laps)
    checks += 1

    assert (
        analyzer.compare(
            earlier,
            later,
        ).fingerprint()
        == baseline.fingerprint()
    )
    checks += 1

    assert not baseline.deployment_authorized
    checks += 1

    assert baseline.payload()["position_gain_established"] is False
    checks += 1

    assert baseline.payload()["historically_validated"] is False
    checks += 1

    print()
    print("=" * 72)
    print(f"VERIFICATION: {checks}/12 CHECKS PASSED")
    print("Historical timing validation: NOT ESTABLISHED")
    print("Actual position gain: NOT ESTABLISHED")
    print("Deployment authorization: NOT GRANTED")
    print("=" * 72)


if __name__ == "__main__":
    main()
