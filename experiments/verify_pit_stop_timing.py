"""Offline compound normalization and pit-stop timing verification."""

import sys
from dataclasses import replace
from math import isclose
from pathlib import Path

from f1_rsai.modeling.pit_compound_normalization import (
    PitCompoundNormalizer,
    PitCompoundState,
)
from f1_rsai.modeling.pit_stop_timing import (
    PitStopTimingAnalyzer,
    PitTimingPreference,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)


def main() -> int:
    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[1] / "tests" / "modeling"),
    )

    from test_pit_stop_timing import (
        make_earlier,
        make_later,
    )
    from tyre_calibration_fixtures import (
        make_inference_engine,
    )

    fitted = make_inference_engine()

    inference = type(fitted)(
        replace(
            fitted.artifact,
            allow_extrapolation=True,
        )
    )

    normalizer = PitCompoundNormalizer(
        inference,
        reference_age_laps=5.0,
    )

    print("=" * 72)
    print("F1-RSAI PHASE 6.6A - COMPOUND NORMALIZATION AND STOP TIMING")
    print("=" * 72)
    print("Evidence: synthetic tyre model and assumed timing scenarios")
    print()

    print("SIGNED DEGRADATION NORMALIZATION")
    print("-" * 72)

    passed = 0

    values = {}

    for age in (1.0, 3.0, 5.0, 10.0, 15.0):
        state = PitCompoundState(
            compound=TyreDegradationCompound.HARD,
            tyre_age_laps=age,
            driver_id="D00",
            circuit_id="circuit_a",
        )

        result = normalizer.normalize(state)

        values[age] = result.signed_degradation_seconds

        print(f"Age {age:5.1f}: " f"{result.signed_degradation_seconds:+.6f}s")

    assert values[1.0] < 0.0
    passed += 1

    assert values[3.0] < 0.0
    passed += 1

    assert values[5.0] == 0.0
    passed += 1

    assert values[10.0] > 0.0
    passed += 1

    assert values[15.0] > values[10.0]
    passed += 1

    assert list(values.values()) == sorted(values.values())
    passed += 1

    analyzer = PitStopTimingAnalyzer()

    scenarios = (
        (
            "CLEAN_AIR",
            make_earlier(),
            make_later(),
            6.0,
            PitTimingPreference.EARLIER_STOP,
        ),
        (
            "EARLY_TYRE_WARMUP",
            make_earlier(warmup=2.0),
            make_later(),
            4.0,
            PitTimingPreference.EARLIER_STOP,
        ),
        (
            "EARLY_TRAFFIC",
            make_earlier(traffic=8.0),
            make_later(),
            -2.0,
            PitTimingPreference.LATER_STOP,
        ),
        (
            "LATER_REDUCED_PIT_LOSS",
            make_earlier(),
            make_later(pit_loss=11.0),
            -4.0,
            PitTimingPreference.LATER_STOP,
        ),
        (
            "NEUTRAL",
            make_earlier(traffic=6.0),
            make_later(),
            0.0,
            PitTimingPreference.NEUTRAL,
        ),
    )

    for (
        name,
        earlier,
        later,
        expected_advantage,
        expected_preference,
    ) in scenarios:
        result = analyzer.compare(
            earlier,
            later,
        )

        print()
        print(name)
        print("-" * 72)

        print(f"Earlier stop: lap {earlier.pit_lap}")

        print(f"Later stop: lap {later.pit_lap}")

        print(f"Earlier scenario: " f"{earlier.total_time_seconds:.3f}s")

        print(f"Later scenario: " f"{later.total_time_seconds:.3f}s")

        print(f"Earlier advantage: " f"{result.earlier_advantage_seconds:+.3f}s")

        print(f"Driving contribution: " f"{result.driving_advantage_seconds:+.3f}s")

        print(f"Pit-loss contribution: " f"{result.pit_loss_advantage_seconds:+.3f}s")

        print(f"Warm-up contribution: " f"{result.warmup_advantage_seconds:+.3f}s")

        print(f"Traffic contribution: " f"{result.traffic_advantage_seconds:+.3f}s")

        print(f"Preference: {result.preference.value}")

        assert isclose(
            result.earlier_advantage_seconds,
            expected_advantage,
            abs_tol=1e-9,
        )
        passed += 1

        assert result.preference is expected_preference
        passed += 1

        expected_total = (
            result.driving_advantage_seconds
            + result.pit_loss_advantage_seconds
            + result.warmup_advantage_seconds
            + result.traffic_advantage_seconds
        )

        assert isclose(
            result.earlier_advantage_seconds,
            expected_total,
            abs_tol=1e-9,
        )
        passed += 1

        assert not result.deployment_authorized
        passed += 1

    print()
    print("=" * 72)
    print(f"VERIFICATION: {passed}/26 CHECKS PASSED")
    print("Historical compound validation: NOT ESTABLISHED")
    print("Actual position gain: NOT ESTABLISHED")
    print("Deployment authorization: NOT GRANTED")
    print("=" * 72)

    assert passed == 26

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
