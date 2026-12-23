"""Pit-stop timing comparison and accounting tests."""

from dataclasses import replace

import pytest

from f1_rsai.modeling.pit_stop_timing import (
    PitStopTimingAnalyzer,
    PitStopTimingError,
    PitTimingLap,
    PitTimingPreference,
    PitTimingScenario,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


def make_earlier(
    warmup=0.0,
    traffic=0.0,
    pit_loss=21.0,
):
    return PitTimingScenario(
        strategy_fingerprint="a" * 64,
        pit_lap=21,
        laps=(
            PitTimingLap(
                21,
                92.0,
                pit_loss_seconds=pit_loss,
            ),
            PitTimingLap(
                22,
                89.0,
                warmup_loss_seconds=warmup,
                traffic_loss_seconds=traffic,
            ),
            PitTimingLap(23, 89.2),
            PitTimingLap(24, 89.4),
        ),
    )


def make_later(
    warmup=0.0,
    traffic=0.0,
    pit_loss=21.0,
):
    return PitTimingScenario(
        strategy_fingerprint="b" * 64,
        pit_lap=23,
        laps=(
            PitTimingLap(21, 92.0),
            PitTimingLap(22, 92.2),
            PitTimingLap(
                23,
                92.4,
                pit_loss_seconds=pit_loss,
            ),
            PitTimingLap(
                24,
                89.0,
                warmup_loss_seconds=warmup,
                traffic_loss_seconds=traffic,
            ),
        ),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"race_lap": 0},
        {"race_lap": True},
        {"driving_time_seconds": 0.0},
        {"driving_time_seconds": -1.0},
        {"driving_time_seconds": float("nan")},
        {"driving_time_seconds": float("inf")},
        {"pit_loss_seconds": float("nan")},
        {"pit_loss_seconds": float("inf")},
        {"pit_loss_seconds": float("-inf")},
        {"pit_loss_seconds": -90.0},
        {"pit_loss_seconds": -91.0},
        {"warmup_loss_seconds": -1.0},
        {"traffic_loss_seconds": -1.0},
        {"traffic_loss_seconds": float("nan")},
    ],
)
def test_invalid_lap(changes):
    with pytest.raises(TyreDegradationError):
        replace(
            PitTimingLap(21, 90.0),
            **changes,
        )


def test_lap_accounting():
    lap = PitTimingLap(
        21,
        90.0,
        pit_loss_seconds=21.0,
        warmup_loss_seconds=1.0,
        traffic_loss_seconds=2.0,
    )

    assert lap.total_time_seconds == 114.0


def test_earlier_stop_advantage():
    result = PitStopTimingAnalyzer().compare(
        make_earlier(),
        make_later(),
    )

    assert result.earlier_advantage_seconds == pytest.approx(6.0)

    assert result.preference is (PitTimingPreference.EARLIER_STOP)


def test_warmup_reduces_earlier_advantage():
    result = PitStopTimingAnalyzer().compare(
        make_earlier(warmup=2.0),
        make_later(),
    )

    assert result.earlier_advantage_seconds == pytest.approx(4.0)

    assert result.warmup_advantage_seconds == -2.0


def test_traffic_reverses_preference():
    result = PitStopTimingAnalyzer().compare(
        make_earlier(traffic=8.0),
        make_later(),
    )

    assert result.earlier_advantage_seconds == pytest.approx(-2.0)

    assert result.preference is (PitTimingPreference.LATER_STOP)


def test_later_stop_reduced_pit_loss():
    result = PitStopTimingAnalyzer().compare(
        make_earlier(),
        make_later(pit_loss=11.0),
    )

    assert result.earlier_advantage_seconds == pytest.approx(-4.0)

    assert result.pit_loss_advantage_seconds == -10.0

    assert result.preference is (PitTimingPreference.LATER_STOP)


def test_neutral_preference():
    result = PitStopTimingAnalyzer().compare(
        make_earlier(traffic=6.0),
        make_later(),
    )

    assert result.earlier_advantage_seconds == pytest.approx(0.0)

    assert result.preference is PitTimingPreference.NEUTRAL


def test_tolerance_boundary():
    result = PitStopTimingAnalyzer(
        tolerance_seconds=0.1,
    ).compare(
        make_earlier(traffic=5.9),
        make_later(),
    )

    assert result.preference is PitTimingPreference.NEUTRAL


def test_advantage_decomposition():
    result = PitStopTimingAnalyzer().compare(
        make_earlier(
            warmup=2.0,
            traffic=3.0,
        ),
        make_later(
            warmup=1.0,
            traffic=0.5,
            pit_loss=14.0,
        ),
    )

    expected = (
        result.driving_advantage_seconds
        + result.pit_loss_advantage_seconds
        + result.warmup_advantage_seconds
        + result.traffic_advantage_seconds
    )

    assert result.earlier_advantage_seconds == pytest.approx(expected)


def test_reverse_advantage():
    result = PitStopTimingAnalyzer().compare(
        make_earlier(),
        make_later(),
    )

    assert result.later_advantage_seconds == (-result.earlier_advantage_seconds)


def test_invalid_stop_order():
    with pytest.raises(PitStopTimingError):
        PitStopTimingAnalyzer().compare(
            make_later(),
            make_earlier(),
        )


def test_empty_scenario():
    with pytest.raises(PitStopTimingError):
        replace(
            make_earlier(),
            laps=(),
        )


def test_missing_comparison_lap():
    scenario = make_earlier()

    with pytest.raises(PitStopTimingError):
        replace(
            scenario,
            laps=(
                scenario.laps[0],
                scenario.laps[2],
                scenario.laps[3],
            ),
        )


def test_duplicate_lap():
    scenario = make_earlier()

    with pytest.raises(PitStopTimingError):
        replace(
            scenario,
            laps=(
                scenario.laps[0],
                scenario.laps[0],
                *scenario.laps[1:],
            ),
        )


def test_horizon_mismatch():
    later = make_later()

    extended = replace(
        later,
        laps=later.laps + (PitTimingLap(25, 89.2),),
    )

    with pytest.raises(
        PitStopTimingError,
        match="horizons must match",
    ):
        PitStopTimingAnalyzer().compare(
            make_earlier(),
            extended,
        )


def test_duplicate_strategy_fingerprint():
    later = replace(
        make_later(),
        strategy_fingerprint="a" * 64,
    )

    with pytest.raises(PitStopTimingError):
        PitStopTimingAnalyzer().compare(
            make_earlier(),
            later,
        )


def test_stop_outside_horizon():
    with pytest.raises(PitStopTimingError):
        replace(
            make_earlier(),
            pit_lap=20,
        )


def test_no_post_stop_lap():
    with pytest.raises(PitStopTimingError):
        replace(
            make_earlier(),
            pit_lap=24,
        )


def test_pit_loss_on_wrong_lap():
    scenario = make_earlier()

    with pytest.raises(PitStopTimingError):
        replace(
            scenario,
            laps=(
                scenario.laps[0],
                replace(
                    scenario.laps[1],
                    pit_loss_seconds=21.0,
                ),
                *scenario.laps[2:],
            ),
        )


def test_warmup_before_stop():
    scenario = make_earlier()

    with pytest.raises(PitStopTimingError):
        replace(
            scenario,
            laps=(
                replace(
                    scenario.laps[0],
                    warmup_loss_seconds=1.0,
                ),
                *scenario.laps[1:],
            ),
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_tolerance(tolerance):
    with pytest.raises(TyreDegradationError):
        PitStopTimingAnalyzer(
            tolerance_seconds=tolerance,
        )


def test_deterministic_result():
    analyzer = PitStopTimingAnalyzer()

    first = analyzer.compare(
        make_earlier(),
        make_later(),
    )

    second = analyzer.compare(
        make_earlier(),
        make_later(),
    )

    assert first.fingerprint() == second.fingerprint()


def test_evidence_restrictions():
    result = PitStopTimingAnalyzer().compare(
        make_earlier(),
        make_later(),
    )

    assert not result.deployment_authorized

    assert result.payload()["position_gain_established"] is False

    assert result.payload()["historically_validated"] is False
