"""Integrated pit timing, signed accounting and normalization tests."""

from dataclasses import replace

import pytest
from test_pit_race_time import make_evaluator, make_plan
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_race_time_contract import PitRaceTimeError
from f1_rsai.modeling.pit_stop_timing import (
    PitStopTimingAnalyzer,
    PitStopTimingError,
    PitTimingLap,
)
from f1_rsai.modeling.pit_strategy_contract import PlannedPitStop
from f1_rsai.modeling.pit_timing_integration import (
    PitIntegratedTimingAnalyzer,
    PitRaceTimingAdapter,
    PitTimingAdjustment,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


@pytest.fixture(scope="module")
def inference():
    fitted = make_inference_engine()

    return type(fitted)(
        replace(
            fitted.artifact,
            allow_extrapolation=True,
        )
    )


@pytest.fixture
def forecasts(inference):
    evaluator = make_evaluator(inference)

    earlier = evaluator.evaluate(make_plan(PlannedPitStop(21, "H02")))

    later = evaluator.evaluate(make_plan(PlannedPitStop(23, "H02")))

    return earlier, later


@pytest.mark.parametrize(
    ("loss", "expected"),
    [
        (-5.0, 85.0),
        (-1.0, 89.0),
        (0.0, 90.0),
        (21.0, 111.0),
    ],
)
def test_signed_pit_loss(loss, expected):
    lap = PitTimingLap(
        21,
        90.0,
        pit_loss_seconds=loss,
    )

    assert lap.total_time_seconds == expected


def test_negative_pit_loss_with_additional_losses():
    lap = PitTimingLap(
        21,
        90.0,
        pit_loss_seconds=-5.0,
        warmup_loss_seconds=1.0,
        traffic_loss_seconds=2.0,
    )

    assert lap.total_time_seconds == 88.0


@pytest.mark.parametrize(
    "loss",
    [
        -90.0,
        -100.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_signed_lap_total(loss):
    with pytest.raises(TyreDegradationError):
        PitTimingLap(
            21,
            90.0,
            pit_loss_seconds=loss,
        )


def test_full_forecast_accounting(forecasts):
    earlier, _ = forecasts

    scenario = PitRaceTimingAdapter().build(earlier)

    assert scenario.total_time_seconds == pytest.approx(earlier.remaining_race_time_seconds)


def test_forecast_fingerprint_binding(forecasts):
    earlier, _ = forecasts

    scenario = PitRaceTimingAdapter().build(earlier)

    assert scenario.strategy_fingerprint == earlier.fingerprint()


def test_pit_loss_assigned_once(forecasts):
    earlier, _ = forecasts

    scenario = PitRaceTimingAdapter().build(earlier)

    nonzero = [lap for lap in scenario.laps if lap.pit_loss_seconds != 0.0]

    assert len(nonzero) == 1
    assert nonzero[0].race_lap == 21
    assert nonzero[0].pit_loss_seconds == 21.0


def test_comparison_horizon(forecasts):
    earlier, _ = forecasts

    scenario = PitRaceTimingAdapter().build(
        earlier,
        end_lap=25,
    )

    assert scenario.start_lap == 21
    assert scenario.end_lap == 25
    assert len(scenario.laps) == 5


@pytest.mark.parametrize("end_lap", [20, 21, 31])
def test_invalid_horizon(forecasts, end_lap):
    earlier, _ = forecasts

    with pytest.raises(TyreDegradationError):
        PitRaceTimingAdapter().build(
            earlier,
            end_lap=end_lap,
        )


def test_no_stop_rejected(inference):
    result = make_evaluator(inference).evaluate(make_plan())

    with pytest.raises(PitStopTimingError):
        PitRaceTimingAdapter().build(result)


def test_two_stops_rejected(inference):
    result = make_evaluator(inference).evaluate(
        make_plan(
            PlannedPitStop(23, "H02"),
            PlannedPitStop(27, "H03"),
        )
    )

    with pytest.raises(PitStopTimingError):
        PitRaceTimingAdapter().build(result)


def test_integrated_timing_advantage(forecasts):
    earlier, later = forecasts

    result = PitIntegratedTimingAnalyzer().compare(
        earlier,
        later,
    )

    assert result.earlier_advantage_seconds == pytest.approx(
        later.remaining_race_time_seconds - earlier.remaining_race_time_seconds
    )


def test_warmup_penalty_applied(forecasts):
    earlier, later = forecasts

    analyzer = PitIntegratedTimingAnalyzer()

    baseline = analyzer.compare(earlier, later)

    adjusted = analyzer.compare(
        earlier,
        later,
        earlier_adjustments=(
            PitTimingAdjustment(
                22,
                warmup_loss_seconds=2.0,
            ),
        ),
    )

    assert adjusted.earlier_advantage_seconds == pytest.approx(
        baseline.earlier_advantage_seconds - 2.0
    )

    assert adjusted.warmup_advantage_seconds == -2.0


def test_traffic_penalty_applied(forecasts):
    earlier, later = forecasts

    analyzer = PitIntegratedTimingAnalyzer()

    baseline = analyzer.compare(earlier, later)

    adjusted = analyzer.compare(
        earlier,
        later,
        later_adjustments=(
            PitTimingAdjustment(
                24,
                traffic_loss_seconds=3.0,
            ),
        ),
    )

    assert adjusted.earlier_advantage_seconds == pytest.approx(
        baseline.earlier_advantage_seconds + 3.0
    )

    assert adjusted.traffic_advantage_seconds == 3.0


def test_duplicate_adjustments_rejected(forecasts):
    earlier, _ = forecasts

    with pytest.raises(
        PitStopTimingError,
        match="Duplicate",
    ):
        PitRaceTimingAdapter().build(
            earlier,
            adjustments=(
                PitTimingAdjustment(22),
                PitTimingAdjustment(22),
            ),
        )


@pytest.mark.parametrize("lap", [20, 31])
def test_adjustment_outside_horizon(forecasts, lap):
    earlier, _ = forecasts

    with pytest.raises(PitStopTimingError):
        PitRaceTimingAdapter().build(
            earlier,
            adjustments=(PitTimingAdjustment(lap),),
        )


def test_premature_warmup_rejected(forecasts):
    earlier, _ = forecasts

    with pytest.raises(PitStopTimingError):
        PitRaceTimingAdapter().build(
            earlier,
            adjustments=(
                PitTimingAdjustment(
                    21,
                    warmup_loss_seconds=1.0,
                ),
            ),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"race_lap": 0},
        {"warmup_loss_seconds": -1.0},
        {"traffic_loss_seconds": -1.0},
        {"warmup_loss_seconds": float("nan")},
        {"traffic_loss_seconds": float("inf")},
    ],
)
def test_invalid_adjustment(changes):
    with pytest.raises(TyreDegradationError):
        replace(
            PitTimingAdjustment(22),
            **changes,
        )


def test_reversed_stop_order_rejected(forecasts):
    earlier, later = forecasts

    with pytest.raises(PitStopTimingError):
        PitIntegratedTimingAnalyzer().compare(
            later,
            earlier,
        )


def test_different_replacement_set_rejected(inference):
    evaluator = make_evaluator(inference)

    earlier = evaluator.evaluate(make_plan(PlannedPitStop(21, "H02")))

    later = evaluator.evaluate(make_plan(PlannedPitStop(23, "H03")))

    with pytest.raises(
        PitStopTimingError,
        match="same replacement tyre set",
    ):
        PitIntegratedTimingAnalyzer().compare(
            earlier,
            later,
        )


def test_comparison_deterministic(forecasts):
    earlier, later = forecasts

    analyzer = PitIntegratedTimingAnalyzer()

    first = analyzer.compare(earlier, later)
    second = analyzer.compare(earlier, later)

    assert first.fingerprint() == second.fingerprint()


def test_signed_loss_preserved_in_comparison(forecasts):
    earlier, later = forecasts

    adapter = PitRaceTimingAdapter()

    early_scenario = adapter.build(earlier)
    late_scenario = adapter.build(later)

    changed = replace(
        early_scenario,
        laps=tuple(
            replace(lap, pit_loss_seconds=-5.0) if lap.race_lap == early_scenario.pit_lap else lap
            for lap in early_scenario.laps
        ),
    )

    result = PitStopTimingAnalyzer().compare(
        changed,
        late_scenario,
    )

    assert result.pit_loss_advantage_seconds == 26.0


def test_normalization_present(forecasts):
    earlier, later = forecasts

    for forecast in (earlier, later):
        for lap in forecast.laps:
            assert lap.normalized_change is not None

            assert lap.normalized_change.total_change_seconds == pytest.approx(
                lap.tyre_change_seconds
            )


def test_normalization_fingerprint_present(forecasts):
    earlier, _ = forecasts

    lap = earlier.laps[0]

    assert lap.normalized_change is not None

    assert lap.payload()["normalized_change_fingerprint"] == (lap.normalized_change.fingerprint())


def test_normalized_state_tampering_rejected(forecasts):
    earlier, _ = forecasts

    lap = earlier.laps[0]

    assert lap.normalized_change is not None

    normalized = lap.normalized_change

    changed = replace(
        normalized,
        baseline=replace(
            normalized.baseline,
            state=replace(
                normalized.baseline.state,
                tyre_age_laps=11.0,
            ),
        ),
    )

    with pytest.raises(
        PitRaceTimeError,
        match="Normalized tyre state mismatch",
    ):
        replace(
            lap,
            normalized_change=changed,
        )


def test_evidence_restrictions(forecasts):
    earlier, later = forecasts

    result = PitIntegratedTimingAnalyzer().compare(
        earlier,
        later,
    )

    payload = result.payload()

    assert payload["position_gain_established"] is False
    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False
