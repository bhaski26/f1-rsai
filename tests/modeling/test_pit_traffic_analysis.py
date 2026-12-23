"""Verify traffic-aware timing and opponent opportunity analysis."""

from dataclasses import replace

import pytest
from test_pit_race_time import make_evaluator, make_plan
from test_pit_traffic import (
    make_context,
    make_opponent,
)
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_overtaking import (
    PitOpponentAssessment,
    PitOpponentTrend,
    PitOvertakingAnalyzer,
    PitOvertakingConfig,
)
from f1_rsai.modeling.pit_stop_timing import (
    PitTimingPreference,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PlannedPitStop,
)
from f1_rsai.modeling.pit_traffic_contract import (
    PitTrafficConfig,
    PitTrafficError,
)
from f1_rsai.modeling.pit_traffic_integration import (
    PitTrafficForecaster,
)
from f1_rsai.modeling.pit_traffic_timing import (
    PitTrafficTimingAnalyzer,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


@pytest.fixture(scope="module")
def hierarchy():
    engine = make_inference_engine()

    return type(engine)(
        replace(
            engine.artifact,
            allow_extrapolation=True,
        )
    )


@pytest.fixture(scope="module")
def baselines(hierarchy):
    evaluator = make_evaluator(hierarchy)

    earlier = evaluator.evaluate(
        make_plan(
            PlannedPitStop(21, "H02"),
        )
    )

    later = evaluator.evaluate(
        make_plan(
            PlannedPitStop(23, "H02"),
        )
    )

    return earlier, later


def make_forecasts(
    baselines,
    context=None,
    configuration=None,
):
    if context is None:
        context = make_context()

    forecaster = PitTrafficForecaster(configuration)

    return tuple(
        forecaster.evaluate(
            baseline,
            context,
        )
        for baseline in baselines
    )


def make_assessment(
    start=2.0,
    end=0.5,
    pitted=False,
):
    return PitOpponentAssessment(
        driver_id="OPPONENT",
        race_lap=21,
        start_gap_seconds=start,
        end_gap_seconds=end,
        subject_pitted=pitted,
        configuration=PitOvertakingConfig(),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"opportunity_gap_seconds": 0.0},
        {"opportunity_gap_seconds": -1.0},
        {"opportunity_gap_seconds": float("nan")},
        {"minimum_closing_rate_seconds": -1.0},
        {"minimum_closing_rate_seconds": 0.001},
        {"stable_tolerance_seconds": -1.0},
        {"stable_tolerance_seconds": 0.2},
        {"stable_tolerance_seconds": float("inf")},
    ],
)
def test_invalid_overtaking_configuration(changes):
    with pytest.raises(TyreDegradationError):
        PitOvertakingConfig(**changes)


@pytest.mark.parametrize(
    ("start", "end", "trend"),
    [
        (2.0, 0.5, PitOpponentTrend.CLOSING),
        (0.5, 2.0, PitOpponentTrend.SEPARATING),
        (2.0, 2.0, PitOpponentTrend.STABLE),
        (2.0, 2.005, PitOpponentTrend.STABLE),
        (0.5, -0.5, PitOpponentTrend.PROJECTED_PASS),
        (-0.5, 0.5, PitOpponentTrend.PROJECTED_LOSS),
        (-2.0, -0.5, PitOpponentTrend.CLOSING),
        (-0.5, -2.0, PitOpponentTrend.SEPARATING),
    ],
)
def test_opponent_trends(start, end, trend):
    result = make_assessment(start, end)

    assert result.trend == trend


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (2.0, 0.5, True),
        (2.0, 1.0, True),
        (2.0, 1.5, False),
        (0.5, 0.49, False),
        (0.5, 0.8, False),
        (-0.5, 0.5, False),
        (0.5, -0.5, False),
        (0.5, 0.0, False),
    ],
)
def test_passing_opportunity(start, end, expected):
    assert make_assessment(start, end).passing_opportunity is expected


def test_closing_rate():
    result = make_assessment(2.0, 0.5)

    assert result.closing_rate_seconds == pytest.approx(1.5)


def test_projected_catch_time():
    result = make_assessment(2.0, 1.0)

    assert result.projected_laps_to_catch == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (1.0, 2.0),
        (1.0, 1.0),
        (1.0, 0.99),
        (1.0, -0.5),
        (-1.0, -2.0),
        (-1.0, 0.5),
    ],
)
def test_catch_time_unavailable(start, end):
    assert make_assessment(start, end).projected_laps_to_catch is None


def test_pit_affected_order_change():
    result = make_assessment(
        0.5,
        -0.5,
        pitted=True,
    )

    assert result.trend == PitOpponentTrend.PIT_AFFECTED
    assert not result.passing_opportunity
    assert result.projected_laps_to_catch is None


def test_assessment_fingerprint():
    first = make_assessment()
    second = make_assessment(end=0.6)

    assert first.fingerprint() != second.fingerprint()
    assert first.fingerprint() == make_assessment().fingerprint()


def test_clean_air_timing_equivalence(baselines):
    earlier, later = make_forecasts(baselines)

    result = PitTrafficTimingAnalyzer().compare(
        earlier,
        later,
    )

    expected = baselines[1].remaining_race_time_seconds - baselines[0].remaining_race_time_seconds

    assert result.earlier_advantage_seconds == pytest.approx(expected)

    assert result.traffic_advantage_seconds == 0
    assert result.preference == PitTimingPreference.EARLIER_STOP


def test_traffic_timing_decomposition(baselines):
    earlier, later = make_forecasts(
        baselines,
        make_context(make_opponent()),
    )

    result = PitTrafficTimingAnalyzer().compare(
        earlier,
        later,
    )

    assert result.earlier_advantage_seconds == pytest.approx(
        result.driving_advantage_seconds
        + result.pit_loss_advantage_seconds
        + result.traffic_advantage_seconds
    )


def test_timing_advantage_sign(baselines):
    earlier, later = make_forecasts(baselines)

    result = PitTrafficTimingAnalyzer().compare(
        earlier,
        later,
    )

    assert result.later_advantage_seconds == pytest.approx(-result.earlier_advantage_seconds)


def test_partial_horizon(baselines):
    earlier, later = make_forecasts(baselines)

    result = PitTrafficTimingAnalyzer().compare(
        earlier,
        later,
        end_lap=25,
    )

    assert result.end_lap == 25

    assert result.earlier_time_seconds == pytest.approx(
        sum(lap.total_time_seconds for lap in earlier.laps if lap.race_lap <= 25)
    )


@pytest.mark.parametrize("end_lap", [20, 21, 22, 23, 31])
def test_invalid_comparison_horizon(baselines, end_lap):
    earlier, later = make_forecasts(baselines)

    with pytest.raises(PitTrafficError):
        PitTrafficTimingAnalyzer().compare(
            earlier,
            later,
            end_lap=end_lap,
        )


def test_reversed_strategy_order(baselines):
    earlier, later = make_forecasts(baselines)

    with pytest.raises(PitTrafficError):
        PitTrafficTimingAnalyzer().compare(
            later,
            earlier,
        )


def test_same_strategy_rejected(baselines):
    earlier, _ = make_forecasts(baselines)

    with pytest.raises(PitTrafficError):
        PitTrafficTimingAnalyzer().compare(
            earlier,
            earlier,
        )


def test_context_mismatch(baselines):
    earlier, _ = make_forecasts(baselines)

    _, later = make_forecasts(
        baselines,
        make_context(make_opponent()),
    )

    with pytest.raises(PitTrafficError):
        PitTrafficTimingAnalyzer().compare(
            earlier,
            later,
        )


def test_traffic_configuration_mismatch(baselines):
    earlier, _ = make_forecasts(baselines)

    _, later = make_forecasts(
        baselines,
        configuration=PitTrafficConfig(
            maximum_close_following_loss_seconds=1.0,
        ),
    )

    with pytest.raises(PitTrafficError):
        PitTrafficTimingAnalyzer().compare(
            earlier,
            later,
        )


def test_different_replacement_set(
    hierarchy,
    baselines,
):
    earlier, _ = make_forecasts(baselines)

    alternative = make_evaluator(hierarchy).evaluate(
        make_plan(
            PlannedPitStop(23, "H03"),
        )
    )

    later = PitTrafficForecaster().evaluate(
        alternative,
        make_context(),
    )

    with pytest.raises(PitTrafficError):
        PitTrafficTimingAnalyzer().compare(
            earlier,
            later,
        )


def test_neutral_tolerance(baselines):
    earlier, later = make_forecasts(baselines)

    result = PitTrafficTimingAnalyzer(
        tolerance_seconds=100.0,
    ).compare(
        earlier,
        later,
    )

    assert result.preference == PitTimingPreference.NEUTRAL


def test_clean_air_does_not_reverse_preference(baselines):
    earlier, later = make_forecasts(baselines)

    result = PitTrafficTimingAnalyzer().compare(
        earlier,
        later,
    )

    assert not result.traffic_reverses_preference


def test_traffic_timing_determinism(baselines):
    earlier, later = make_forecasts(
        baselines,
        make_context(make_opponent()),
    )

    analyzer = PitTrafficTimingAnalyzer()

    first = analyzer.compare(earlier, later)
    second = analyzer.compare(earlier, later)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_timing_evidence_boundary(baselines):
    earlier, later = make_forecasts(baselines)

    result = PitTrafficTimingAnalyzer().compare(
        earlier,
        later,
    )

    assert not result.deployment_authorized
    assert result.payload()["historically_validated"] is False
    assert result.payload()["position_gain_established"] is False


def test_no_opponent_assessments(baselines):
    earlier, _ = make_forecasts(baselines)

    result = PitOvertakingAnalyzer().evaluate(earlier)

    assert result.assessments == ()
    assert result.opportunities == ()
    assert result.projected_passes == ()


def test_assessment_count(baselines):
    earlier, _ = make_forecasts(
        baselines,
        make_context(
            make_opponent("A", 1799.5),
            make_opponent("B", 1801.0),
        ),
    )

    result = PitOvertakingAnalyzer().evaluate(earlier)

    assert len(result.assessments) == 20
    assert len(result.pit_affected_assessments) == 2


def test_assessment_ordering(baselines):
    earlier, _ = make_forecasts(
        baselines,
        make_context(
            make_opponent("B", 1801.0),
            make_opponent("A", 1799.5),
        ),
    )

    result = PitOvertakingAnalyzer().evaluate(earlier)

    assert tuple(
        (
            assessment.race_lap,
            assessment.driver_id,
        )
        for assessment in result.assessments
    ) == tuple((race_lap, driver_id) for race_lap in range(21, 31) for driver_id in ("A", "B"))


def test_assessment_gap_accounting(baselines):
    opponent = make_opponent()

    earlier, _ = make_forecasts(
        baselines,
        make_context(opponent),
    )

    result = PitOvertakingAnalyzer().evaluate(earlier)

    for assessment, lap in zip(
        result.assessments,
        earlier.laps,
        strict=True,
    ):
        assert assessment.start_gap_seconds == pytest.approx(
            lap.start_time_seconds - opponent.passage_at(lap.race_lap - 1)
        )

        assert assessment.end_gap_seconds == pytest.approx(
            lap.end_time_seconds - opponent.passage_at(lap.race_lap)
        )


def test_pit_lap_not_counted_as_overtake(baselines):
    earlier, _ = make_forecasts(
        baselines,
        make_context(make_opponent()),
    )

    result = PitOvertakingAnalyzer().evaluate(earlier)

    assert all(assessment.race_lap != 21 for assessment in result.projected_passes)

    assert all(assessment.race_lap != 21 for assessment in result.projected_losses)


def test_assessment_tampering_rejected(baselines):
    earlier, _ = make_forecasts(
        baselines,
        make_context(make_opponent()),
    )

    result = PitOvertakingAnalyzer().evaluate(earlier)

    with pytest.raises(PitTrafficError):
        replace(
            result,
            assessments=result.assessments[:-1],
        )


def test_overtaking_determinism(baselines):
    earlier, _ = make_forecasts(
        baselines,
        make_context(make_opponent()),
    )

    analyzer = PitOvertakingAnalyzer()

    first = analyzer.evaluate(earlier)
    second = analyzer.evaluate(earlier)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_overtaking_evidence_boundary(baselines):
    earlier, _ = make_forecasts(
        baselines,
        make_context(make_opponent()),
    )

    result = PitOvertakingAnalyzer().evaluate(earlier)

    assert not result.deployment_authorized

    assert result.payload()["physical_overtakes_verified"] is False

    assert result.payload()["overtaking_probability_calibrated"] is False
