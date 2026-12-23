"""Verify opponent pit-event handling and timing-order integrity."""

from dataclasses import replace

import pytest
from test_pit_race_time import make_evaluator, make_plan
from test_pit_traffic import make_context, make_opponent
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_overtaking import (
    PitOpponentAssessment,
    PitOpponentTrend,
    PitOvertakingAnalyzer,
    PitOvertakingConfig,
)
from f1_rsai.modeling.pit_strategy_contract import PlannedPitStop
from f1_rsai.modeling.pit_traffic_contract import (
    PitTrafficError,
)
from f1_rsai.modeling.pit_traffic_integration import (
    PitTrafficForecaster,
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


def make_assessment(**changes):
    parameters = {
        "driver_id": "OPPONENT",
        "race_lap": 21,
        "start_gap_seconds": 2.0,
        "end_gap_seconds": 0.5,
        "subject_pitted": False,
        "opponent_pitted": False,
        "configuration": PitOvertakingConfig(),
    }

    parameters.update(changes)

    return PitOpponentAssessment(**parameters)


@pytest.mark.parametrize(
    "pit_laps",
    [
        (19,),
        (20,),
        (31,),
        (23, 23),
        (25, 23),
        (True,),
        (23.5,),
        [23],
    ],
)
def test_invalid_opponent_pit_events(pit_laps):
    with pytest.raises(TyreDegradationError):
        replace(
            make_opponent(),
            pit_laps=pit_laps,
        )


def test_valid_opponent_pit_events():
    opponent = replace(
        make_opponent(),
        pit_laps=(23, 27),
    )

    assert opponent.pits_on(23)
    assert opponent.pits_on(27)
    assert not opponent.pits_on(24)


def test_default_opponent_has_no_declared_events():
    opponent = make_opponent()

    assert opponent.pit_laps == ()
    assert not opponent.pits_on(21)


@pytest.mark.parametrize("race_lap", [19, 31])
def test_event_lookup_outside_domain(race_lap):
    with pytest.raises(PitTrafficError):
        make_opponent().pits_on(race_lap)


def test_opponent_event_fingerprint():
    original = make_opponent()

    modified = replace(
        original,
        pit_laps=(23,),
    )

    assert original.fingerprint() != modified.fingerprint()


def test_context_binds_opponent_events():
    original = make_opponent()

    modified = replace(
        original,
        pit_laps=(23,),
    )

    assert make_context(original).fingerprint() != make_context(modified).fingerprint()


@pytest.mark.parametrize(
    ("subject_pitted", "opponent_pitted"),
    [
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_pit_affected_assessment(
    subject_pitted,
    opponent_pitted,
):
    result = make_assessment(
        subject_pitted=subject_pitted,
        opponent_pitted=opponent_pitted,
    )

    assert result.pit_affected
    assert result.trend == PitOpponentTrend.PIT_AFFECTED
    assert not result.passing_opportunity
    assert result.projected_laps_to_catch is None


def test_normal_assessment_not_pit_affected():
    result = make_assessment()

    assert not result.pit_affected
    assert result.passing_opportunity
    assert result.trend == PitOpponentTrend.CLOSING


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (0.5, -0.5),
        (-0.5, 0.5),
    ],
)
def test_opponent_pit_order_change_not_overtake(start, end):
    result = make_assessment(
        start_gap_seconds=start,
        end_gap_seconds=end,
        opponent_pitted=True,
    )

    assert result.trend == PitOpponentTrend.PIT_AFFECTED


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (0.0, 0.0),
        (0.5, 0.0),
        (0.0, -0.5),
        (-0.5, 0.0),
        (0.0, 0.5),
    ],
)
def test_exact_timing_tie(start, end):
    result = make_assessment(
        start_gap_seconds=start,
        end_gap_seconds=end,
    )

    assert result.trend == PitOpponentTrend.TIMING_TIE
    assert not result.passing_opportunity
    assert result.projected_laps_to_catch is None


def test_pit_event_takes_precedence_over_tie():
    result = make_assessment(
        start_gap_seconds=0.0,
        end_gap_seconds=0.0,
        opponent_pitted=True,
    )

    assert result.trend == PitOpponentTrend.PIT_AFFECTED


@pytest.mark.parametrize(
    "value",
    [None, 0, 1, "true"],
)
def test_invalid_opponent_pit_indicator(value):
    with pytest.raises(PitTrafficError):
        make_assessment(opponent_pitted=value)


def test_opponent_event_in_assessment_fingerprint():
    original = make_assessment()

    modified = replace(
        original,
        opponent_pitted=True,
    )

    assert original.fingerprint() != modified.fingerprint()


def make_forecast(hierarchy, *opponents, stops=()):
    baseline = make_evaluator(hierarchy).evaluate(make_plan(*stops))

    return PitTrafficForecaster().evaluate(
        baseline,
        make_context(*opponents),
    )


def test_opponent_events_propagate_to_assessments(hierarchy):
    opponent = replace(
        make_opponent(),
        pit_laps=(23, 27),
    )

    forecast = make_forecast(
        hierarchy,
        opponent,
    )

    result = PitOvertakingAnalyzer().evaluate(forecast)

    assert tuple(assessment.race_lap for assessment in result.pit_affected_assessments) == (23, 27)

    assert all(assessment.opponent_pitted for assessment in result.pit_affected_assessments)


def test_subject_and_opponent_pit_same_lap(hierarchy):
    opponent = replace(
        make_opponent(),
        pit_laps=(25,),
    )

    forecast = make_forecast(
        hierarchy,
        opponent,
        stops=(PlannedPitStop(25, "H02"),),
    )

    result = PitOvertakingAnalyzer().evaluate(forecast)

    assert len(result.pit_affected_assessments) == 1

    assessment = result.pit_affected_assessments[0]

    assert assessment.subject_pitted
    assert assessment.opponent_pitted
    assert assessment.race_lap == 25


def test_opponent_specific_event_isolation(hierarchy):
    first = replace(
        make_opponent("A"),
        pit_laps=(23,),
    )

    second = make_opponent("B")

    forecast = make_forecast(
        hierarchy,
        first,
        second,
    )

    result = PitOvertakingAnalyzer().evaluate(forecast)

    assert len(result.pit_affected_assessments) == 1

    assessment = result.pit_affected_assessments[0]

    assert assessment.driver_id == "A"
    assert assessment.race_lap == 23


def test_pit_events_excluded_from_passes_and_losses(hierarchy):
    opponent = replace(
        make_opponent(),
        pit_laps=(23, 25, 27),
    )

    forecast = make_forecast(
        hierarchy,
        opponent,
    )

    result = PitOvertakingAnalyzer().evaluate(forecast)

    assert all(
        assessment.race_lap not in opponent.pit_laps for assessment in result.projected_passes
    )

    assert all(
        assessment.race_lap not in opponent.pit_laps for assessment in result.projected_losses
    )

    assert all(assessment.race_lap not in opponent.pit_laps for assessment in result.opportunities)


def test_declared_events_do_not_add_duplicate_pit_loss(hierarchy):
    original = make_opponent()

    modified = replace(
        original,
        pit_laps=(23,),
    )

    first = make_forecast(hierarchy, original)
    second = make_forecast(hierarchy, modified)

    assert first.remaining_race_time_seconds == pytest.approx(second.remaining_race_time_seconds)

    assert first.total_traffic_loss_seconds == pytest.approx(second.total_traffic_loss_seconds)

    assert first.fingerprint() != second.fingerprint()


def test_event_tampering_rejected(hierarchy):
    opponent = replace(
        make_opponent(),
        pit_laps=(23,),
    )

    forecast = make_forecast(
        hierarchy,
        opponent,
    )

    result = PitOvertakingAnalyzer().evaluate(forecast)

    assessments = tuple(
        replace(assessment, opponent_pitted=False) for assessment in result.assessments
    )

    with pytest.raises(PitTrafficError):
        replace(
            result,
            assessments=assessments,
        )


def test_event_analysis_determinism(hierarchy):
    opponent = replace(
        make_opponent(),
        pit_laps=(23, 27),
    )

    forecast = make_forecast(
        hierarchy,
        opponent,
    )

    analyzer = PitOvertakingAnalyzer()

    first = analyzer.evaluate(forecast)
    second = analyzer.evaluate(forecast)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_event_evidence_boundary(hierarchy):
    opponent = replace(
        make_opponent(),
        pit_laps=(23,),
    )

    forecast = make_forecast(
        hierarchy,
        opponent,
    )

    result = PitOvertakingAnalyzer().evaluate(forecast)

    payload = result.payload()

    assert payload["declared_opponent_pit_events_used"] is True
    assert payload["opponent_pit_events_identified"] is False

    assert payload["opponent_pit_event_completeness_verified"] is False

    assert payload["physical_overtakes_verified"] is False
    assert not result.deployment_authorized
