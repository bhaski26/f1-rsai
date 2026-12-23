"""Verify sequential neutralized field evolution and strategy search."""

from dataclasses import replace

import pytest
from test_pit_neutralization import (
    GREEN,
    SC,
    VSC,
    make_forecaster,
    make_optimizer,
    make_scenario,
)
from test_pit_race_time import make_plan
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_field_compression import (
    PitFieldCompressionConfig,
    PitFieldEntry,
    PitFieldSnapshot,
)
from f1_rsai.modeling.pit_lane_availability import (
    PitLaneAvailability,
    PitLaneClosure,
)
from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionInterval,
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_neutralized_field import (
    PitFieldEvolutionConfig,
    PitFieldEvolutionModel,
    PitFieldLapInput,
    PitFieldLapScenario,
)
from f1_rsai.modeling.pit_neutralized_field_integration import (
    PitNeutralizedFieldContext,
    PitNeutralizedFieldForecaster,
    PitOpponentConditionSchedule,
)
from f1_rsai.modeling.pit_neutralized_field_optimizer import (
    PitFieldObjective,
    PitNeutralizedFieldOptimizer,
    field_ranking_key,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    PlannedPitStop,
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


def make_field():
    return PitFieldSnapshot(
        race_lap=20,
        entries=(
            PitFieldEntry("A", 0.0),
            PitFieldEntry("B", 4.0),
            PitFieldEntry("C", 10.0),
        ),
    )


def make_lap(
    condition=GREEN,
    *,
    race_lap=21,
    times=(90.0, 90.0, 90.0),
):
    return PitFieldLapScenario(
        race_lap=race_lap,
        condition=condition,
        drivers=tuple(
            PitFieldLapInput(driver_id, time)
            for driver_id, time in zip(
                ("A", "B", "C"),
                times,
                strict=True,
            )
        ),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"safety_car_restart_loss_seconds": -1.0},
        {"virtual_safety_car_restart_loss_seconds": -1.0},
        {"safety_car_restart_loss_seconds": float("nan")},
        {"virtual_safety_car_restart_loss_seconds": float("inf")},
    ],
)
def test_invalid_restart_configuration(changes):
    with pytest.raises(TyreDegradationError):
        PitFieldEvolutionConfig(**changes)


@pytest.mark.parametrize(
    "driving",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_driver_time(driving):
    with pytest.raises(TyreDegradationError):
        PitFieldLapInput("A", driving)


def test_pit_loss_requires_stop():
    with pytest.raises(PitNeutralizationError):
        PitFieldLapInput(
            "A",
            90.0,
            pit_loss_seconds=20.0,
        )


def test_signed_pit_loss():
    result = PitFieldLapInput(
        "A",
        90.0,
        pit_loss_seconds=-2.0,
        pitted=True,
    )

    assert result.total_time_seconds == 88.0


def test_nonpositive_total_time_rejected():
    with pytest.raises(PitNeutralizationError):
        PitFieldLapInput(
            "A",
            90.0,
            pit_loss_seconds=-90.0,
            pitted=True,
        )


def test_duplicate_driver_rejected():
    with pytest.raises(PitNeutralizationError):
        PitFieldLapScenario(
            race_lap=21,
            condition=GREEN,
            drivers=(
                PitFieldLapInput("A", 90.0),
                PitFieldLapInput("A", 91.0),
            ),
        )


def test_green_equal_pace_preserves_gaps():
    result = PitFieldEvolutionModel().advance(
        make_field(),
        make_lap(),
        GREEN,
    )

    assert result.after.gap_for("B") == 4.0
    assert result.after.gap_for("C") == 10.0
    assert not result.order_changed
    assert result.compression_seconds == 0


def test_safety_car_compresses_field():
    result = PitFieldEvolutionModel().advance(
        make_field(),
        make_lap(SC),
        GREEN,
    )

    assert result.after.gap_for("B") == 2.0
    assert result.after.gap_for("C") == 5.0
    assert result.compression_seconds == 5.0


def test_vsc_does_not_compress_field():
    result = PitFieldEvolutionModel().advance(
        make_field(),
        make_lap(VSC),
        GREEN,
    )

    assert result.after.gap_for("B") == 4.0
    assert result.after.gap_for("C") == 10.0
    assert result.compression_seconds == 0


def test_sequential_safety_car_compression():
    model = PitFieldEvolutionModel()

    first = model.advance(
        make_field(),
        make_lap(SC),
        GREEN,
    )

    second = model.advance(
        first.after,
        make_lap(
            SC,
            race_lap=22,
        ),
        SC,
    )

    assert second.after.gap_for("B") == 1.0
    assert second.after.gap_for("C") == 2.5


def test_faster_driver_changes_timing_order():
    result = PitFieldEvolutionModel().advance(
        make_field(),
        make_lap(
            times=(90.0, 85.0, 90.0),
        ),
        GREEN,
    )

    assert result.after.driver_order == (
        "B",
        "A",
        "C",
    )

    assert result.position_change_for("B") == 1
    assert result.position_change_for("A") == -1


def test_pit_stop_changes_projected_order():
    lap = PitFieldLapScenario(
        race_lap=21,
        condition=GREEN,
        drivers=(
            PitFieldLapInput(
                "A",
                90.0,
                pit_loss_seconds=20.0,
                pitted=True,
            ),
            PitFieldLapInput("B", 90.0),
            PitFieldLapInput("C", 90.0),
        ),
    )

    result = PitFieldEvolutionModel().advance(
        make_field(),
        lap,
        GREEN,
    )

    assert result.after.driver_order == (
        "B",
        "C",
        "A",
    )

    assert result.pit_affected
    assert result.position_change_for("A") == -2


def test_exact_arrival_ties_preserve_previous_order():
    result = PitFieldEvolutionModel().advance(
        make_field(),
        make_lap(
            times=(90.0, 86.0, 80.0),
        ),
        GREEN,
    )

    assert result.after.driver_order == (
        "A",
        "B",
        "C",
    )

    assert result.after.field_spread_seconds == 0


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        (SC, GREEN, 1.0),
        (VSC, GREEN, 0.3),
        (GREEN, GREEN, 0.0),
        (SC, SC, 0.0),
        (VSC, VSC, 0.0),
        (SC, VSC, 0.0),
    ],
)
def test_restart_transition(previous, current, expected):
    result = PitFieldEvolutionModel().advance(
        make_field(),
        make_lap(current),
        previous,
    )

    assert result.restart_loss_seconds == pytest.approx(expected)


def test_uniform_restart_loss_preserves_relative_gaps():
    result = PitFieldEvolutionModel().advance(
        make_field(),
        make_lap(GREEN),
        SC,
    )

    assert result.after.gap_for("B") == pytest.approx(4.0)

    assert result.after.gap_for("C") == pytest.approx(10.0)


def test_nonconsecutive_lap_rejected():
    with pytest.raises(PitNeutralizationError):
        PitFieldEvolutionModel().advance(
            make_field(),
            make_lap(race_lap=23),
            GREEN,
        )


def test_field_membership_change_rejected():
    lap = make_lap()

    modified = replace(
        lap,
        drivers=lap.drivers[:-1],
    )

    with pytest.raises(PitNeutralizationError):
        PitFieldEvolutionModel().advance(
            make_field(),
            modified,
            GREEN,
        )


def test_unsupported_previous_condition():
    with pytest.raises(PitNeutralizationError):
        PitFieldEvolutionModel().advance(
            make_field(),
            make_lap(),
            PitTrackCondition.RED,
        )


def test_transition_tampering_rejected():
    result = PitFieldEvolutionModel().advance(
        make_field(),
        make_lap(SC),
        GREEN,
    )

    with pytest.raises(PitNeutralizationError):
        replace(
            result,
            after=result.uncompressed,
        )


def test_compression_does_not_change_raw_order():
    result = PitFieldEvolutionModel().advance(
        make_field(),
        make_lap(
            SC,
            times=(90.0, 85.0, 90.0),
        ),
        GREEN,
    )

    assert result.after.driver_order == result.uncompressed.driver_order


def make_context(scenario, *, opponent_pace=90.0):
    state = scenario.race_state

    initial = PitFieldSnapshot(
        race_lap=state.completed_laps,
        entries=(
            PitFieldEntry("OPPONENT_A", 0.0),
            PitFieldEntry(state.driver_id, 4.0),
            PitFieldEntry("OPPONENT_B", 10.0),
        ),
    )

    multipliers = {
        GREEN: 1.0,
        SC: 1.5,
        VSC: 1.3,
        PitTrackCondition.YELLOW: 1.05,
    }

    opponents = tuple(
        PitOpponentConditionSchedule(
            driver_id=driver_id,
            laps=tuple(
                PitFieldLapInput(
                    driver_id=driver_id,
                    driving_time_seconds=(
                        opponent_pace * multipliers[scenario.condition_at(race_lap)]
                    ),
                )
                for race_lap in range(
                    state.completed_laps + 1,
                    state.scheduled_laps + 1,
                )
            ),
        )
        for driver_id in (
            "OPPONENT_A",
            "OPPONENT_B",
        )
    )

    return PitNeutralizedFieldContext(
        initial_field=initial,
        subject_driver_id=state.driver_id,
        opponents=opponents,
    )


def make_integrated_result(
    hierarchy,
    *,
    stops=(),
    intervals=(),
    configuration=None,
):
    plan = make_plan(*stops)

    scenario = make_scenario(
        *intervals,
        plan=plan,
    )

    forecast = make_forecaster(hierarchy).evaluate(
        plan,
        scenario,
    )

    return PitNeutralizedFieldForecaster(configuration).evaluate(
        forecast,
        make_context(scenario),
    )


def test_full_field_horizon(hierarchy):
    result = make_integrated_result(hierarchy)

    assert len(result.transitions) == 10

    assert tuple(transition.lap.race_lap for transition in result.transitions) == tuple(
        range(21, 31)
    )

    assert result.final_field.race_lap == 30


def test_transition_continuity(hierarchy):
    result = make_integrated_result(
        hierarchy,
        intervals=(PitConditionInterval(22, 24, SC),),
    )

    for first, second in zip(
        result.transitions[:-1],
        result.transitions[1:],
        strict=True,
    ):
        assert first.after == second.before


def test_integrated_safety_car_steps(hierarchy):
    result = make_integrated_result(
        hierarchy,
        intervals=(PitConditionInterval(22, 24, SC),),
    )

    assert result.safety_car_compression_steps == 3

    assert result.total_restart_loss_seconds == pytest.approx(1.0)


def test_integrated_vsc_restart(hierarchy):
    result = make_integrated_result(
        hierarchy,
        intervals=(PitConditionInterval(22, 24, VSC),),
    )

    assert result.safety_car_compression_steps == 0

    assert result.total_restart_loss_seconds == pytest.approx(0.3)


def test_mixed_restart_accounting(hierarchy):
    result = make_integrated_result(
        hierarchy,
        intervals=(
            PitConditionInterval(22, 23, SC),
            PitConditionInterval(26, 27, VSC),
        ),
    )

    assert result.total_restart_loss_seconds == pytest.approx(1.3)

    assert result.remaining_race_time_seconds == pytest.approx(
        result.forecast.remaining_race_time_seconds + 1.3
    )


def test_compression_does_not_reduce_absolute_time(hierarchy):
    intervals = (PitConditionInterval(22, 24, SC),)

    first = make_integrated_result(
        hierarchy,
        intervals=intervals,
    )

    second = make_integrated_result(
        hierarchy,
        intervals=intervals,
        configuration=PitFieldEvolutionConfig(
            compression=PitFieldCompressionConfig(
                safety_car_retained_gap_fraction=1.0,
            ),
        ),
    )

    assert first.remaining_race_time_seconds == pytest.approx(second.remaining_race_time_seconds)


def test_subject_pit_loss_accounted_once(hierarchy):
    result = make_integrated_result(
        hierarchy,
        stops=(PlannedPitStop(23, "H02"),),
        intervals=(PitConditionInterval(22, 24, SC),),
    )

    subject = result.context.subject_driver_id

    losses = tuple(
        transition.lap.input_for(subject).pit_loss_seconds for transition in result.transitions
    )

    assert sum(losses) == pytest.approx(result.forecast.total_pit_loss_seconds)

    assert losses[2] == pytest.approx(11.0)


def test_position_gain_accounting(hierarchy):
    result = make_integrated_result(hierarchy)

    assert result.initial_position == 2

    assert result.projected_position_gain == (result.initial_position - result.final_position)


def test_missing_opponent_schedule_rejected(hierarchy):
    result = make_integrated_result(hierarchy)

    with pytest.raises(PitNeutralizationError):
        replace(
            result.context,
            opponents=result.context.opponents[:-1],
        )


def test_incomplete_opponent_horizon_rejected(hierarchy):
    result = make_integrated_result(hierarchy)

    first = result.context.opponents[0]

    modified = replace(
        result.context,
        opponents=(
            replace(
                first,
                laps=first.laps[:-1],
            ),
            *result.context.opponents[1:],
        ),
    )

    with pytest.raises(PitNeutralizationError):
        PitNeutralizedFieldForecaster().evaluate(
            result.forecast,
            modified,
        )


def test_field_result_tampering_rejected(hierarchy):
    result = make_integrated_result(hierarchy)

    with pytest.raises(PitNeutralizationError):
        replace(
            result,
            transitions=result.transitions[:-1],
        )


def test_field_result_determinism(hierarchy):
    first = make_integrated_result(hierarchy)

    second = make_integrated_result(hierarchy)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def make_search(
    hierarchy,
    *,
    objective=PitFieldObjective.MINIMUM_RACE_TIME,
    top_k=3,
    closures=(),
):
    plan = make_plan()

    scenario = make_scenario(
        PitConditionInterval(24, 25, SC),
        plan=plan,
    )

    availability = PitLaneAvailability(
        scenario=scenario,
        closures=closures,
    )

    optimizer = PitNeutralizedFieldOptimizer(
        make_optimizer(
            hierarchy,
            top_k=top_k,
        ),
        objective=objective,
    )

    return optimizer.optimize(
        availability,
        plan.inventory,
        make_context(scenario),
    )


@pytest.mark.parametrize(
    "objective",
    [
        PitFieldObjective.MINIMUM_RACE_TIME,
        PitFieldObjective.BEST_PROJECTED_POSITION,
    ],
)
def test_field_optimizer_ranking(hierarchy, objective):
    result = make_search(
        hierarchy,
        objective=objective,
    )

    assert result.best_strategy is not None

    assert result.ranked_results == tuple(
        sorted(
            result.ranked_results,
            key=lambda item: field_ranking_key(
                item,
                objective,
            ),
        )
    )

    assert result.search_complete


def test_field_optimizer_candidate_accounting(hierarchy):
    result = make_search(hierarchy)

    assert result.generated_candidates == (
        result.evaluated_candidates + result.infeasible_candidates + result.model_domain_candidates
    )


def test_field_optimizer_excludes_closed_pit_lane(hierarchy):
    result = make_search(
        hierarchy,
        closures=(PitLaneClosure(24, 25),),
    )

    assert result.infeasible_candidates > 0

    assert all(result.availability.permits(item.forecast.plan) for item in result.ranked_results)


def test_all_required_stops_closed(hierarchy):
    result = make_search(
        hierarchy,
        closures=(PitLaneClosure(21, 30),),
    )

    assert result.best_strategy is None
    assert result.evaluated_candidates == 0

    assert result.infeasible_candidates == result.generated_candidates


def test_top_k_does_not_limit_field_search(hierarchy):
    first = make_search(
        hierarchy,
        top_k=1,
    )

    second = make_search(
        hierarchy,
        top_k=10,
    )

    assert first.generated_candidates == (second.generated_candidates)

    assert first.evaluated_candidates == (second.evaluated_candidates)

    assert first.best_strategy == second.best_strategy


def test_field_optimizer_determinism(hierarchy):
    first = make_search(hierarchy)
    second = make_search(hierarchy)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_field_evidence_boundary(hierarchy):
    result = make_integrated_result(hierarchy)

    payload = result.payload()

    assert not result.deployment_authorized
    assert payload["historically_validated"] is False
    assert payload["physical_overtakes_verified"] is False
    assert payload["reciprocal_traffic_modeled"] is False
    assert payload["absolute_time_compression_applied"] is False


def test_optimizer_evidence_boundary(hierarchy):
    result = make_search(hierarchy)

    assert not result.deployment_authorized

    assert result.payload()["position_projection_calibrated"] is False
