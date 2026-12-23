"""Verify pit-lane availability and Safety Car field compression."""

from dataclasses import replace

import pytest
from test_pit_neutralization import (
    GREEN,
    SC,
    VSC,
    YELLOW,
    make_forecaster,
    make_optimizer,
    make_scenario,
)
from test_pit_race_time import make_plan
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_field_compression import (
    PitFieldCompressionConfig,
    PitFieldCompressionModel,
    PitFieldEntry,
    PitFieldSnapshot,
)
from f1_rsai.modeling.pit_lane_availability import (
    PitLaneAvailability,
    PitLaneClosure,
)
from f1_rsai.modeling.pit_neutralization_availability import (
    PitAvailabilityForecaster,
    PitAvailabilityOptimizer,
)
from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionInterval,
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_strategy_constraints import (
    PitStrategyConstraints,
    PitWindow,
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


def make_availability(*closures):
    return PitLaneAvailability(
        scenario=make_scenario(
            PitConditionInterval(23, 26, SC),
        ),
        closures=closures,
    )


@pytest.mark.parametrize(
    ("first", "last"),
    [
        (0, 2),
        (-1, 2),
        (25, 24),
        (True, 25),
    ],
)
def test_invalid_closure(first, last):
    with pytest.raises(TyreDegradationError):
        PitLaneClosure(first, last)


def test_closure_inclusive_boundaries():
    closure = PitLaneClosure(23, 25)

    assert not closure.contains(22)
    assert closure.contains(23)
    assert closure.contains(24)
    assert closure.contains(25)
    assert not closure.contains(26)


def test_default_availability():
    availability = make_availability()

    assert availability.closed_laps == ()

    assert all(availability.is_open(lap) for lap in range(21, 31))


def test_explicit_closure():
    availability = make_availability(
        PitLaneClosure(23, 25),
    )

    assert availability.closed_laps == (23, 24, 25)

    assert availability.is_open(22)
    assert not availability.is_open(23)
    assert not availability.is_open(25)
    assert availability.is_open(26)


def test_multiple_closures():
    availability = make_availability(
        PitLaneClosure(22, 23),
        PitLaneClosure(26, 27),
    )

    assert availability.closed_laps == (
        22,
        23,
        26,
        27,
    )


@pytest.mark.parametrize(
    "closures",
    [
        (
            PitLaneClosure(22, 25),
            PitLaneClosure(25, 27),
        ),
        (
            PitLaneClosure(26, 27),
            PitLaneClosure(22, 23),
        ),
        (PitLaneClosure(20, 22),),
        (PitLaneClosure(29, 31),),
    ],
)
def test_invalid_availability_intervals(closures):
    with pytest.raises(PitNeutralizationError):
        make_availability(*closures)


@pytest.mark.parametrize("race_lap", [19, 20, 31])
def test_availability_lookup_outside_horizon(race_lap):
    with pytest.raises(PitNeutralizationError):
        make_availability().is_open(race_lap)


def test_safety_car_does_not_imply_closure():
    availability = make_availability()

    assert availability.scenario.condition_at(24) == SC
    assert availability.is_open(24)


def test_prohibited_stop_detection():
    availability = make_availability(
        PitLaneClosure(23, 25),
    )

    plan = make_plan(
        PlannedPitStop(24, "H02"),
    )

    assert availability.prohibited_stops(plan) == (24,)
    assert not availability.permits(plan)


def test_open_pit_stop_permitted():
    availability = make_availability(
        PitLaneClosure(23, 25),
    )

    plan = make_plan(
        PlannedPitStop(26, "H02"),
    )

    assert availability.permits(plan)


def test_no_stop_plan_permitted():
    availability = make_availability(
        PitLaneClosure(21, 30),
    )

    assert availability.permits(make_plan())


def test_availability_state_mismatch():
    availability = make_availability()

    plan = make_plan()

    modified = replace(
        plan,
        race_state=replace(
            plan.race_state,
            track_condition=SC,
        ),
    )

    with pytest.raises(PitNeutralizationError):
        availability.permits(modified)


def test_constraint_union():
    availability = make_availability(
        PitLaneClosure(23, 25),
    )

    original = PitStrategyConstraints(
        prohibited_pit_laps=(22, 24),
    )

    effective = availability.apply_constraints(original)

    assert effective.prohibited_pit_laps == (
        22,
        23,
        24,
        25,
    )

    assert original.prohibited_pit_laps == (22, 24)


def test_closure_overrides_permitted_window():
    availability = make_availability(
        PitLaneClosure(23, 25),
    )

    original = PitStrategyConstraints(
        permitted_pit_windows=(PitWindow(22, 27),),
    )

    effective = availability.apply_constraints(original)

    assert effective.pit_lap_permitted(22)
    assert not effective.pit_lap_permitted(24)
    assert effective.pit_lap_permitted(26)
    assert not effective.pit_lap_permitted(28)


def test_forecaster_rejects_closed_pit_lane(hierarchy):
    forecaster = PitAvailabilityForecaster(make_forecaster(hierarchy))

    with pytest.raises(PitNeutralizationError):
        forecaster.evaluate(
            make_plan(
                PlannedPitStop(24, "H02"),
            ),
            make_availability(
                PitLaneClosure(23, 25),
            ),
        )


def test_forecaster_accepts_open_pit_lane(hierarchy):
    forecaster = PitAvailabilityForecaster(make_forecaster(hierarchy))

    result = forecaster.evaluate(
        make_plan(
            PlannedPitStop(26, "H02"),
        ),
        make_availability(
            PitLaneClosure(23, 25),
        ),
    )

    assert result.neutralized_pit_stops == 1
    assert result.total_pit_loss_seconds == pytest.approx(11.0)


def test_optimizer_excludes_closed_laps(hierarchy):
    plan = make_plan()

    availability = make_availability(
        PitLaneClosure(23, 25),
    )

    optimizer = PitAvailabilityOptimizer(make_optimizer(hierarchy))

    result = optimizer.optimize(
        availability,
        plan.inventory,
    )

    assert result.best_strategy is not None

    assert result.optimization.infeasible_candidates > 0

    assert all(
        availability.permits(forecast.plan) for forecast in result.optimization.ranked_results
    )

    assert result.best_strategy.plan.stops[0].pit_lap == 26


def test_all_required_stops_prohibited(hierarchy):
    plan = make_plan()

    optimizer = PitAvailabilityOptimizer(make_optimizer(hierarchy))

    result = optimizer.optimize(
        make_availability(
            PitLaneClosure(21, 30),
        ),
        plan.inventory,
    )

    assert result.best_strategy is None
    assert result.optimization.evaluated_candidates == 0

    assert result.optimization.infeasible_candidates == result.optimization.generated_candidates


def test_no_closure_optimizer_equivalence(hierarchy):
    plan = make_plan()
    availability = make_availability()

    original = make_optimizer(hierarchy)

    baseline = original.optimize(
        availability.scenario,
        plan.inventory,
    )

    result = PitAvailabilityOptimizer(original).optimize(
        availability,
        plan.inventory,
    )

    assert result.optimization == baseline


def test_optimizer_preserves_original_constraints(hierarchy):
    original = make_optimizer(hierarchy)

    before = original.optimizer.evaluator.feasibility.constraints

    PitAvailabilityOptimizer(original).optimize(
        make_availability(
            PitLaneClosure(23, 25),
        ),
        make_plan().inventory,
    )

    assert original.optimizer.evaluator.feasibility.constraints == before


def test_availability_fingerprint():
    first = make_availability()
    second = make_availability(
        PitLaneClosure(23, 25),
    )

    assert first.fingerprint() != second.fingerprint()


def make_field(*gaps):
    if not gaps:
        gaps = (0.0, 4.0, 10.0, 20.0)

    return PitFieldSnapshot(
        race_lap=24,
        entries=tuple(
            PitFieldEntry(
                driver_id=f"D{index}",
                gap_to_leader_seconds=gap,
            )
            for index, gap in enumerate(gaps)
        ),
    )


@pytest.mark.parametrize(
    "fraction",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_compression_fraction(fraction):
    with pytest.raises(TyreDegradationError):
        PitFieldCompressionConfig(
            safety_car_retained_gap_fraction=fraction,
        )


@pytest.mark.parametrize(
    "gap",
    [
        -0.1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_minimum_gap(gap):
    with pytest.raises(TyreDegradationError):
        PitFieldCompressionConfig(
            minimum_adjacent_gap_seconds=gap,
        )


@pytest.mark.parametrize(
    "gaps",
    [
        (1.0, 2.0),
        (0.0, 5.0, 3.0),
        (0.0, -1.0),
        (0.0, float("nan")),
    ],
)
def test_invalid_field_gaps(gaps):
    with pytest.raises(TyreDegradationError):
        make_field(*gaps)


def test_empty_field_rejected():
    with pytest.raises(PitNeutralizationError):
        PitFieldSnapshot(
            race_lap=24,
            entries=(),
        )


def test_duplicate_field_driver_rejected():
    with pytest.raises(PitNeutralizationError):
        PitFieldSnapshot(
            race_lap=24,
            entries=(
                PitFieldEntry("D0", 0.0),
                PitFieldEntry("D0", 2.0),
            ),
        )


def test_safety_car_field_compression():
    result = PitFieldCompressionModel().evaluate(
        make_field(),
        SC,
    )

    assert tuple(entry.gap_to_leader_seconds for entry in result.after.entries) == pytest.approx(
        (0.0, 2.0, 5.0, 10.0)
    )

    assert result.compression_seconds == pytest.approx(10.0)

    assert result.compression_fraction == pytest.approx(0.5)


@pytest.mark.parametrize(
    "condition",
    [GREEN, YELLOW, VSC],
)
def test_non_sc_conditions_preserve_field(condition):
    snapshot = make_field()

    result = PitFieldCompressionModel().evaluate(
        snapshot,
        condition,
    )

    assert result.after == snapshot
    assert result.compression_seconds == 0
    assert result.compression_fraction == 0


@pytest.mark.parametrize(
    "condition",
    [
        PitTrackCondition.RED,
        PitTrackCondition.UNKNOWN,
    ],
)
def test_unsupported_compression_condition(condition):
    with pytest.raises(PitNeutralizationError):
        PitFieldCompressionModel().evaluate(
            make_field(),
            condition,
        )


def test_minimum_adjacent_gap():
    model = PitFieldCompressionModel(
        PitFieldCompressionConfig(
            safety_car_retained_gap_fraction=0.0,
            minimum_adjacent_gap_seconds=0.3,
        )
    )

    result = model.evaluate(
        make_field(),
        SC,
    )

    assert tuple(entry.gap_to_leader_seconds for entry in result.after.entries) == pytest.approx(
        (0.0, 0.3, 0.6, 0.9)
    )


def test_small_gaps_are_not_increased():
    snapshot = make_field(
        0.0,
        0.1,
        0.2,
    )

    result = PitFieldCompressionModel().evaluate(
        snapshot,
        SC,
    )

    assert result.after == snapshot


def test_exact_ties_preserved():
    snapshot = make_field(
        0.0,
        0.0,
        4.0,
    )

    result = PitFieldCompressionModel().evaluate(
        snapshot,
        SC,
    )

    assert result.after.gap_for("D1") == 0
    assert result.after.driver_order == snapshot.driver_order


def test_single_driver_field():
    result = PitFieldCompressionModel().evaluate(
        make_field(0.0),
        SC,
    )

    assert result.compression_seconds == 0
    assert result.compression_fraction == 0


def test_full_gap_retention():
    model = PitFieldCompressionModel(
        PitFieldCompressionConfig(
            safety_car_retained_gap_fraction=1.0,
        )
    )

    snapshot = make_field()

    assert (
        model.evaluate(
            snapshot,
            SC,
        ).after
        == snapshot
    )


def test_driver_gap_reduction():
    result = PitFieldCompressionModel().evaluate(
        make_field(),
        SC,
    )

    assert result.gap_reduction_for("D0") == 0
    assert result.gap_reduction_for("D1") == pytest.approx(2.0)

    assert result.gap_reduction_for("D3") == pytest.approx(10.0)


def test_unknown_driver_rejected():
    with pytest.raises(PitNeutralizationError):
        make_field().gap_for("UNKNOWN")


def test_driver_order_preserved():
    snapshot = make_field()

    result = PitFieldCompressionModel().evaluate(
        snapshot,
        SC,
    )

    assert result.after.driver_order == snapshot.driver_order


def test_repeated_compression():
    model = PitFieldCompressionModel()

    first = model.evaluate(
        make_field(),
        SC,
    )

    second = model.evaluate(
        first.after,
        SC,
    )

    assert second.after.field_spread_seconds == pytest.approx(5.0)


def test_compression_tampering_rejected():
    result = PitFieldCompressionModel().evaluate(
        make_field(),
        SC,
    )

    with pytest.raises(PitNeutralizationError):
        replace(
            result,
            after=result.before,
        )


def test_compression_determinism():
    snapshot = make_field()
    model = PitFieldCompressionModel()

    first = model.evaluate(snapshot, SC)
    second = model.evaluate(snapshot, SC)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_compression_evidence_boundary():
    result = PitFieldCompressionModel().evaluate(
        make_field(),
        SC,
    )

    payload = result.payload()

    assert not result.deployment_authorized
    assert payload["historically_validated"] is False
    assert payload["absolute_elapsed_time_adjusted"] is False
    assert payload["lapped_traffic_modeled"] is False


def test_availability_evidence_boundary():
    payload = make_availability().payload()

    assert payload["official_race_control_verified"] is False
    assert payload["regulatory_compliance_established"] is False
    assert payload["deployment_authorized"] is False
