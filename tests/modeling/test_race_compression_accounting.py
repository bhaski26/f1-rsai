"""Regression tests for bounded safety-car compression accounting."""

from dataclasses import replace

import pytest
import test_race_safety_car_compression as fixtures
import test_race_vehicle_simulation as vehicle_fixtures

from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
)
from f1_rsai.modeling.race_compression_accounting import (
    CompressionAccountingModel,
    CompressionDelayAdjustment,
    CompressionDelayBudget,
)
from f1_rsai.modeling.race_event_simulation import (
    EventSimulationEngine,
)
from f1_rsai.modeling.race_safety_car_compression import (
    SafetyCarCompressionModel,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationRaceEvent,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


def make_budgets(
    delays=(40.0, 40.0, 40.0),
):
    return tuple(
        CompressionDelayBudget(
            driver_id=f"D{index:02d}",
            neutralization_delay_seconds=delay,
        )
        for index, delay in enumerate(delays)
    )


def make_accounting(
    delays=(40.0, 40.0, 40.0),
):
    compression = fixtures.make_result()

    return CompressionAccountingModel().evaluate(
        compression,
        make_budgets(delays),
    )


def test_compression_accounting_applied():
    result = make_accounting()

    assert result.applied

    assert result.reduction_for("D00") == 0.0

    assert result.reduction_for("D01") == pytest.approx(4.6)

    assert result.reduction_for("D02") == pytest.approx(14.2)


def test_compression_accounting_total():
    result = make_accounting()

    assert result.total_requested_reduction_seconds == pytest.approx(18.8)

    assert result.total_applied_reduction_seconds == pytest.approx(18.8)

    assert result.total_unapplied_reduction_seconds == pytest.approx(0.0)


def test_compression_budget_limit():
    result = make_accounting(
        delays=(40.0, 2.0, 5.0),
    )

    assert result.reduction_for("D01") == 2.0
    assert result.reduction_for("D02") == 5.0

    assert result.total_applied_reduction_seconds == 7.0


def test_zero_available_delay():
    result = make_accounting(
        delays=(0.0, 0.0, 0.0),
    )

    assert not result.applied
    assert result.total_applied_reduction_seconds == 0.0

    assert result.total_unapplied_reduction_seconds == pytest.approx(18.8)


def test_remaining_delay_nonnegative():
    result = make_accounting(
        delays=(1.0, 2.0, 3.0),
    )

    assert all(adjustment.remaining_delay_seconds >= 0.0 for adjustment in result.adjustments)


def test_delay_conservation():
    result = make_accounting()

    for adjustment in result.adjustments:
        assert (
            adjustment.remaining_delay_seconds + adjustment.applied_reduction_seconds
        ) == pytest.approx(adjustment.available_delay_seconds)


def test_requested_reduction_conservation():
    result = make_accounting(
        delays=(0.0, 1.0, 2.0),
    )

    assert (
        result.total_applied_reduction_seconds + result.total_unapplied_reduction_seconds
    ) == pytest.approx(result.total_requested_reduction_seconds)


def test_duplicate_budget_rejected():
    compression = fixtures.make_result()
    budgets = make_budgets()

    with pytest.raises(RaceSimulationError):
        CompressionAccountingModel().evaluate(
            compression,
            (*budgets, budgets[0]),
        )


def test_missing_budget_rejected():
    compression = fixtures.make_result()

    with pytest.raises(RaceSimulationError):
        CompressionAccountingModel().evaluate(
            compression,
            make_budgets()[:-1],
        )


def test_unknown_budget_rejected():
    compression = fixtures.make_result()

    with pytest.raises(RaceSimulationError):
        CompressionAccountingModel().evaluate(
            compression,
            (
                *make_budgets(),
                CompressionDelayBudget(
                    "UNKNOWN",
                    10.0,
                ),
            ),
        )


def test_negative_budget_rejected():
    with pytest.raises(TyreDegradationError):
        CompressionDelayBudget(
            "D00",
            -1.0,
        )


def test_excessive_reduction_rejected():
    with pytest.raises(RaceSimulationError):
        CompressionDelayAdjustment(
            driver_id="D00",
            requested_reduction_seconds=5.0,
            available_delay_seconds=2.0,
            applied_reduction_seconds=3.0,
        )


def test_tampered_accounting_rejected():
    result = make_accounting()

    with pytest.raises(RaceSimulationError):
        replace(
            result,
            adjustments=result.adjustments[:-1],
        )


def test_accounting_reproducibility():
    first = make_accounting()
    second = make_accounting()

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_accounting_preserves_order_with_unequal_budgets():
    compression = fixtures.make_result(
        gaps=(0.0, 30.0, 31.0),
    )

    result = CompressionAccountingModel().evaluate(
        compression,
        make_budgets(
            delays=(0.0, 0.0, 100.0),
        ),
    )

    projected_gaps = tuple(
        item.original_gap_seconds - result.reduction_for(item.driver_id)
        for item in compression.adjustments
    )

    assert projected_gaps == tuple(sorted(projected_gaps))


def test_green_flag_no_compression():
    state = fixtures.make_state(
        condition=PitTrackCondition.GREEN,
    )

    compression = SafetyCarCompressionModel().evaluate(state)

    result = CompressionAccountingModel().evaluate(
        compression,
        make_budgets(),
    )

    assert result.adjustments == ()
    assert not result.applied


def test_accounting_deployment_boundary():
    assert not make_accounting().deployment_authorized


def make_event_transition(condition):
    state = fixtures.make_state(
        gaps=(0.0, 10.0, 30.0),
        condition=PitTrackCondition.GREEN,
    )

    engine = EventSimulationEngine(vehicle_fixtures.make_engine())

    return engine.step(
        state,
        SimulationRaceEvent(
            race_lap=4,
            condition=condition,
        ),
    )


def field_spread(state):
    times = tuple(driver.elapsed_time_seconds for driver in state.race.running_drivers)

    return max(times) - min(times)


def test_event_engine_safety_car_compresses_field():
    transition = make_event_transition(
        PitTrackCondition.SAFETY_CAR,
    )

    assert field_spread(transition.after) < field_spread(transition.before)


def test_event_engine_vsc_does_not_compress_field():
    transition = make_event_transition(
        PitTrackCondition.VIRTUAL_SAFETY_CAR,
    )

    assert field_spread(transition.after) >= field_spread(transition.before)


def test_event_engine_neutralization_delays_nonnegative():
    transition = make_event_transition(
        PitTrackCondition.SAFETY_CAR,
    )

    assert all(
        adjustment.neutralization_delay_seconds >= 0.0 for adjustment in transition.adjustments
    )


def test_event_engine_compression_preserves_lap_progression():
    transition = make_event_transition(
        PitTrackCondition.SAFETY_CAR,
    )

    for driver in transition.after.race.running_drivers:
        assert driver.completed_laps == 4

        previous = transition.before.race.driver_for(driver.driver_id)

        assert driver.elapsed_time_seconds > previous.elapsed_time_seconds


def test_event_engine_compression_reproducible():
    first = make_event_transition(
        PitTrackCondition.SAFETY_CAR,
    )

    second = make_event_transition(
        PitTrackCondition.SAFETY_CAR,
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_event_engine_compression_replay():
    transition = make_event_transition(
        PitTrackCondition.SAFETY_CAR,
    )

    assert replace(transition) == transition


def test_event_engine_compression_preserves_vehicle_entries():
    transition = make_event_transition(
        PitTrackCondition.SAFETY_CAR,
    )

    assert transition.base_transition is not None

    assert transition.after.entries == (transition.base_transition.after.entries)
