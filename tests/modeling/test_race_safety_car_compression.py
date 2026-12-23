"""Regression tests for safety-car field compression."""

from dataclasses import replace

import pytest
import test_race_vehicle_simulation as fixtures

from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
)
from f1_rsai.modeling.race_safety_car_compression import (
    SafetyCarCompressionConfig,
    SafetyCarCompressionModel,
    SafetyCarDriverCompression,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


def make_state(
    gaps=(0.0, 10.0, 30.0),
    condition=PitTrackCondition.SAFETY_CAR,
):
    state = (
        fixtures.make_engine()
        .run(
            fixtures.make_state(),
            maximum_steps=3,
        )
        .final_state
    )

    drivers = tuple(
        replace(
            driver,
            elapsed_time_seconds=300.0 + gap,
        )
        for driver, gap in zip(
            state.race.drivers,
            gaps,
            strict=True,
        )
    )

    return replace(
        state,
        race=replace(
            state.race,
            drivers=drivers,
            track_condition=condition,
        ),
    )


def make_result(
    configuration=None,
    **changes,
):
    return SafetyCarCompressionModel(configuration).evaluate(make_state(**changes))


def test_safety_car_compression_applied():
    result = make_result()

    assert result.applied
    assert len(result.adjustments) == 3


def test_leader_gap_unchanged():
    result = make_result()

    leader = result.adjustments[0]

    assert leader.original_gap_seconds == 0.0
    assert leader.compressed_gap_seconds == 0.0
    assert leader.gap_reduction_seconds == 0.0


def test_original_field_spread():
    result = make_result()

    assert result.original_field_spread_seconds == 30.0


def test_compressed_field_spread():
    result = make_result()

    assert result.compressed_field_spread_seconds == pytest.approx(15.8)

    assert result.field_spread_reduction_seconds == pytest.approx(14.2)


def test_following_gap_compression():
    result = make_result()

    second = result.adjustments[1]
    third = result.adjustments[2]

    assert second.compressed_gap_seconds == pytest.approx(5.4)

    assert third.compressed_gap_seconds == pytest.approx(15.8)


def test_full_compression():
    result = make_result(
        SafetyCarCompressionConfig(
            compression_fraction=1.0,
        )
    )

    assert result.compressed_field_spread_seconds == pytest.approx(1.6)


def test_zero_compression():
    result = make_result(
        SafetyCarCompressionConfig(
            compression_fraction=0.0,
        )
    )

    assert not result.applied
    assert result.compressed_field_spread_seconds == 30.0


def test_reduction_limit():
    result = make_result(
        SafetyCarCompressionConfig(
            compression_fraction=1.0,
            maximum_gap_reduction_seconds=2.0,
        )
    )

    assert result.compressed_field_spread_seconds == pytest.approx(26.0)


def test_close_following_gaps_unchanged():
    result = make_result(
        gaps=(0.0, 0.2, 0.4),
    )

    assert not result.applied

    assert result.compressed_field_spread_seconds == pytest.approx(0.4)


@pytest.mark.parametrize(
    "condition",
    [
        PitTrackCondition.GREEN,
        PitTrackCondition.YELLOW,
        PitTrackCondition.VIRTUAL_SAFETY_CAR,
        PitTrackCondition.RED,
    ],
)
def test_non_safety_car_conditions(condition):
    result = make_result(
        condition=condition,
    )

    assert result.adjustments == ()
    assert not result.applied
    assert result.compressed_state() == result.state


def test_projection_preserves_classification():
    result = make_result()

    projected = result.compressed_state()

    assert tuple(driver.driver_id for driver in projected.race.classification) == tuple(
        driver.driver_id for driver in result.state.race.classification
    )


def test_projection_preserves_vehicle_state():
    result = make_result()

    projected = result.compressed_state()

    assert projected.entries == result.state.entries


def test_projection_preserves_leader():
    result = make_result()

    projected = result.compressed_state()

    leader_id = result.adjustments[0].driver_id

    assert projected.race.driver_for(leader_id) == result.state.race.driver_for(leader_id)


def test_projection_preserves_lap_counts():
    result = make_result()

    projected = result.compressed_state()

    for original in result.state.race.drivers:
        driver = projected.race.driver_for(original.driver_id)

        assert driver.completed_laps == original.completed_laps
        assert driver.status == original.status


def test_projection_gap_accounting():
    result = make_result()

    projected = result.compressed_state()

    leader = projected.race.driver_for(result.adjustments[0].driver_id)

    for adjustment in result.adjustments:
        driver = projected.race.driver_for(adjustment.driver_id)

        assert (driver.elapsed_time_seconds - leader.elapsed_time_seconds) == pytest.approx(
            adjustment.compressed_gap_seconds
        )


def test_projection_does_not_mutate_original():
    state = make_state()

    original = state.fingerprint()

    SafetyCarCompressionModel().evaluate(state).compressed_state()

    assert state.fingerprint() == original


def test_retired_driver_excluded():
    state = make_state()

    drivers = tuple(
        (
            replace(
                driver,
                status=SimulationDriverStatus.RETIRED,
            )
            if driver.driver_id == "D02"
            else driver
        )
        for driver in state.race.drivers
    )

    entries = tuple(
        (
            replace(
                entry,
                planned_stops=(),
            )
            if entry.vehicle.driver_id == "D02"
            else entry
        )
        for entry in state.entries
    )

    state = replace(
        state,
        entries=entries,
        race=replace(
            state.race,
            drivers=drivers,
        ),
    )

    result = SafetyCarCompressionModel().evaluate(state)

    assert "D02" not in {adjustment.driver_id for adjustment in result.adjustments}

    assert result.compressed_state().race.driver_for("D02") == state.race.driver_for("D02")


def test_different_lap_driver_excluded():
    state = make_state()

    drivers = tuple(
        (
            replace(
                driver,
                completed_laps=2,
            )
            if driver.driver_id == "D02"
            else driver
        )
        for driver in state.race.drivers
    )

    state = replace(
        state,
        race=replace(
            state.race,
            drivers=drivers,
        ),
    )

    result = SafetyCarCompressionModel().evaluate(state)

    assert "D02" not in {adjustment.driver_id for adjustment in result.adjustments}


def test_repeated_compression_reduces_field_spread():
    first = make_result()

    second = SafetyCarCompressionModel().evaluate(first.compressed_state())

    assert second.compressed_field_spread_seconds < first.compressed_field_spread_seconds


def test_compression_reproducibility():
    first = make_result()
    second = make_result()

    assert first == second
    assert first.fingerprint() == second.fingerprint()

    assert first.compressed_state() == second.compressed_state()


def test_unknown_adjustment_rejected():
    with pytest.raises(RaceSimulationError):
        make_result().adjustment_for("UNKNOWN")


def test_gap_increase_rejected():
    with pytest.raises(RaceSimulationError):
        SafetyCarDriverCompression(
            driver_id="D00",
            original_gap_seconds=5.0,
            compressed_gap_seconds=6.0,
        )


def test_tampered_adjustment_rejected():
    result = make_result()

    with pytest.raises(RaceSimulationError):
        replace(
            result,
            adjustments=result.adjustments[:-1],
        )


@pytest.mark.parametrize(
    "fraction",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_compression_fraction(fraction):
    with pytest.raises(TyreDegradationError):
        SafetyCarCompressionConfig(
            compression_fraction=fraction,
        )


def test_invalid_target_gap():
    with pytest.raises(TyreDegradationError):
        SafetyCarCompressionConfig(
            target_following_gap_seconds=0.0,
        )


def test_invalid_reduction_limit():
    with pytest.raises(TyreDegradationError):
        SafetyCarCompressionConfig(
            maximum_gap_reduction_seconds=-1.0,
        )


def test_compression_configuration_fingerprint():
    first = SafetyCarCompressionConfig()

    second = replace(
        first,
        compression_fraction=0.8,
    )

    assert first.fingerprint() != second.fingerprint()


def test_deployment_boundary():
    assert not make_result().deployment_authorized
