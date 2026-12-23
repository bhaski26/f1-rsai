"""End-to-end regression tests for fitted race simulation engines."""

import pytest
import test_pit_race_time as pit_fixtures
import test_race_phase5_integration as fitted_fixtures
import test_race_vehicle_simulation as vehicle_fixtures

from f1_rsai.modeling.race_fitted_engine_factory import (
    FittedRaceEngineFactory,
)
from f1_rsai.modeling.race_fitted_vehicle_dynamics import (
    FittedSimulationVehicleLap,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventSchedule,
)


def make_factory():
    return FittedRaceEngineFactory(
        circuit_id="circuit_a",
        binding=fitted_fixtures.make_binding(early_age=True),
        vehicle_configuration=(vehicle_fixtures.make_vehicle_config()),
        pit_loss=pit_fixtures.make_pit_loss(),
    )


def make_state(*, with_stop=True):
    return vehicle_fixtures.make_state(with_stop=with_stop)


def make_schedule():
    return SimulationEventSchedule(scheduled_laps=10)


def test_fitted_factory_vehicle_step():
    factory = make_factory()

    transition = factory.vehicle_engine().step(make_state())

    assert len(transition.laps) == 3

    assert all(
        isinstance(
            lap.dynamics,
            FittedSimulationVehicleLap,
        )
        for lap in transition.laps
    )


def test_fitted_factory_complete_vehicle_race():
    factory = make_factory()

    result = factory.vehicle_engine().run(make_state())

    assert result.race_finished
    assert len(result.transitions) == 10

    assert all(
        isinstance(
            lap.dynamics,
            FittedSimulationVehicleLap,
        )
        for transition in result.transitions
        for lap in transition.laps
    )


def test_fitted_factory_pit_stop_execution():
    factory = make_factory()

    result = factory.vehicle_engine().run(make_state())

    entry = result.final_state.entry_for("D00")

    assert len(entry.executed_stops) == 1
    assert entry.executed_stops[0].pit_lap == 5
    assert entry.vehicle.tyre.age_laps == 5


def test_fitted_factory_event_race():
    factory = make_factory()

    result = factory.event_engine().run(
        make_state(),
        make_schedule(),
    )

    assert result.race_finished
    assert len(result.transitions) == 10

    for transition in result.transitions:
        assert transition.base_transition is not None

        assert all(
            isinstance(
                lap.dynamics,
                FittedSimulationVehicleLap,
            )
            for lap in transition.base_transition.laps
        )


def test_fitted_factory_adaptive_race():
    factory = make_factory()

    result = factory.adaptive_engine().run(
        make_state(),
        make_schedule(),
    )

    assert result.race_finished
    assert len(result.transitions) == 10
    assert result.review_count > 0
    assert result.executed_stop_count == 1


def test_fitted_factory_adaptive_lap_provenance():
    factory = make_factory()

    result = factory.adaptive_engine().run(
        make_state(),
        make_schedule(),
    )

    for transition in result.transitions:
        base = transition.event_transition.base_transition

        assert base is not None

        for lap in base.laps:
            assert isinstance(
                lap.dynamics,
                FittedSimulationVehicleLap,
            )

            assert len(lap.dynamics.fitted_estimate.source_fingerprint) == 64


def test_fitted_factory_race_reproducibility():
    factory = make_factory()
    state = make_state()
    schedule = make_schedule()

    first = factory.adaptive_engine().run(
        state,
        schedule,
    )

    second = factory.adaptive_engine().run(
        state,
        schedule,
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_fitted_factory_partial_race():
    factory = make_factory()

    result = factory.adaptive_engine().run(
        make_state(),
        make_schedule(),
        maximum_steps=3,
    )

    assert not result.race_finished
    assert len(result.transitions) == 3

    assert all(driver.completed_laps == 3 for driver in result.final_state.race.running_drivers)


def test_fitted_factory_elapsed_time_conservation():
    factory = make_factory()

    result = factory.vehicle_engine().run(make_state())

    for driver in result.final_state.race.drivers:
        expected = sum(
            (lap.dynamics.driving_time_seconds + lap.traffic_loss_seconds + lap.pit_loss_seconds)
            for transition in result.transitions
            for lap in transition.laps
            if lap.driver_id == driver.driver_id
        )

        assert driver.elapsed_time_seconds == pytest.approx(expected)


def test_fitted_factory_deployment_boundary():
    factory = make_factory()

    assert not factory.deployment_authorized

    result = factory.adaptive_engine().run(
        make_state(),
        make_schedule(),
    )

    assert not result.deployment_authorized
