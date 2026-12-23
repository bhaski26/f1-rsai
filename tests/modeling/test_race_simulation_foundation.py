"""Regression tests for deterministic race simulation foundations."""

from dataclasses import replace

import pytest

from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationConfig,
    RaceSimulationError,
    RaceSimulationState,
    SimulationDriverState,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_engine import (
    RaceSimulationEngine,
    RaceSimulationResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


def make_state(laps=5):
    return RaceSimulationState(
        configuration=RaceSimulationConfig(
            circuit_id="suzuka",
            scheduled_laps=laps,
        ),
        drivers=(
            SimulationDriverState("D00", 1),
            SimulationDriverState("D01", 2),
            SimulationDriverState("D02", 3),
        ),
    )


def make_engine():
    times = {
        "D00": 90.0,
        "D01": 89.0,
        "D02": 91.0,
    }

    return RaceSimulationEngine(lambda state, driver: times[driver.driver_id])


def test_initial_classification():
    state = make_state()

    assert tuple(driver.driver_id for driver in state.classification) == ("D00", "D01", "D02")


def test_single_step():
    transition = make_engine().step(make_state())

    assert transition.after.revision == 1

    assert all(driver.completed_laps == 1 for driver in transition.after.drivers)

    assert len(transition.outcomes) == 3


def test_complete_race():
    result = make_engine().run(make_state())

    assert result.race_finished
    assert len(result.transitions) == 5

    assert all(
        driver.status == SimulationDriverStatus.FINISHED for driver in result.final_state.drivers
    )


def test_elapsed_time_accounting():
    result = make_engine().run(make_state())

    assert result.final_state.driver_for("D00").elapsed_time_seconds == pytest.approx(450.0)

    assert result.final_state.driver_for("D01").elapsed_time_seconds == pytest.approx(445.0)

    assert result.final_state.driver_for("D02").elapsed_time_seconds == pytest.approx(455.0)


def test_winner():
    result = make_engine().run(make_state())

    assert result.winner is not None
    assert result.winner.driver_id == "D01"


def test_final_classification():
    result = make_engine().run(make_state())

    assert tuple(driver.driver_id for driver in result.final_state.classification) == (
        "D01",
        "D00",
        "D02",
    )


def test_deterministic_replay():
    state = make_state()

    first = make_engine().run(state)
    second = make_engine().run(state)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_driver_input_order_independence():
    state = make_state()

    reordered = replace(
        state,
        drivers=tuple(reversed(state.drivers)),
    )

    first = make_engine().run(state)
    second = make_engine().run(reordered)

    assert first.fingerprint() == second.fingerprint()


def test_partial_simulation():
    result = make_engine().run(
        make_state(),
        maximum_steps=2,
    )

    assert not result.race_finished
    assert result.winner is None
    assert len(result.transitions) == 2


def test_zero_step_budget():
    state = make_state()

    result = make_engine().run(
        state,
        maximum_steps=0,
    )

    assert result.final_state == state
    assert not result.transitions


def test_completed_race_cannot_advance():
    result = make_engine().run(make_state())

    with pytest.raises(RaceSimulationError):
        make_engine().step(result.final_state)


def test_duplicate_driver_rejected():
    state = make_state()

    with pytest.raises(
        RaceSimulationError,
        match="Duplicate driver",
    ):
        replace(
            state,
            drivers=(
                state.drivers[0],
                state.drivers[0],
            ),
        )


def test_duplicate_grid_position_rejected():
    state = make_state()

    with pytest.raises(
        RaceSimulationError,
        match="Duplicate grid",
    ):
        replace(
            state,
            drivers=(
                state.drivers[0],
                replace(
                    state.drivers[1],
                    grid_position=1,
                ),
            ),
        )


def test_empty_field_rejected():
    with pytest.raises(RaceSimulationError):
        replace(make_state(), drivers=())


@pytest.mark.parametrize(
    "value",
    [-1.0, 0.0, 19.0, 601.0, float("nan"), float("inf")],
)
def test_invalid_lap_time_rejected(value):
    engine = RaceSimulationEngine(lambda state, driver: value)

    with pytest.raises(TyreDegradationError):
        engine.step(make_state())


@pytest.mark.parametrize(
    "budget",
    [-1, True, 1.5],
)
def test_invalid_step_budget(budget):
    with pytest.raises(RaceSimulationError):
        make_engine().run(
            make_state(),
            maximum_steps=budget,
        )


def test_retired_driver_remains_unchanged():
    state = make_state()

    retired = replace(
        state.drivers[0],
        status=SimulationDriverStatus.RETIRED,
    )

    state = replace(
        state,
        drivers=(retired, *state.drivers[1:]),
    )

    result = make_engine().run(state)

    assert result.final_state.driver_for("D00") == retired
    assert result.race_finished


def test_all_retired():
    state = make_state()

    state = replace(
        state,
        drivers=tuple(
            replace(
                driver,
                status=SimulationDriverStatus.RETIRED,
            )
            for driver in state.drivers
        ),
    )

    result = make_engine().run(state)

    assert result.race_finished
    assert result.winner is None
    assert not result.transitions


def test_shared_pre_lap_snapshot():
    state = make_state()

    observed = []

    def provider(snapshot, driver):
        observed.append(snapshot.fingerprint())
        return 90.0

    RaceSimulationEngine(provider).step(state)

    assert observed == [state.fingerprint()] * 3


def test_transition_tampering_rejected():
    transition = make_engine().step(make_state())

    with pytest.raises(RaceSimulationError):
        replace(
            transition,
            outcomes=transition.outcomes[:-1],
        )


def test_discontinuous_history_rejected():
    state = make_state()

    result = make_engine().run(state)

    with pytest.raises(RaceSimulationError):
        RaceSimulationResult(
            state,
            result.transitions[1:],
        )


def test_deployment_boundary():
    result = make_engine().run(make_state())

    assert not result.deployment_authorized
    assert not result.final_state.deployment_authorized
