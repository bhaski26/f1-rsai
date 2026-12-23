"""Integration tests for actual fitted adaptive race optimization."""

import pytest
import test_race_fitted_engine_factory as fixtures

from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_constraints import (
    PitStrategyConstraints,
)
from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyStatus,
)
from f1_rsai.modeling.race_fitted_strategy_factory import (
    FittedRaceStrategyFactory,
)
from f1_rsai.modeling.race_fitted_vehicle_dynamics import (
    FittedSimulationVehicleLap,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationRaceEvent,
)
from f1_rsai.modeling.race_strategy_optimizer_adapter import (
    SimulationFittedStrategyAgent,
)


def make_factory(*, minimum_improvement=0.5):
    return FittedRaceStrategyFactory(
        race_factory=fixtures.make_factory(),
        constraints=PitStrategyConstraints(
            minimum_distinct_compounds=1,
            maximum_total_stops=2,
        ),
        optimization_configuration=PitOptimizationConfig(
            minimum_stops=0,
            maximum_stops=1,
            maximum_candidates=1000,
            top_k=5,
        ),
        minimum_improvement_seconds=minimum_improvement,
    )


def make_progressed_state():
    factory = make_factory()

    result = factory.race_factory.vehicle_engine().run(
        fixtures.make_state(),
        maximum_steps=3,
    )

    return result.final_state


def test_factory_uses_actual_fitted_inference():
    factory = make_factory()
    forecast = factory.forecast_factory()

    assert forecast.inference is (factory.race_factory.binding.inference)

    assert forecast.pit_loss is (factory.race_factory.pit_loss)


def test_factory_constructs_fitted_strategy_agent():
    factory = make_factory()

    assert isinstance(
        factory.strategy_agent(),
        SimulationFittedStrategyAgent,
    )


def test_actual_optimizer_initial_boundary():
    factory = make_factory()
    state = fixtures.make_state()

    decision = factory.strategy_agent()(
        state,
        SimulationRaceEvent(race_lap=1),
        "D00",
    )

    assert decision.status == (SimulationStrategyStatus.UNAVAILABLE)

    assert not decision.strategy_changed


def test_actual_optimizer_progressed_boundary():
    factory = make_factory()
    state = make_progressed_state()

    decision = factory.strategy_agent()(
        state,
        SimulationRaceEvent(race_lap=4),
        "D00",
    )

    assert decision.status in {
        SimulationStrategyStatus.RETAINED,
        SimulationStrategyStatus.REVISED,
    }

    assert decision.forecast_fingerprint is not None
    assert len(decision.forecast_fingerprint) == 64


def test_actual_optimizer_decision_reproducibility():
    factory = make_factory()
    state = make_progressed_state()
    event = SimulationRaceEvent(race_lap=4)

    first = factory.strategy_agent()(
        state,
        event,
        "D00",
    )

    second = factory.strategy_agent()(
        state,
        event,
        "D00",
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_actual_optimizer_high_improvement_threshold():
    from f1_rsai.modeling.race_adaptive_strategy import apply_strategy_decisions

    state = make_progressed_state()
    event = SimulationRaceEvent(race_lap=4)
    initial = make_factory(minimum_improvement=0.0).strategy_agent()(state, event, "D00")
    assert initial.status in {SimulationStrategyStatus.RETAINED, SimulationStrategyStatus.REVISED}
    assert initial.forecast_fingerprint is not None
    revised = apply_strategy_decisions(state, event, (initial,))
    decision = make_factory(minimum_improvement=10000.0).strategy_agent()(revised, event, "D00")
    assert decision.status == SimulationStrategyStatus.RETAINED
    assert not decision.strategy_changed
    assert decision.forecast_fingerprint is not None


def test_actual_fitted_adaptive_race_completion():
    factory = make_factory()

    result = factory.adaptive_engine().run(
        fixtures.make_state(),
        fixtures.make_schedule(),
    )

    assert result.race_finished
    assert len(result.transitions) == 10
    assert result.review_count > 0

    decisions = [decision for transition in result.transitions for decision in transition.decisions]

    assert decisions

    assert any(decision.forecast_fingerprint is not None for decision in decisions)

    assert any(
        decision.status
        in {
            SimulationStrategyStatus.RETAINED,
            SimulationStrategyStatus.REVISED,
        }
        for decision in decisions
    )


def test_actual_fitted_adaptive_vehicle_provenance():
    factory = make_factory()

    result = factory.adaptive_engine().run(
        fixtures.make_state(),
        fixtures.make_schedule(),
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


def test_actual_fitted_adaptive_race_reproducibility():
    factory = make_factory()
    state = fixtures.make_state()
    schedule = fixtures.make_schedule()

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


def test_factory_fingerprint_reproducibility():
    first = make_factory()
    second = make_factory()

    assert first.fingerprint() == second.fingerprint()


def test_factory_threshold_affects_fingerprint():
    first = make_factory(minimum_improvement=0.5)

    second = make_factory(minimum_improvement=1.0)

    assert first.fingerprint() != second.fingerprint()


@pytest.mark.parametrize(
    "threshold",
    [
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_factory_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        make_factory(minimum_improvement=threshold)


def test_actual_optimizer_deployment_boundary():
    factory = make_factory()

    result = factory.adaptive_engine().run(
        fixtures.make_state(),
        fixtures.make_schedule(),
    )

    assert not factory.deployment_authorized
    assert not result.deployment_authorized

    assert all(
        not decision.deployment_authorized
        for transition in result.transitions
        for decision in transition.decisions
    )
