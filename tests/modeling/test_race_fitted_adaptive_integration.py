"""End-to-end fitted adaptive strategy integration tests."""

from dataclasses import replace

import pytest
import test_race_fitted_pace_anchor as anchor_fixtures
import test_race_fitted_strategy_factory as strategy_fixtures
import test_race_synthetic_optimizer_bridge as bridge_fixtures

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_adaptive_strategy import (
    SimulationStrategyStatus,
    apply_strategy_decisions,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_synthetic_optimizer_bridge import (
    SyntheticFittedOptimizerBridge,
)


def make_factory():
    return strategy_fixtures.make_factory()


def make_state(completed_laps=5):
    return anchor_fixtures.make_progressed_state(completed_laps)


def test_factory_supplies_actual_binding():
    factory = make_factory()
    agent = factory.strategy_agent()

    assert agent.binding is factory.race_factory.binding


def test_factory_passes_compound_offsets():
    factory = make_factory()

    assert factory.forecast_factory().offsets is factory.offsets


def test_actual_strategy_review_on_fresh_tyre():
    state = make_state()

    assert state.entry_for("D00").vehicle.tyre.age_laps == 0

    event = SimulationRaceEvent(race_lap=6)

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    assert decision.status in {
        SimulationStrategyStatus.RETAINED,
        SimulationStrategyStatus.REVISED,
    }

    assert decision.forecast_fingerprint is not None


def test_fresh_tyre_review_preserves_physical_state():
    state = make_state()
    before = state.fingerprint()

    event = SimulationRaceEvent(race_lap=6)

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    assert state.fingerprint() == before

    revised = apply_strategy_decisions(
        state,
        event,
        (decision,),
    )

    assert revised.entry_for("D00").vehicle.tyre.age_laps == 0

    assert revised.entry_for("D00").vehicle == state.entry_for("D00").vehicle


def test_fresh_tyre_strategy_reproducibility():
    state = make_state()
    event = SimulationRaceEvent(race_lap=6)
    agent = make_factory().strategy_agent()

    first = agent(state, event, "D00")
    second = agent(state, event, "D00")

    assert first == second
    assert first.fingerprint() == second.fingerprint()


@pytest.mark.parametrize(
    "completed_laps",
    [3, 5, 6],
)
def test_fitted_review_across_tyre_lifecycle(
    completed_laps,
):
    state = make_state(completed_laps)

    event = SimulationRaceEvent(race_lap=completed_laps + 1)

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    assert decision.status in {
        SimulationStrategyStatus.RETAINED,
        SimulationStrategyStatus.REVISED,
    }

    assert decision.forecast_fingerprint is not None


def test_fitted_review_rejects_non_green_forecast():
    state = make_state()

    event = SimulationRaceEvent(
        race_lap=6,
        condition=PitTrackCondition.SAFETY_CAR,
    )

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    assert decision.status is SimulationStrategyStatus.UNAVAILABLE


@pytest.mark.parametrize(
    "weather",
    [
        SimulationWeather.DAMP,
        SimulationWeather.WET,
    ],
)
def test_fitted_review_rejects_unsupported_weather(weather):
    state = make_state()

    event = SimulationRaceEvent(
        race_lap=6,
        weather=weather,
    )

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    assert decision.status is SimulationStrategyStatus.UNAVAILABLE


def test_fitted_review_respects_pit_lane_closure():
    state = make_state(3)

    event = SimulationRaceEvent(
        race_lap=4,
        pit_lane_closed=True,
    )

    decision = make_factory().strategy_agent()(
        state,
        event,
        "D00",
    )

    if decision.recommended_stops is not None:
        assert all(stop.pit_lap != event.race_lap for stop in decision.recommended_stops)


def test_bound_bridge_validates_actual_anchor():
    factory = make_factory()
    context = bridge_fixtures.make_context()

    bridge = SyntheticFittedOptimizerBridge(
        factory.forecast_factory(),
        binding=factory.race_factory.binding,
    )

    bridge.validate_context(context)

    assert len(bridge.context_fingerprint(context)) == 64


def test_bound_bridge_rejects_forged_binding():
    factory = make_factory()
    context = bridge_fixtures.make_context()

    synthetic = replace(
        context.synthetic_anchor,
        binding_fingerprint="0" * 64,
    )

    forged = replace(
        context,
        synthetic_anchor=synthetic,
    )

    bridge = SyntheticFittedOptimizerBridge(
        factory.forecast_factory(),
        binding=factory.race_factory.binding,
    )

    with pytest.raises(
        ValueError,
        match="binding fingerprint mismatch",
    ):
        bridge.optimizer(forged)


def test_bound_bridge_rejects_non_green_context():
    factory = make_factory()
    context = bridge_fixtures.make_context()

    race = replace(
        context.snapshot.race_state,
        track_condition=PitTrackCondition.SAFETY_CAR,
    )

    snapshot = replace(
        context.snapshot,
        race_state=race,
    )

    neutralized = replace(
        context,
        snapshot=snapshot,
    )

    bridge = SyntheticFittedOptimizerBridge(
        factory.forecast_factory(),
        binding=factory.race_factory.binding,
    )

    with pytest.raises(
        ValueError,
        match="requires green conditions",
    ):
        bridge.optimizer(neutralized)


def test_bound_context_provenance_is_distinct():
    factory = make_factory()
    context = bridge_fixtures.make_context()

    unbound = SyntheticFittedOptimizerBridge(factory.forecast_factory())

    bound = SyntheticFittedOptimizerBridge(
        factory.forecast_factory(),
        binding=factory.race_factory.binding,
    )

    assert bound.context_fingerprint(context) != unbound.context_fingerprint(context)


def test_factory_declares_synthetic_anchor_policy():
    payload = make_factory().payload()

    assert payload["zero_age_anchor_supported"] is True
    assert payload["observed_anchor"] is False
    assert payload["deployment_authorized"] is False


def test_factory_reproducibility():
    first = make_factory()
    second = make_factory()

    assert first.fingerprint() == second.fingerprint()
