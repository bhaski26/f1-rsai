"""Weather strategy selection and fitted engine configuration tests."""

from dataclasses import replace

import pytest
import test_race_fitted_engine_factory as fitted_fixtures
import test_race_vehicle_simulation as vehicle_fixtures

from f1_rsai.modeling.pit_strategy_contract import (
    StrategyTyreInventory,
)
from f1_rsai.modeling.race_adaptive_strategy import (
    retain_strategy,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_simulation_tyre import (
    SimulationTyreSet,
)
from f1_rsai.modeling.race_weather_strategy import (
    WeatherResponsiveStrategyAgent,
)
from f1_rsai.modeling.race_weather_tyre_performance import (
    WeatherTyrePerformanceConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)


def make_factory():
    return replace(
        fitted_fixtures.make_factory(),
        weather_configuration=WeatherTyrePerformanceConfig(),
    )


def make_agent():
    return WeatherResponsiveStrategyAgent(
        retain_strategy,
        make_factory().pit_loss,
    )


def make_state():
    return vehicle_fixtures.make_state(
        with_stop=False,
    )


def test_weather_configuration_is_opt_in():
    factory = fitted_fixtures.make_factory()

    assert not factory.weather_enabled
    assert factory.weather_configuration is None


def test_weather_configuration_enabled():
    factory = make_factory()

    assert factory.weather_enabled


def test_weather_configuration_changes_factory_fingerprint():
    assert make_factory().fingerprint() != (fitted_fixtures.make_factory().fingerprint())


def test_weather_factory_provenance():
    payload = make_factory().payload()

    assert payload["weather_enabled"] is True

    assert payload["wet_degradation_source"] == ("assumed_weather_model")

    assert payload["wet_weather_historically_calibrated"] is False


def test_weather_factory_constructs_vehicle_engine():
    assert make_factory().vehicle_engine() is not None


def test_weather_factory_constructs_event_engine():
    assert make_factory().event_engine() is not None


def test_weather_factory_constructs_adaptive_engine():
    assert make_factory().adaptive_engine(make_agent()) is not None


def test_weather_factory_preserves_dry_progression():
    state = make_state()

    original = fitted_fixtures.make_factory()

    weather = make_factory()

    first = original.vehicle_engine().run(
        state,
        maximum_steps=3,
    )

    second = weather.vehicle_engine().run(
        state,
        maximum_steps=3,
    )

    assert first.final_state == second.final_state


def test_dry_weather_delegates_to_existing_strategy():
    state = make_state()

    event = SimulationRaceEvent(
        race_lap=1,
        weather=SimulationWeather.DRY,
    )

    decision = make_agent()(
        state,
        event,
        "D00",
    )

    expected = retain_strategy(
        state,
        event,
        "D00",
    )

    assert decision.recommended_stops == expected.recommended_stops

    assert decision.state_fingerprint == state.fingerprint()


def test_no_weather_switch_without_compatible_inventory():
    state = make_state()

    event = SimulationRaceEvent(
        race_lap=1,
        weather=SimulationWeather.WET,
    )

    assert (
        make_agent().candidates(
            state,
            event,
            "D00",
        )
        == ()
    )


def test_weather_strategy_no_inventory_mutation():
    state = make_state()

    before = state.fingerprint()

    make_agent()(
        state,
        SimulationRaceEvent(
            race_lap=1,
            weather=SimulationWeather.WET,
        ),
        "D00",
    )

    assert state.fingerprint() == before


def test_weather_strategy_reproducible():
    state = make_state()

    event = SimulationRaceEvent(
        race_lap=1,
        weather=SimulationWeather.WET,
    )

    agent = make_agent()

    first = agent(
        state,
        event,
        "D00",
    )

    second = agent(
        state,
        event,
        "D00",
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_weather_strategy_respects_closed_pit_lane():
    state = make_state()

    event = SimulationRaceEvent(
        race_lap=1,
        weather=SimulationWeather.WET,
        pit_lane_closed=True,
    )

    assert (
        make_agent().candidates(
            state,
            event,
            "D00",
        )
        == ()
    )


def test_weather_strategy_rejects_incorrect_lap_boundary():
    with pytest.raises(ValueError):
        make_agent()(
            make_state(),
            SimulationRaceEvent(
                race_lap=2,
                weather=SimulationWeather.WET,
            ),
            "D00",
        )


def test_weather_strategy_rejects_unknown_driver():
    with pytest.raises(ValueError):
        make_agent()(
            make_state(),
            SimulationRaceEvent(
                race_lap=1,
            ),
            "UNKNOWN",
        )


def test_weather_strategy_has_forecast_provenance():
    decision = make_agent()(
        make_state(),
        SimulationRaceEvent(
            race_lap=1,
            weather=SimulationWeather.WET,
        ),
        "D00",
    )

    assert decision.forecast_fingerprint is not None
    assert len(decision.forecast_fingerprint) == 64


def test_wet_inventory_contract():
    tyre = SimulationTyreSet(
        set_id="D00_WET",
        compound=TyreDegradationCompound.WET,
        age_laps=0,
    )

    inventory = StrategyTyreInventory(
        sets=(tyre,),
    )

    assert inventory.set_for("D00_WET") == tyre
