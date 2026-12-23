"""Regression tests for weather, incidents and event-aware simulation."""

from dataclasses import replace
from math import fsum

import pytest
import test_race_vehicle_simulation as fixtures

from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.race_event_simulation import (
    EventSimulationEngine,
    EventSimulationResult,
)
from f1_rsai.modeling.race_simulation_conditions import (
    SimulationConditionAdjustment,
    SimulationConditionConfig,
    SimulationOvertakingModel,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventConfig,
    SimulationEventGenerator,
    SimulationEventSchedule,
    SimulationIncident,
    SimulationIncidentKind,
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)

GREEN = PitTrackCondition.GREEN
SC = PitTrackCondition.SAFETY_CAR
VSC = PitTrackCondition.VIRTUAL_SAFETY_CAR

DRIVERS = ("D00", "D01", "D02")


def make_engine():
    return EventSimulationEngine(fixtures.make_engine())


def make_schedule(*events):
    return SimulationEventSchedule(
        10,
        tuple(events),
    )


def make_zero_probability_config(**changes):
    config = SimulationEventConfig(
        minor_incident_probability=0.0,
        major_incident_probability=0.0,
        mechanical_retirement_probability=0.0,
        safety_car_probability=0.0,
        virtual_safety_car_probability=0.0,
        rain_start_probability=0.0,
        rain_end_probability=0.0,
    )

    return replace(config, **changes)


def test_default_event():
    event = make_schedule().event_for(3)

    assert event.condition == GREEN
    assert event.weather == SimulationWeather.DRY
    assert not event.incidents


def test_duplicate_event_rejected():
    with pytest.raises(RaceSimulationError):
        make_schedule(
            SimulationRaceEvent(3),
            SimulationRaceEvent(3),
        )


def test_unordered_events_rejected():
    with pytest.raises(RaceSimulationError):
        make_schedule(
            SimulationRaceEvent(4),
            SimulationRaceEvent(3),
        )


def test_event_outside_race_rejected():
    with pytest.raises(RaceSimulationError):
        make_schedule(SimulationRaceEvent(11))


def test_duplicate_incidents_rejected():
    incident = SimulationIncident(
        "D00",
        SimulationIncidentKind.MINOR,
    )

    with pytest.raises(RaceSimulationError):
        SimulationRaceEvent(
            1,
            incidents=(incident, incident),
        )


def test_retirement_delay_rejected():
    with pytest.raises(RaceSimulationError):
        SimulationIncident(
            "D00",
            SimulationIncidentKind.MAJOR,
            delay_seconds=3.0,
            retirement=True,
        )


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_event_probability(value):
    with pytest.raises(TyreDegradationError):
        SimulationEventConfig(
            minor_incident_probability=value,
        )


def test_combined_probability_rejected():
    with pytest.raises(RaceSimulationError):
        SimulationEventConfig(
            minor_incident_probability=0.8,
            major_incident_probability=0.8,
        )


def test_seeded_generation():
    generator = SimulationEventGenerator()

    first = generator.generate(
        60,
        DRIVERS,
        seed=42,
    )

    second = generator.generate(
        60,
        DRIVERS,
        seed=42,
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_driver_order_independence():
    generator = SimulationEventGenerator()

    first = generator.generate(60, DRIVERS)

    second = generator.generate(
        60,
        tuple(reversed(DRIVERS)),
    )

    assert first.fingerprint() == second.fingerprint()


def test_zero_probability_generation():
    schedule = SimulationEventGenerator(make_zero_probability_config()).generate(10, DRIVERS)

    assert all(
        event.condition == GREEN and event.weather == SimulationWeather.DRY and not event.incidents
        for event in schedule.events
    )


def test_guaranteed_retirement():
    schedule = SimulationEventGenerator(
        make_zero_probability_config(
            mechanical_retirement_probability=1.0,
        )
    ).generate(10, DRIVERS)

    assert len(schedule.events[0].incidents) == 3

    assert all(incident.retirement for incident in schedule.events[0].incidents)

    assert all(not event.incidents for event in schedule.events[1:])


def test_major_incident_triggers_safety_car():
    schedule = SimulationEventGenerator(
        make_zero_probability_config(
            major_incident_probability=1.0,
        )
    ).generate(10, DRIVERS)

    assert schedule.event_for(1).condition == SC
    assert schedule.event_for(2).condition == SC
    assert schedule.event_for(3).condition == SC
    assert schedule.event_for(4).condition == GREEN


def test_weather_progression():
    schedule = SimulationEventGenerator(
        make_zero_probability_config(
            rain_start_probability=1.0,
        )
    ).generate(10, DRIVERS)

    assert schedule.event_for(1).weather == SimulationWeather.DAMP
    assert schedule.event_for(2).weather == SimulationWeather.WET


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        (GREEN, 90.0),
        (PitTrackCondition.YELLOW, 94.5),
        (SC, 135.0),
        (VSC, 117.0),
    ],
)
def test_condition_pace(condition, expected):
    adjustment = SimulationConditionAdjustment(
        90.0,
        condition,
        SimulationWeather.DRY,
        GREEN,
        SimulationConditionConfig(),
    )

    assert adjustment.adjusted_driving_time_seconds == pytest.approx(expected)


def test_wet_pace():
    adjustment = SimulationConditionAdjustment(
        90.0,
        GREEN,
        SimulationWeather.WET,
        GREEN,
        SimulationConditionConfig(),
    )

    assert adjustment.weather_delay_seconds == pytest.approx(18.0)


def test_combined_weather_and_neutralization():
    adjustment = SimulationConditionAdjustment(
        90.0,
        SC,
        SimulationWeather.WET,
        GREEN,
        SimulationConditionConfig(),
    )

    assert adjustment.adjusted_driving_time_seconds == pytest.approx(162.0)


@pytest.mark.parametrize(
    ("previous", "expected"),
    [(SC, 1.0), (VSC, 0.3), (GREEN, 0.0)],
)
def test_restart_loss(previous, expected):
    adjustment = SimulationConditionAdjustment(
        90.0,
        GREEN,
        SimulationWeather.DRY,
        previous,
        SimulationConditionConfig(),
    )

    assert adjustment.restart_loss_seconds == expected


def make_overtaking_state():
    race = fixtures.make_state().race

    return replace(
        race,
        drivers=tuple(
            replace(
                driver,
                completed_laps=1,
                elapsed_time_seconds=90.0 + index,
            )
            for index, driver in enumerate(race.drivers)
        ),
    )


def test_green_overtaking_allowed():
    result = SimulationOvertakingModel().evaluate(
        make_overtaking_state(),
        {
            "D00": 90.0,
            "D01": 88.0,
            "D02": 91.0,
        },
        condition=GREEN,
    )

    assert result[1].restriction_loss_seconds == 0.0


def test_small_overtaking_advantage_restricted():
    result = SimulationOvertakingModel().evaluate(
        make_overtaking_state(),
        {
            "D00": 90.0,
            "D01": 88.8,
            "D02": 91.0,
        },
        condition=GREEN,
    )

    assert result[1].restriction_loss_seconds == pytest.approx(0.4)


@pytest.mark.parametrize(
    "condition",
    [SC, VSC, PitTrackCondition.YELLOW],
)
def test_neutralized_overtaking_restricted(condition):
    result = SimulationOvertakingModel().evaluate(
        make_overtaking_state(),
        {
            "D00": 90.0,
            "D01": 88.0,
            "D02": 91.0,
        },
        condition=condition,
    )

    assert result[1].restriction_loss_seconds == pytest.approx(1.2)


def test_pitting_driver_can_be_passed():
    result = SimulationOvertakingModel().evaluate(
        make_overtaking_state(),
        {
            "D00": 110.0,
            "D01": 88.0,
            "D02": 91.0,
        },
        condition=SC,
        pitting_drivers=("D00",),
    )

    assert result[1].restriction_loss_seconds == 0.0


def test_missing_overtaking_proposal_rejected():
    with pytest.raises(RaceSimulationError):
        SimulationOvertakingModel().evaluate(
            make_overtaking_state(),
            {"D00": 90.0},
            condition=GREEN,
        )


def test_complete_event_simulation():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(),
    )

    assert result.race_finished
    assert len(result.transitions) == 10


def test_safety_car_increases_driving_time():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(3, condition=SC),
        ),
    )

    assert all(
        item.neutralization_delay_seconds > 0.0 for item in result.transitions[2].adjustments
    )


def test_safety_car_restart_integrated():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(3, condition=SC),
        ),
    )

    assert all(item.restart_loss_seconds == 1.0 for item in result.transitions[3].adjustments)


def test_weather_delay_integrated():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(
                3,
                weather=SimulationWeather.WET,
            ),
        ),
    )

    assert all(item.weather_delay_seconds > 0.0 for item in result.transitions[2].adjustments)


def test_minor_incident_delay():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(
                3,
                incidents=(
                    SimulationIncident(
                        "D00",
                        SimulationIncidentKind.MINOR,
                        delay_seconds=5.0,
                    ),
                ),
            ),
        ),
    )

    adjustments = {item.driver_id: item for item in result.transitions[2].adjustments}

    assert adjustments["D00"].incident_delay_seconds == 5.0
    assert adjustments["D01"].incident_delay_seconds == 0.0


def test_retirement_integrated():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(
                3,
                incidents=(
                    SimulationIncident(
                        "D00",
                        SimulationIncidentKind.MECHANICAL,
                        retirement=True,
                    ),
                ),
            ),
        ),
    )

    driver = result.final_state.race.driver_for("D00")

    assert driver.status == SimulationDriverStatus.RETIRED
    assert driver.completed_laps == 2
    assert result.transitions[2].retired_driver_ids == ("D00",)

    entry = result.final_state.entry_for("D00")

    assert entry.vehicle.tyre.age_laps == 2
    assert not entry.planned_stops
    assert not entry.executed_stops


def test_all_drivers_retire():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(
                1,
                incidents=tuple(
                    SimulationIncident(
                        identity,
                        SimulationIncidentKind.MAJOR,
                        retirement=True,
                    )
                    for identity in DRIVERS
                ),
            ),
        ),
    )

    assert result.race_finished
    assert len(result.transitions) == 1
    assert result.transitions[0].base_transition is None
    assert result.final_state.race.revision == 1


def test_pit_lane_closure():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(
                5,
                pit_lane_closed=True,
            ),
        ),
    )

    entry = result.final_state.entry_for("D00")

    assert not entry.executed_stops
    assert entry.inventory.available_sets
    assert result.transitions[4].cancelled_stop_count == 1


def test_unknown_incident_driver_rejected():
    with pytest.raises(
        RaceSimulationError,
        match="unknown driver",
    ):
        make_engine().step(
            fixtures.make_state(),
            SimulationRaceEvent(
                1,
                incidents=(
                    SimulationIncident(
                        "UNKNOWN",
                        SimulationIncidentKind.MINOR,
                    ),
                ),
            ),
        )


def test_wrong_event_lap_rejected():
    with pytest.raises(RaceSimulationError):
        make_engine().step(
            fixtures.make_state(),
            SimulationRaceEvent(2),
        )


def test_event_time_conservation():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(
            SimulationRaceEvent(3, condition=SC),
            SimulationRaceEvent(
                6,
                weather=SimulationWeather.WET,
            ),
        ),
    )

    for driver in result.final_state.race.drivers:
        base_seconds = fsum(
            lap.total_time_seconds
            for transition in result.transitions
            if transition.base_transition is not None
            for lap in transition.base_transition.laps
            if lap.driver_id == driver.driver_id
        )

        event_seconds = fsum(
            adjustment.total_seconds
            for transition in result.transitions
            for adjustment in transition.adjustments
            if adjustment.driver_id == driver.driver_id
        )

        assert driver.elapsed_time_seconds == pytest.approx(base_seconds + event_seconds)


def test_deterministic_event_replay():
    state = fixtures.make_state()

    schedule = SimulationEventGenerator().generate(
        10,
        DRIVERS,
        seed=42,
    )

    first = make_engine().run(state, schedule)
    second = make_engine().run(state, schedule)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_partial_event_simulation():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(),
        maximum_steps=3,
    )

    assert not result.race_finished
    assert len(result.transitions) == 3


def test_zero_step_budget():
    state = fixtures.make_state()

    result = make_engine().run(
        state,
        make_schedule(),
        maximum_steps=0,
    )

    assert result.final_state == state


def test_tampered_adjustments_rejected():
    transition = make_engine().step(
        fixtures.make_state(),
        SimulationRaceEvent(1),
    )

    with pytest.raises(RaceSimulationError):
        replace(
            transition,
            adjustments=transition.adjustments[:-1],
        )


def test_discontinuous_history_rejected():
    state = fixtures.make_state()
    schedule = make_schedule()

    result = make_engine().run(
        state,
        schedule,
    )

    with pytest.raises(RaceSimulationError):
        EventSimulationResult(
            state,
            schedule,
            result.transitions[1:],
        )


def test_deployment_boundary():
    result = make_engine().run(
        fixtures.make_state(),
        make_schedule(),
    )

    assert not result.deployment_authorized
