"""Physical wet tyre allocation and hybrid vehicle model tests."""

from dataclasses import replace

import pytest

from f1_rsai.modeling.pit_strategy_contract import (
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
)
from f1_rsai.modeling.race_physical_tyre_plan import (
    PhysicalTyrePlan,
)
from f1_rsai.modeling.race_simulation_tyre import (
    SimulationTyreSet,
)
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationVehicleModel,
)
from f1_rsai.modeling.race_weather_vehicle_model import (
    AssumedWetVehicleLap,
    WeatherCapableVehicleModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)
from tests.modeling import test_race_vehicle_simulation as fixtures

MEDIUM = TyreDegradationCompound.MEDIUM
HARD = TyreDegradationCompound.HARD
INTERMEDIATE = TyreDegradationCompound.INTERMEDIATE
WET = TyreDegradationCompound.WET


def make_tyre(
    set_id="W01",
    compound=WET,
    age=0,
    available=True,
):
    return SimulationTyreSet(
        set_id=set_id,
        compound=compound,
        age_laps=age,
        available=available,
    )


def make_plan(
    *,
    stops=None,
    remount=False,
    maximum_age=40,
):
    mounted = make_tyre(
        set_id="M01",
        compound=MEDIUM,
        available=False,
    )

    inventory = StrategyTyreInventory(
        (
            make_tyre(
                set_id="I01",
                compound=INTERMEDIATE,
            ),
            make_tyre(),
            make_tyre(
                set_id="H01",
                compound=HARD,
            ),
        )
    )

    if stops is None:
        stops = (
            PlannedPitStop(2, "I01"),
            PlannedPitStop(5, "W01"),
            PlannedPitStop(8, "H01"),
        )

    return PhysicalTyrePlan(
        completed_laps=0,
        scheduled_laps=10,
        mounted=mounted,
        inventory=inventory,
        stops=stops,
        policy=PitInventoryPolicy(
            allow_remounting=remount,
            maximum_remount_age_laps=maximum_age,
        ),
    )


def make_model():
    return WeatherCapableVehicleModel(
        SimulationVehicleModel(
            fixtures.make_vehicle_config(),
        )
    )


@pytest.mark.parametrize(
    "compound",
    [
        MEDIUM,
        HARD,
        INTERMEDIATE,
        WET,
        TyreDegradationCompound.SOFT,
    ],
)
def test_simulation_supports_all_five_compounds(compound):
    tyre = make_tyre(compound=compound)

    assert tyre.compound == compound


@pytest.mark.parametrize(
    "compound",
    [INTERMEDIATE, WET],
)
def test_phase6_base_contract_remains_dry_only(compound):
    with pytest.raises(ValueError):
        StrategyTyreSet(
            set_id="W01",
            compound=compound,
            age_laps=0,
        )


def test_unknown_simulation_compound_rejected():
    with pytest.raises(ValueError):
        make_tyre(
            compound=TyreDegradationCompound.UNKNOWN,
        )


@pytest.mark.parametrize(
    "age",
    [-1, True, 1.5],
)
def test_invalid_simulation_tyre_age(age):
    with pytest.raises(ValueError):
        make_tyre(age=age)


def test_invalid_availability_rejected():
    with pytest.raises(ValueError):
        make_tyre(available=1)


def test_simulation_tyre_compatible_with_physical_inventory():
    tyre = make_tyre()

    inventory = StrategyTyreInventory((tyre,))

    assert inventory.set_for("W01") == tyre


def test_dry_tyre_conversion():
    tyre = make_tyre(compound=MEDIUM)

    converted = tyre.as_dry_strategy_tyre()

    assert type(converted) is StrategyTyreSet
    assert converted.compound == MEDIUM


@pytest.mark.parametrize(
    "compound",
    [INTERMEDIATE, WET],
)
def test_wet_tyre_cannot_convert_to_dry_strategy(compound):
    tyre = make_tyre(compound=compound)

    with pytest.raises(ValueError):
        tyre.as_dry_strategy_tyre()


def test_replacement_preserves_simulation_tyre_type():
    tyre = make_tyre()

    aged = replace(
        tyre,
        age_laps=3,
    )

    assert isinstance(aged, SimulationTyreSet)
    assert aged.age_laps == 3
    assert tyre.age_laps == 0


def test_complete_weather_transition_plan():
    mounted, inventory = make_plan().project()

    assert mounted.set_id == "H01"
    assert mounted.age_laps == 2
    assert inventory.set_for("M01").age_laps == 2
    assert inventory.set_for("I01").age_laps == 3
    assert inventory.set_for("W01").age_laps == 3


def test_physical_set_conservation():
    mounted, inventory = make_plan().project()

    assert {tyre.set_id for tyre in inventory.sets} == {
        "M01",
        "I01",
        "W01",
        "H01",
    }

    assert inventory.set_for(mounted.set_id) == mounted


def test_off_car_tyres_do_not_age():
    plan = make_plan(
        stops=(PlannedPitStop(2, "I01"),),
    )

    _, inventory = plan.project()

    assert inventory.set_for("W01").age_laps == 0
    assert inventory.set_for("H01").age_laps == 0


def test_wet_remounting_preserves_accumulated_age():
    plan = make_plan(
        remount=True,
        stops=(
            PlannedPitStop(2, "W01"),
            PlannedPitStop(4, "I01"),
            PlannedPitStop(7, "W01"),
        ),
    )

    mounted, inventory = plan.project()

    assert mounted.set_id == "W01"
    assert mounted.age_laps == 5
    assert inventory.set_for("I01").age_laps == 3


def test_remounting_disabled_rejects_reused_set():
    with pytest.raises(ValueError):
        make_plan(
            stops=(
                PlannedPitStop(2, "W01"),
                PlannedPitStop(4, "I01"),
                PlannedPitStop(7, "W01"),
            ),
        )


def test_remounting_age_limit_enforced():
    with pytest.raises(ValueError):
        make_plan(
            remount=True,
            maximum_age=2,
            stops=(
                PlannedPitStop(2, "W01"),
                PlannedPitStop(5, "I01"),
                PlannedPitStop(7, "W01"),
            ),
        )


def test_final_lap_pit_stop_rejected():
    with pytest.raises(ValueError):
        make_plan(
            stops=(PlannedPitStop(10, "W01"),),
        )


def test_unknown_replacement_rejected():
    with pytest.raises(ValueError):
        make_plan(
            stops=(PlannedPitStop(2, "UNKNOWN"),),
        )


def test_self_exchange_rejected():
    with pytest.raises(ValueError):
        make_plan(
            stops=(PlannedPitStop(2, "M01"),),
        )


def test_physical_plan_reproducible():
    assert make_plan().fingerprint() == (make_plan().fingerprint())


def test_physical_plan_does_not_mutate_initial_inventory():
    plan = make_plan()

    original = plan.inventory.fingerprint()

    plan.project()

    assert plan.inventory.fingerprint() == original


def test_dry_vehicle_model_behavior_preserved():
    model = make_model()
    vehicle = fixtures.make_vehicle()

    assert model.advance(vehicle) == (model.dry_model.advance(vehicle))


@pytest.mark.parametrize(
    "compound",
    [INTERMEDIATE, WET],
)
def test_wet_vehicle_progression(compound):
    model = make_model()

    vehicle = replace(
        fixtures.make_vehicle(),
        tyre=make_tyre(
            compound=compound,
            age=3,
            available=False,
        ),
    )

    lap = model.advance(vehicle)

    assert isinstance(lap, AssumedWetVehicleLap)
    assert lap.after.tyre.age_laps == 4
    assert lap.after.tyre.compound == compound
    assert lap.after.fuel_kg < vehicle.fuel_kg


@pytest.mark.parametrize(
    ("compound", "expected"),
    [
        (INTERMEDIATE, 1.2),
        (WET, 0.8),
    ],
)
def test_assumed_wet_degradation(compound, expected):
    model = make_model()

    vehicle = replace(
        fixtures.make_vehicle(),
        tyre=make_tyre(
            compound=compound,
            age=10,
            available=False,
        ),
    )

    lap = model.advance(vehicle)

    assert lap.degradation_seconds == pytest.approx(
        expected,
    )


def test_wet_vehicle_lap_provenance():
    vehicle = replace(
        fixtures.make_vehicle(),
        tyre=make_tyre(
            available=False,
        ),
    )

    payload = make_model().advance(vehicle).payload()

    assert payload["degradation_source"] == ("assumed_wet_weather_model")

    assert payload["historically_calibrated"] is False
    assert payload["deployment_authorized"] is False


def test_wet_vehicle_insufficient_fuel():
    vehicle = replace(
        fixtures.make_vehicle(),
        tyre=make_tyre(
            available=False,
        ),
        fuel_kg=0.0,
    )

    with pytest.raises(ValueError):
        make_model().advance(vehicle)


def test_wet_vehicle_progression_reproducible():
    vehicle = replace(
        fixtures.make_vehicle(),
        tyre=make_tyre(
            available=False,
        ),
    )

    assert make_model().advance(vehicle).fingerprint() == (
        make_model().advance(vehicle).fingerprint()
    )
