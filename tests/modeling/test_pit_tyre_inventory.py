"""Physical tyre inventory conservation and transition tests."""

from dataclasses import replace

import pytest

from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyError,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryError,
    PitInventoryPolicy,
    PitInventoryState,
    PitTyreInventoryEngine,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT


def make_state():
    return PitInventoryState(
        race_state=PitRaceState(
            driver_id="D00",
            circuit_id="suzuka",
            completed_laps=20,
            scheduled_laps=53,
            current_tyre=StrategyTyreSet(
                "H01",
                HARD,
                10,
                False,
            ),
            used_compounds=(HARD,),
        ),
        inventory=StrategyTyreInventory(
            (
                StrategyTyreSet("M01", MEDIUM, 0),
                StrategyTyreSet("S01", SOFT, 3),
                StrategyTyreSet("H02", HARD, 0, False),
            )
        ),
    )


def make_engine(remount=False, maximum_age=40):
    return PitTyreInventoryEngine(
        PitInventoryPolicy(
            allow_remounting=remount,
            maximum_remount_age_laps=maximum_age,
        )
    )


def test_inventory_total_sets():
    assert make_state().total_tyre_sets == 4


def test_mounted_set_excluded():
    state = make_state()

    with pytest.raises(PitInventoryError):
        replace(
            state,
            inventory=StrategyTyreInventory(
                (
                    *state.inventory.sets,
                    state.race_state.current_tyre,
                )
            ),
        )


def test_invalid_inventory_state():
    with pytest.raises(PitInventoryError):
        replace(make_state(), inventory=None)


def test_invalid_remount_policy():
    with pytest.raises(PitInventoryError):
        PitInventoryPolicy(allow_remounting=1)


def test_invalid_remount_age():
    with pytest.raises(TyreDegradationError):
        PitInventoryPolicy(maximum_remount_age_laps=0)


def test_advance_race():
    state = make_state()

    advanced = make_engine().advance(
        state,
        completed_laps=25,
    )

    assert advanced.race_state.completed_laps == 25
    assert advanced.race_state.current_tyre.age_laps == 15


def test_advance_preserves_inventory():
    state = make_state()

    advanced = make_engine().advance(
        state,
        completed_laps=25,
    )

    assert advanced.inventory == state.inventory
    assert advanced.total_tyre_sets == state.total_tyre_sets


def test_advance_identity():
    state = make_state()

    assert (
        make_engine().advance(
            state,
            completed_laps=20,
        )
        == state
    )


def test_advance_backward_rejected():
    with pytest.raises(PitInventoryError):
        make_engine().advance(
            make_state(),
            completed_laps=19,
        )


def test_advance_beyond_race_rejected():
    with pytest.raises(PitInventoryError):
        make_engine().advance(
            make_state(),
            completed_laps=54,
        )


def test_advance_to_finish():
    result = make_engine().advance(
        make_state(),
        completed_laps=53,
    )

    assert result.race_state.race_finished
    assert result.race_state.current_tyre.age_laps == 43


def test_fresh_tyre_mount():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert result.mounted_tyre.compound == MEDIUM
    assert result.mounted_tyre.age_laps == 0
    assert not result.mounted_tyre.available


def test_removed_tyre_age():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert result.removed_tyre.set_id == "H01"
    assert result.removed_tyre.age_laps == 20


def test_removed_tyre_retired_by_default():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert not result.removed_tyre_reusable


def test_remount_enabled():
    result = make_engine(remount=True).pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert result.removed_tyre_reusable


def test_remount_age_limit():
    result = make_engine(
        remount=True,
        maximum_age=19,
    ).pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert not result.removed_tyre_reusable


def test_exact_remount_age_limit():
    result = make_engine(
        remount=True,
        maximum_age=20,
    ).pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert not result.removed_tyre_reusable


def test_pit_stop_count_increment():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert result.after.race_state.completed_pit_stops == 1


def test_used_compound_history():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert result.after.race_state.used_compounds == (
        HARD,
        MEDIUM,
    )


def test_pit_lap_boundary():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert result.after.race_state.completed_laps == 30
    assert result.after.race_state.next_lap == 31


@pytest.mark.parametrize("pit_lap", [19, 20, 53, 54])
def test_invalid_pit_boundary(pit_lap):
    with pytest.raises(PitInventoryError):
        make_engine().pit(
            make_state(),
            pit_lap=pit_lap,
            replacement_set_id="M01",
        )


def test_unavailable_replacement():
    with pytest.raises(PitInventoryError):
        make_engine().pit(
            make_state(),
            pit_lap=30,
            replacement_set_id="H02",
        )


def test_unknown_replacement():
    with pytest.raises(PitStrategyError):
        make_engine().pit(
            make_state(),
            pit_lap=30,
            replacement_set_id="UNKNOWN",
        )


def test_mounted_tyre_cannot_replace_itself():
    with pytest.raises(PitStrategyError):
        make_engine().pit(
            make_state(),
            pit_lap=30,
            replacement_set_id="H01",
        )


def test_used_replacement_age_preserved():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="S01",
    )

    assert result.mounted_tyre.age_laps == 3


def test_physical_inventory_conservation():
    state = make_state()

    result = make_engine().pit(
        state,
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert result.after.total_tyre_sets == state.total_tyre_sets

    before_ids = {
        state.race_state.current_tyre.set_id,
        *(tyre.set_id for tyre in state.inventory.sets),
    }

    after_ids = {
        result.after.race_state.current_tyre.set_id,
        *(tyre.set_id for tyre in result.after.inventory.sets),
    }

    assert before_ids == after_ids


def test_original_state_unchanged():
    state = make_state()
    fingerprint = state.fingerprint()

    make_engine().pit(
        state,
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert state.fingerprint() == fingerprint
    assert state.race_state.current_tyre.set_id == "H01"


def test_two_stop_inventory():
    engine = make_engine()

    first = engine.pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    second = engine.pit(
        first.after,
        pit_lap=45,
        replacement_set_id="S01",
    )

    assert second.removed_tyre.age_laps == 15
    assert second.mounted_tyre.age_laps == 3
    assert second.after.race_state.completed_pit_stops == 2
    assert second.after.total_tyre_sets == 4

    assert second.after.race_state.used_compounds == (
        HARD,
        MEDIUM,
        SOFT,
    )


def test_retired_tyre_cannot_be_remounted():
    engine = make_engine()

    first = engine.pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    with pytest.raises(PitInventoryError):
        engine.pit(
            first.after,
            pit_lap=40,
            replacement_set_id="H01",
        )


def test_remount_preserves_accumulated_age():
    engine = make_engine(remount=True)

    first = engine.pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    second = engine.pit(
        first.after,
        pit_lap=40,
        replacement_set_id="H01",
    )

    assert second.mounted_tyre.set_id == "H01"
    assert second.mounted_tyre.age_laps == 20
    assert second.removed_tyre.age_laps == 10

    finished = engine.advance(
        second.after,
        completed_laps=53,
    )

    assert finished.race_state.current_tyre.age_laps == 33


def test_same_lap_second_stop_rejected():
    engine = make_engine()

    first = engine.pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    with pytest.raises(PitInventoryError):
        engine.pit(
            first.after,
            pit_lap=30,
            replacement_set_id="S01",
        )


def test_tampered_transition():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    with pytest.raises(PitInventoryError):
        replace(result, after=result.before)


def test_tampered_transition_lap():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    with pytest.raises(PitInventoryError):
        replace(result, pit_lap=31)


def test_transition_fingerprint_deterministic():
    engine = make_engine()
    state = make_state()

    first = engine.pit(
        state,
        pit_lap=30,
        replacement_set_id="M01",
    )

    second = engine.pit(
        state,
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert first.fingerprint() == second.fingerprint()


def test_policy_fingerprint_changes():
    first = PitInventoryPolicy()
    second = PitInventoryPolicy(allow_remounting=True)

    assert first.fingerprint() != second.fingerprint()


def test_transition_not_deployment_authorized():
    result = make_engine().pit(
        make_state(),
        pit_lap=30,
        replacement_set_id="M01",
    )

    assert not result.deployment_authorized
    assert result.payload()["deployment_authorized"] is False
