"""Regression coverage for authoritative simulation tyre lifecycle."""

from dataclasses import replace

import pytest

from f1_rsai.modeling.pit_strategy_contract import (
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.race_tyre_lifecycle import (
    SimulationTyreLifecycleEngine,
    SimulationTyreLifecyclePolicy,
    SimulationTyreLifecycleState,
)
from f1_rsai.modeling.race_vehicle_inventory import (
    exchange_vehicle_inventory,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)


def make_state(*, mounted_age=5):
    return SimulationTyreLifecycleState(
        mounted=StrategyTyreSet(
            set_id="M01",
            compound=TyreDegradationCompound.MEDIUM,
            age_laps=mounted_age,
            available=False,
        ),
        inventory=StrategyTyreInventory(
            sets=(
                StrategyTyreSet(
                    set_id="H01",
                    compound=TyreDegradationCompound.HARD,
                    age_laps=0,
                ),
                StrategyTyreSet(
                    set_id="S01",
                    compound=TyreDegradationCompound.SOFT,
                    age_laps=3,
                ),
            )
        ),
    )


def make_engine(*, remounting=True, maximum_age=40):
    return SimulationTyreLifecycleEngine(
        SimulationTyreLifecyclePolicy(
            allow_remounting=remounting,
            maximum_remount_age_laps=maximum_age,
        )
    )


def test_initial_inventory_conservation():
    state = make_state()

    assert state.total_known_sets == 3
    assert len(state.available_sets) == 2


def test_only_mounted_tyre_ages():
    state = make_state()

    after = make_engine().advance(
        state,
        completed_laps=4,
    )

    assert after.mounted.age_laps == 9
    assert after.inventory == state.inventory


def test_zero_lap_advance():
    state = make_state()

    assert (
        make_engine().advance(
            state,
            completed_laps=0,
        )
        == state
    )


@pytest.mark.parametrize(
    "laps",
    [-1, True, 0.5],
)
def test_invalid_lap_advance(laps):
    with pytest.raises(ValueError):
        make_engine().advance(
            make_state(),
            completed_laps=laps,
        )


def test_fresh_tyre_exchange():
    result = make_engine().exchange(
        make_state(),
        "H01",
    )

    assert result.mounted_tyre.set_id == "H01"
    assert result.mounted_tyre.age_laps == 0
    assert not result.mounted_tyre.available

    assert result.removed_tyre.set_id == "M01"
    assert result.removed_tyre.age_laps == 5
    assert result.removed_tyre.available


def test_removed_tyre_unavailable_without_remounting():
    result = make_engine(remounting=False).exchange(
        make_state(),
        "H01",
    )

    assert not result.removed_tyre.available


def test_remounting_preserves_accumulated_age():
    engine = make_engine()

    first = engine.exchange(
        make_state(),
        "H01",
    )

    progressed = engine.advance(
        first.after,
        completed_laps=4,
    )

    second = engine.exchange(
        progressed,
        "M01",
    )

    assert second.mounted_tyre.set_id == "M01"
    assert second.mounted_tyre.age_laps == 5
    assert second.removed_tyre.set_id == "H01"
    assert second.removed_tyre.age_laps == 4
    assert second.used_replacement


def test_multiple_remounts_preserve_wear():
    engine = make_engine()

    state = make_state()

    state = engine.exchange(
        state,
        "H01",
    ).after

    state = engine.advance(
        state,
        completed_laps=4,
    )

    state = engine.exchange(
        state,
        "M01",
    ).after

    state = engine.advance(
        state,
        completed_laps=3,
    )

    state = engine.exchange(
        state,
        "H01",
    ).after

    assert state.mounted.age_laps == 4
    assert state.inventory.set_for("M01").age_laps == 8
    assert state.total_known_sets == 3


def test_inventory_count_conserved_after_exchange():
    state = make_state()

    result = make_engine().exchange(
        state,
        "H01",
    )

    assert result.before.total_known_sets == result.after.total_known_sets


def test_used_replacement_preserves_age():
    result = make_engine().exchange(
        make_state(),
        "S01",
    )

    assert result.mounted_tyre.age_laps == 3
    assert result.used_replacement


def test_initial_used_replacement_permitted_without_remounting():
    result = make_engine(remounting=False).exchange(
        make_state(),
        "S01",
    )

    assert result.mounted_tyre.age_laps == 3
    assert result.used_replacement
    assert not result.removed_tyre.available


def test_over_age_removed_tyre_is_unavailable():
    result = make_engine(maximum_age=4).exchange(
        make_state(mounted_age=5),
        "H01",
    )

    assert not result.removed_tyre.available


def test_age_limit_is_exclusive():
    result = make_engine(maximum_age=5).exchange(
        make_state(mounted_age=5),
        "H01",
    )

    assert not result.removed_tyre.available


def test_initial_available_used_set_is_not_a_remount():
    result = make_engine(maximum_age=2).exchange(
        make_state(),
        "S01",
    )

    assert result.mounted_tyre.age_laps == 3
    assert not result.removed_tyre.available


def test_mounted_tyre_cannot_replace_itself():
    with pytest.raises(ValueError):
        make_engine().exchange(
            make_state(),
            "M01",
        )


def test_unknown_replacement_rejected():
    with pytest.raises(ValueError):
        make_engine().exchange(
            make_state(),
            "UNKNOWN",
        )


def test_unavailable_replacement_rejected():
    state = make_state()

    inventory = replace(
        state.inventory,
        sets=tuple(
            replace(tyre, available=False) if tyre.set_id == "H01" else tyre
            for tyre in state.inventory.sets
        ),
    )

    state = replace(
        state,
        inventory=inventory,
    )

    with pytest.raises(ValueError):
        make_engine().exchange(
            state,
            "H01",
        )


def test_mounted_record_synchronized_after_progression():
    engine = make_engine()

    exchanged = engine.exchange(
        make_state(),
        "H01",
    )

    state = engine.advance(
        exchanged.after,
        completed_laps=7,
    )

    assert state.inventory.set_for("H01") == state.mounted
    assert state.mounted.age_laps == 7


def test_off_car_tyres_do_not_age():
    engine = make_engine()

    exchanged = engine.exchange(
        make_state(),
        "H01",
    )

    progressed = engine.advance(
        exchanged.after,
        completed_laps=7,
    )

    assert progressed.inventory.set_for("M01").age_laps == 5


def test_exchange_does_not_mutate_original_state():
    state = make_state()
    before = state.fingerprint()

    make_engine().exchange(
        state,
        "H01",
    )

    assert state.fingerprint() == before


def test_exchange_replay_rejects_tampering():
    result = make_engine().exchange(
        make_state(),
        "H01",
    )

    with pytest.raises(ValueError):
        replace(
            result,
            after=result.before,
        )


def test_exchange_reproducibility():
    state = make_state()
    engine = make_engine()

    first = engine.exchange(
        state,
        "H01",
    )

    second = engine.exchange(
        state,
        "H01",
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


@pytest.mark.parametrize(
    "age",
    [-1, True, 0.5],
)
def test_invalid_remount_age_policy(age):
    with pytest.raises(ValueError):
        SimulationTyreLifecyclePolicy(
            maximum_remount_age_laps=age,
        )


def test_invalid_remounting_flag():
    with pytest.raises(ValueError):
        SimulationTyreLifecyclePolicy(
            allow_remounting=1,
        )


def test_policy_fingerprint_distinguishes_remounting():
    enabled = SimulationTyreLifecyclePolicy(
        allow_remounting=True,
    )

    disabled = SimulationTyreLifecyclePolicy(
        allow_remounting=False,
    )

    assert enabled.fingerprint() != disabled.fingerprint()


def test_exchange_deployment_boundary():
    result = make_engine().exchange(
        make_state(),
        "H01",
    )

    assert not result.deployment_authorized

    assert result.payload()["deployment_authorized"] is False


def test_removed_set_cannot_be_remounted_when_disabled():
    engine = make_engine(remounting=False)

    first = engine.exchange(
        make_state(),
        "H01",
    )

    with pytest.raises(ValueError):
        engine.exchange(
            first.after,
            "M01",
        )


def test_removed_set_at_age_limit_cannot_be_remounted():
    engine = make_engine(maximum_age=5)

    first = engine.exchange(
        make_state(mounted_age=5),
        "H01",
    )

    with pytest.raises(ValueError):
        engine.exchange(
            first.after,
            "M01",
        )


def test_removed_set_below_age_limit_can_be_remounted():
    engine = make_engine(maximum_age=6)

    first = engine.exchange(
        make_state(mounted_age=5),
        "H01",
    )

    second = engine.exchange(
        first.after,
        "M01",
    )

    assert second.mounted_tyre.age_laps == 5


@pytest.mark.parametrize(
    "remounting",
    [False, True],
)
@pytest.mark.parametrize(
    "replacement_id",
    ["H01", "S01"],
)
def test_lifecycle_matches_vehicle_inventory(
    remounting,
    replacement_id,
):
    state = make_state()

    engine = make_engine(
        remounting=remounting,
    )

    result = engine.exchange(
        state,
        replacement_id,
    )

    mounted, inventory = exchange_vehicle_inventory(
        state.inventory,
        state.mounted,
        replacement_id,
        engine.policy.inventory_policy(),
    )

    assert result.after.mounted == mounted
    assert result.after.inventory == inventory


def test_policy_records_authoritative_age_semantics():
    policy = SimulationTyreLifecyclePolicy(
        allow_remounting=True,
    )

    payload = policy.payload()

    assert payload["age_limit_inclusive"] is False

    assert payload["initial_available_used_sets_permitted"] is True


def test_inconsistent_mounted_record_rejected():
    engine = make_engine()

    exchanged = engine.exchange(
        make_state(),
        "H01",
    )

    with pytest.raises(ValueError):
        replace(
            exchanged.after,
            mounted=replace(
                exchanged.after.mounted,
                age_laps=2,
            ),
        )


def test_available_mounted_tyre_rejected():
    state = make_state()

    with pytest.raises(ValueError):
        replace(
            state,
            mounted=replace(
                state.mounted,
                available=True,
            ),
        )
