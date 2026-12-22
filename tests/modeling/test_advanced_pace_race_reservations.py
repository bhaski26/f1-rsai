import pytest

from f1_rsai.modeling.advanced_pace_artifact_contract import (
    AdvancedPaceArtifactConflict,
    AdvancedPaceArtifactError,
)
from f1_rsai.modeling.advanced_pace_race_reservations import (
    AdvancedPaceRaceReservationStore,
)


@pytest.fixture
def store(tmp_path):
    return AdvancedPaceRaceReservationStore(tmp_path / "registry.sqlite3")


def test_empty_registry(store):
    assert store.reservations() == ()


def test_reservation_inventory(store):
    reserved = store.reserve(
        (
            (2024, 22),
            (2024, 20),
            (2024, 21),
        ),
        protocol_fingerprint="1" * 64,
    )

    assert tuple(item.race_key for item in reserved) == (
        (2024, 20),
        (2024, 21),
        (2024, 22),
    )

    assert store.reservations() == reserved


def test_exact_reuse_rejected(store):
    keys = (
        (2024, 20),
        (2024, 21),
    )

    store.reserve(
        keys,
        protocol_fingerprint="1" * 64,
    )

    with pytest.raises(AdvancedPaceArtifactConflict):
        store.reserve(
            keys,
            protocol_fingerprint="2" * 64,
        )


def test_overlapping_inventory_rejected(store):
    store.reserve(
        (
            (2024, 20),
            (2024, 21),
        ),
        protocol_fingerprint="1" * 64,
    )

    with pytest.raises(AdvancedPaceArtifactConflict):
        store.reserve(
            (
                (2024, 21),
                (2024, 22),
            ),
            protocol_fingerprint="2" * 64,
        )


def test_atomic_rollback(store):
    original = store.reserve(
        ((2024, 22),),
        protocol_fingerprint="1" * 64,
    )

    with pytest.raises(AdvancedPaceArtifactConflict):
        store.reserve(
            (
                (2024, 21),
                (2024, 22),
                (2024, 23),
            ),
            protocol_fingerprint="2" * 64,
        )

    assert store.reservations() == original


def test_disjoint_inventory_allowed(store):
    store.reserve(
        ((2024, 20),),
        protocol_fingerprint="1" * 64,
    )

    store.reserve(
        ((2024, 21),),
        protocol_fingerprint="2" * 64,
    )

    assert len(store.reservations()) == 2


def test_same_round_different_season(store):
    store.reserve(
        ((2023, 4),),
        protocol_fingerprint="1" * 64,
    )

    store.reserve(
        ((2024, 4),),
        protocol_fingerprint="2" * 64,
    )

    assert len(store.reservations()) == 2


def test_persistent_reservations(store):
    expected = store.reserve(
        ((2024, 4),),
        protocol_fingerprint="1" * 64,
    )

    reopened = AdvancedPaceRaceReservationStore(store.path)

    assert reopened.reservations() == expected


@pytest.mark.parametrize(
    "keys",
    [
        (),
        ((2024, 4), (2024, 4)),
        ((1949, 4),),
        ((2024, 0),),
        ((2024, -1),),
        ((True, 4),),
        ((2024, True),),
    ],
)
def test_invalid_race_inventory(
    store,
    keys,
):
    with pytest.raises(AdvancedPaceArtifactError):
        store.reserve(
            keys,
            protocol_fingerprint="1" * 64,
        )

    assert store.reservations() == ()


def test_invalid_protocol_fingerprint(store):
    with pytest.raises(AdvancedPaceArtifactError):
        store.reserve(
            ((2024, 4),),
            protocol_fingerprint="invalid",
        )

    assert store.reservations() == ()
