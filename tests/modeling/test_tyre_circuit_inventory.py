import pytest

from f1_rsai.modeling.tyre_circuit_inventory import (
    normalize_circuit_name,
    resolve_circuit_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


def resolve(
    circuit_id=None,
    circuit_name=None,
    season=2024,
    round_number=4,
):
    return resolve_circuit_identifier(
        circuit_id=circuit_id,
        circuit_name=circuit_name,
        season=season,
        round_number=round_number,
    )


def test_canonical_identifier_preserved():
    assert (
        resolve(
            circuit_id="suzuka",
            circuit_name="Suzuka Circuit",
        )
        == "suzuka"
    )


def test_canonical_identifier_has_priority():
    assert (
        resolve(
            circuit_id="provider_identifier",
            circuit_name="Different Name",
        )
        == "provider_identifier"
    )


def test_identifier_whitespace_normalized():
    assert (
        resolve(
            circuit_id="  suzuka  ",
        )
        == "suzuka"
    )


def test_missing_identifier_uses_canonical_name():
    assert (
        resolve(
            circuit_name="Suzuka Circuit",
        )
        == "canonical_name:suzuka_circuit"
    )


def test_blank_identifier_uses_canonical_name():
    assert (
        resolve(
            circuit_id=" ",
            circuit_name="Suzuka Circuit",
        )
        == "canonical_name:suzuka_circuit"
    )


@pytest.mark.parametrize(
    "name",
    [
        "Suzuka Circuit",
        "SUZUKA CIRCUIT",
        "  Suzuka Circuit  ",
        "Suzuka-Circuit",
        "Suzuka   Circuit",
        "Suzuka_Circuit",
    ],
)
def test_name_normalization(name):
    assert normalize_circuit_name(name) == "suzuka_circuit"


def test_unicode_normalization():
    assert normalize_circuit_name("Ｓｕｚｕｋａ Circuit") == "suzuka_circuit"


def test_missing_metadata_is_explicit():
    assert resolve() == "unresolved_race:2024:4"


def test_blank_metadata_is_explicit():
    assert (
        resolve(
            circuit_id=" ",
            circuit_name=" ",
        )
        == "unresolved_race:2024:4"
    )


def test_unusable_name_is_explicit():
    assert (
        resolve(
            circuit_name="---",
        )
        == "unresolved_race:2024:4"
    )


def test_unresolved_races_are_not_grouped():
    assert resolve(
        round_number=4,
    ) != resolve(
        round_number=5,
    )


def test_unresolved_seasons_are_not_grouped():
    assert resolve(
        season=2023,
    ) != resolve(
        season=2024,
    )


def test_same_named_circuit_across_seasons():
    first = resolve(
        circuit_name="Suzuka Circuit",
        season=2023,
        round_number=16,
    )

    second = resolve(
        circuit_name="Suzuka Circuit",
        season=2024,
        round_number=4,
    )

    assert first == second


def test_different_circuit_names_remain_distinct():
    assert resolve(
        circuit_name="Suzuka Circuit",
    ) != resolve(
        circuit_name="Silverstone Circuit",
    )


@pytest.mark.parametrize(
    "identifier",
    [
        "canonical_name:suzuka",
        "unresolved_race:2024:4",
    ],
)
def test_reserved_identifier_namespace(identifier):
    with pytest.raises(
        TyreDegradationError,
        match="reserved namespace",
    ):
        resolve(circuit_id=identifier)


@pytest.mark.parametrize(
    "name",
    ["", " ", "---", "___"],
)
def test_invalid_circuit_name_normalization(name):
    with pytest.raises(TyreDegradationError):
        normalize_circuit_name(name)


def test_non_string_circuit_name_rejected():
    with pytest.raises(TyreDegradationError):
        normalize_circuit_name(None)


def test_deterministic_resolution():
    first = resolve(
        circuit_name="Suzuka Circuit",
    )

    second = resolve(
        circuit_name="Suzuka Circuit",
    )

    assert first == second
