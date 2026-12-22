"""Regression tests for shared tyre provenance safeguards."""

import pytest

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_provenance_guards import (
    circuit_effect_eligible,
    require_matching_reference_age,
    require_matching_training_dataset,
)


def test_matching_reference_age():
    require_matching_reference_age(5.0, 5.0)


@pytest.mark.parametrize(
    "baseline,scenario",
    [
        (5.0, 6.0),
        (1.0, 2.0),
        (0.0, 0.0),
        (float("nan"), 5.0),
        (5.0, float("inf")),
    ],
)
def test_invalid_reference_age(baseline, scenario):
    with pytest.raises(TyreDegradationError):
        require_matching_reference_age(
            baseline,
            scenario,
        )


def test_matching_training_dataset():
    require_matching_training_dataset(
        "a" * 64,
        "a" * 64,
    )


@pytest.mark.parametrize(
    "expected,actual",
    [
        ("a" * 64, "b" * 64),
        ("invalid", "invalid"),
        ("a" * 63, "a" * 63),
        ("A" * 64, "A" * 64),
    ],
)
def test_invalid_training_provenance(expected, actual):
    with pytest.raises(TyreDegradationError):
        require_matching_training_dataset(
            expected,
            actual,
        )


@pytest.mark.parametrize(
    "circuit_id",
    [
        "circuit_a",
        "monza",
        "canonical_name:silverstone",
    ],
)
def test_resolved_circuit_eligible(circuit_id):
    assert circuit_effect_eligible(circuit_id) is True


@pytest.mark.parametrize(
    "circuit_id",
    [
        "unresolved_race:2024:4",
        "unresolved_race:2025:1",
        "UNRESOLVED_RACE:2024:4",
        " unresolved_race:2024:4 ",
    ],
)
def test_unresolved_circuit_ineligible(circuit_id):
    assert circuit_effect_eligible(circuit_id) is False


@pytest.mark.parametrize(
    "circuit_id",
    [
        "",
        " ",
        None,
        123,
    ],
)
def test_invalid_circuit_identifier(circuit_id):
    with pytest.raises(TyreDegradationError):
        circuit_effect_eligible(circuit_id)
