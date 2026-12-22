from dataclasses import FrozenInstanceError, replace

import pytest

from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    WET_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationConfig,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    TyreDegradationPrediction,
    TyreStintIdentity,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)


def test_stint_identity():
    identity = TyreStintIdentity(
        season=2024,
        round_number=4,
        driver_id="VER",
        stint_number=2,
    )

    assert identity.race_key == (2024, 4)
    assert identity.stint_key == (2024, 4, "VER", 2)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("season", 1949),
        ("season", True),
        ("round_number", 0),
        ("round_number", 1.5),
        ("stint_number", 0),
        ("driver_id", ""),
        ("driver_id", " "),
        ("driver_id", " VER "),
        ("driver_id", None),
    ],
)
def test_invalid_stint_identity(field, value):
    values = {
        "season": 2024,
        "round_number": 4,
        "driver_id": "VER",
        "stint_number": 1,
    }

    values[field] = value

    with pytest.raises(TyreDegradationError):
        TyreStintIdentity(**values)


def test_default_configuration():
    config = TyreDegradationConfig()

    assert config.model_kind == TyreDegradationModelKind.LINEAR
    assert config.minimum_stint_laps == 5
    assert config.allow_extrapolation is False
    assert config.eligible_compounds == DRY_TYRE_COMPOUNDS


def test_wet_compound_configuration():
    config = TyreDegradationConfig(include_wet_compounds=True)

    assert config.eligible_compounds == (DRY_TYRE_COMPOUNDS | WET_TYRE_COMPOUNDS)

    assert TyreDegradationCompound.UNKNOWN not in config.eligible_compounds


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_kind", "unsupported"),
        ("minimum_stint_laps", 1),
        ("minimum_stint_laps", True),
        ("minimum_training_stints", 0),
        ("minimum_training_races", 0),
        ("minimum_training_races", 6),
        ("maximum_prediction_age_laps", 0),
        ("maximum_prediction_age_laps", float("inf")),
        ("maximum_degradation_seconds", 0),
        ("maximum_degradation_seconds", float("nan")),
        ("random_state", -1),
        ("random_state", 2**32),
        ("allow_extrapolation", 1),
        ("include_wet_compounds", "yes"),
        ("race_balanced_weights", None),
    ],
)
def test_invalid_configuration(field, value):
    with pytest.raises(TyreDegradationError):
        TyreDegradationConfig(**{field: value})


def test_configuration_fingerprint_deterministic():
    first = TyreDegradationConfig()
    second = TyreDegradationConfig()

    assert first.fingerprint == second.fingerprint
    assert len(first.fingerprint) == 64


def test_configuration_fingerprint_changes():
    first = TyreDegradationConfig()

    second = replace(
        first,
        minimum_stint_laps=6,
    )

    assert first.fingerprint != second.fingerprint


def test_configuration_is_immutable():
    config = TyreDegradationConfig()

    with pytest.raises(FrozenInstanceError):
        config.minimum_stint_laps = 10


def test_curve_fingerprint():
    first = TyreDegradationCurve(
        kind=TyreDegradationModelKind.LINEAR,
        linear_rate_seconds_per_lap=0.05,
    )

    second = replace(
        first,
        linear_rate_seconds_per_lap=0.06,
    )

    assert len(first.fingerprint) == 64
    assert first.fingerprint != second.fingerprint


@pytest.mark.parametrize(
    "value",
    [
        -0.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.05",
    ],
)
def test_invalid_curve_coefficient(value):
    with pytest.raises(TyreDegradationError):
        TyreDegradationCurve(
            kind=TyreDegradationModelKind.LINEAR,
            linear_rate_seconds_per_lap=value,
        )


@pytest.mark.parametrize(
    "parameters",
    [
        {
            "kind": TyreDegradationModelKind.LINEAR,
            "quadratic_rate_seconds_per_lap_squared": 0.01,
        },
        {
            "kind": TyreDegradationModelKind.LINEAR,
            "exponential_scale_seconds": 0.01,
        },
        {
            "kind": TyreDegradationModelKind.LINEAR,
            "cliff_age_laps": 20,
        },
        {
            "kind": TyreDegradationModelKind.PIECEWISE,
        },
        {
            "kind": TyreDegradationModelKind.PIECEWISE,
            "cliff_age_laps": -1,
        },
        {
            "kind": TyreDegradationModelKind.EXPONENTIAL,
            "linear_rate_seconds_per_lap": 0.05,
        },
    ],
)
def test_incompatible_curve_parameters(parameters):
    with pytest.raises(TyreDegradationError):
        TyreDegradationCurve(**parameters)


def test_prediction_contract():
    prediction = TyreDegradationPrediction(
        tyre_age_laps=20,
        reference_age_laps=5,
        degradation_seconds=0.75,
        marginal_rate_seconds_per_lap=0.05,
        extrapolated=False,
        curve_fingerprint="1" * 64,
    )

    assert prediction.degradation_seconds == 0.75


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tyre_age_laps", 4),
        ("reference_age_laps", -1),
        ("degradation_seconds", -1),
        ("degradation_seconds", float("inf")),
        ("marginal_rate_seconds_per_lap", -1),
        ("extrapolated", 1),
        ("curve_fingerprint", "invalid"),
    ],
)
def test_invalid_prediction_contract(field, value):
    values = {
        "tyre_age_laps": 20,
        "reference_age_laps": 5,
        "degradation_seconds": 0.75,
        "marginal_rate_seconds_per_lap": 0.05,
        "extrapolated": False,
        "curve_fingerprint": "1" * 64,
    }

    values[field] = value

    with pytest.raises(TyreDegradationError):
        TyreDegradationPrediction(**values)


def test_nonzero_reference_degradation_rejected():
    with pytest.raises(TyreDegradationError):
        TyreDegradationPrediction(
            tyre_age_laps=5,
            reference_age_laps=5,
            degradation_seconds=0.1,
            marginal_rate_seconds_per_lap=0.05,
            extrapolated=False,
            curve_fingerprint="1" * 64,
        )


@pytest.mark.parametrize(
    "digest",
    [
        "",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
        None,
    ],
)
def test_invalid_digest(digest):
    with pytest.raises(TyreDegradationError):
        validate_digest("digest", digest)


def test_fingerprint_independent_of_key_order():
    assert degradation_fingerprint({"a": 1, "b": 2}) == degradation_fingerprint({"b": 2, "a": 1})


def test_numeric_bounds():
    validate_finite_number(
        "value",
        5.0,
        minimum=0.0,
        maximum=10.0,
    )

    with pytest.raises(TyreDegradationError):
        validate_finite_number(
            "value",
            11.0,
            maximum=10.0,
        )
