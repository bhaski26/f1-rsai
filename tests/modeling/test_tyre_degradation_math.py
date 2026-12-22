import itertools
import math
from dataclasses import replace

import pytest

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationConfig,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_degradation_math import (
    degradation_at_age,
    marginal_degradation_rate,
    predict_degradation,
    relative_degradation,
)


@pytest.fixture
def linear():
    return TyreDegradationCurve(
        kind=TyreDegradationModelKind.LINEAR,
        linear_rate_seconds_per_lap=0.05,
    )


@pytest.fixture
def quadratic():
    return TyreDegradationCurve(
        kind=TyreDegradationModelKind.QUADRATIC,
        linear_rate_seconds_per_lap=0.04,
        quadratic_rate_seconds_per_lap_squared=0.002,
    )


@pytest.fixture
def exponential():
    return TyreDegradationCurve(
        kind=TyreDegradationModelKind.EXPONENTIAL,
        exponential_scale_seconds=0.2,
        exponential_growth_per_lap=0.08,
    )


@pytest.fixture
def piecewise():
    return TyreDegradationCurve(
        kind=TyreDegradationModelKind.PIECEWISE,
        linear_rate_seconds_per_lap=0.04,
        cliff_age_laps=20,
        cliff_rate_seconds_per_lap=0.2,
    )


@pytest.mark.parametrize(
    ("age", "expected"),
    [
        (0, 0.0),
        (1, 0.05),
        (10, 0.5),
        (20, 1.0),
        (40, 2.0),
    ],
)
def test_linear_degradation(linear, age, expected):
    assert degradation_at_age(linear, age) == pytest.approx(expected)


def test_linear_marginal_rate(linear):
    assert marginal_degradation_rate(linear, 20) == pytest.approx(0.05)


def test_quadratic_degradation(quadratic):
    assert degradation_at_age(quadratic, 20) == pytest.approx(1.6)


def test_quadratic_marginal_rate(quadratic):
    assert marginal_degradation_rate(quadratic, 20) == pytest.approx(0.12)


def test_exponential_degradation(exponential):
    expected = 0.2 * math.expm1(1.6)

    assert degradation_at_age(exponential, 20) == pytest.approx(expected)


def test_exponential_marginal_rate(exponential):
    expected = 0.2 * 0.08 * math.exp(1.6)

    assert marginal_degradation_rate(exponential, 20) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("age", "expected"),
    [
        (0, 0.0),
        (10, 0.4),
        (20, 0.8),
        (25, 2.0),
        (30, 3.2),
    ],
)
def test_piecewise_degradation(piecewise, age, expected):
    assert degradation_at_age(piecewise, age) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("age", "expected"),
    [
        (10, 0.04),
        (19.99, 0.04),
        (20, 0.24),
        (25, 0.24),
    ],
)
def test_piecewise_marginal_rate(piecewise, age, expected):
    assert marginal_degradation_rate(piecewise, age) == pytest.approx(expected)


def test_piecewise_continuity(piecewise):
    left = degradation_at_age(piecewise, 20 - 1e-8)

    right = degradation_at_age(piecewise, 20 + 1e-8)

    assert abs(right - left) < 1e-7


@pytest.mark.parametrize(
    "fixture_name",
    [
        "linear",
        "quadratic",
        "exponential",
        "piecewise",
    ],
)
def test_monotonic_degradation(request, fixture_name):
    curve = request.getfixturevalue(fixture_name)

    values = [degradation_at_age(curve, age) for age in range(51)]

    assert all(current <= following for current, following in itertools.pairwise(values))


@pytest.mark.parametrize(
    "fixture_name",
    [
        "linear",
        "quadratic",
        "exponential",
        "piecewise",
    ],
)
def test_relative_degradation_identity(request, fixture_name):
    curve = request.getfixturevalue(fixture_name)

    expected = degradation_at_age(curve, 25) - degradation_at_age(curve, 5)

    assert relative_degradation(
        curve,
        25,
        reference_age_laps=5,
    ) == pytest.approx(expected)


def test_used_tyre_nonlinear_reference(quadratic):
    relative = relative_degradation(
        quadratic,
        20,
        reference_age_laps=10,
    )

    assert relative == pytest.approx(1.0)

    assert relative != pytest.approx(degradation_at_age(quadratic, 10))


def test_reference_age_zero_degradation(exponential):
    assert (
        relative_degradation(
            exponential,
            20,
            reference_age_laps=20,
        )
        == 0.0
    )


@pytest.mark.parametrize(
    "age",
    [
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "20",
    ],
)
def test_invalid_age(linear, age):
    with pytest.raises(TyreDegradationError):
        degradation_at_age(linear, age)

    with pytest.raises(TyreDegradationError):
        marginal_degradation_rate(linear, age)


def test_reference_age_after_prediction(linear):
    with pytest.raises(
        TyreDegradationError,
        match="precedes reference",
    ):
        relative_degradation(
            linear,
            5,
            reference_age_laps=10,
        )


def test_exponential_overflow(exponential):
    with pytest.raises(TyreDegradationError):
        degradation_at_age(
            exponential,
            100000,
        )


def test_quadratic_overflow(quadratic):
    with pytest.raises(TyreDegradationError):
        degradation_at_age(
            quadratic,
            1e200,
        )


def test_zero_exponential_scale():
    curve = TyreDegradationCurve(
        kind=TyreDegradationModelKind.EXPONENTIAL,
        exponential_scale_seconds=0,
        exponential_growth_per_lap=1,
    )

    assert degradation_at_age(curve, 100000) == 0.0

    assert marginal_degradation_rate(curve, 100000) == 0.0


def test_prediction_within_observed_domain(linear):
    result = predict_degradation(
        linear,
        TyreDegradationConfig(),
        20,
        reference_age_laps=5,
        observed_minimum_age_laps=1,
        observed_maximum_age_laps=30,
    )

    assert result.degradation_seconds == pytest.approx(0.75)
    assert result.extrapolated is False
    assert result.curve_fingerprint == linear.fingerprint


def test_prediction_extrapolation_rejected(linear):
    with pytest.raises(
        TyreDegradationError,
        match="extrapolation is disabled",
    ):
        predict_degradation(
            linear,
            TyreDegradationConfig(),
            35,
            reference_age_laps=5,
            observed_minimum_age_laps=1,
            observed_maximum_age_laps=30,
        )


def test_prediction_extrapolation_explicitly_allowed(linear):
    config = TyreDegradationConfig(allow_extrapolation=True)

    result = predict_degradation(
        linear,
        config,
        35,
        reference_age_laps=5,
        observed_minimum_age_laps=1,
        observed_maximum_age_laps=30,
    )

    assert result.extrapolated is True
    assert result.degradation_seconds == pytest.approx(1.5)


def test_reference_age_extrapolation_rejected(linear):
    with pytest.raises(
        TyreDegradationError,
        match="extrapolation is disabled",
    ):
        predict_degradation(
            linear,
            TyreDegradationConfig(),
            20,
            reference_age_laps=0,
            observed_minimum_age_laps=5,
            observed_maximum_age_laps=30,
        )


def test_absolute_prediction_age_limit(linear):
    config = TyreDegradationConfig(allow_extrapolation=True)

    with pytest.raises(
        TyreDegradationError,
        match="tyre age limit",
    ):
        predict_degradation(
            linear,
            config,
            81,
            reference_age_laps=5,
            observed_minimum_age_laps=1,
            observed_maximum_age_laps=30,
        )


def test_degradation_limit(linear):
    config = TyreDegradationConfig(maximum_degradation_seconds=0.5)

    with pytest.raises(
        TyreDegradationError,
        match="configured limit",
    ):
        predict_degradation(
            linear,
            config,
            20,
            reference_age_laps=5,
            observed_minimum_age_laps=1,
            observed_maximum_age_laps=30,
        )


def test_invalid_observed_domain(linear):
    with pytest.raises(
        TyreDegradationError,
        match="Invalid observed",
    ):
        predict_degradation(
            linear,
            TyreDegradationConfig(),
            20,
            reference_age_laps=5,
            observed_minimum_age_laps=30,
            observed_maximum_age_laps=1,
        )


def test_configuration_curve_mismatch(linear):
    config = replace(
        TyreDegradationConfig(),
        model_kind=TyreDegradationModelKind.QUADRATIC,
    )

    with pytest.raises(
        TyreDegradationError,
        match="model kinds do not match",
    ):
        predict_degradation(
            linear,
            config,
            20,
            reference_age_laps=5,
            observed_minimum_age_laps=1,
            observed_maximum_age_laps=30,
        )


@pytest.mark.parametrize(
    "fixture_name",
    [
        "linear",
        "quadratic",
        "exponential",
        "piecewise",
    ],
)
def test_analytical_derivative(request, fixture_name):
    curve = request.getfixturevalue(fixture_name)

    age = 25.0
    step = 1e-5

    numerical = (degradation_at_age(curve, age + step) - degradation_at_age(curve, age - step)) / (
        2 * step
    )

    analytical = marginal_degradation_rate(
        curve,
        age,
    )

    assert analytical == pytest.approx(
        numerical,
        rel=1e-6,
        abs=1e-8,
    )
