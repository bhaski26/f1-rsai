from dataclasses import replace

import pytest

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_life_contract import (
    TyreLifeConfig,
    TyreLifeLimitReason,
    TyreLifeStatus,
)
from f1_rsai.modeling.tyre_life_estimator import (
    TyreLifeEstimator,
)


def linear_curve(rate=0.1):
    return TyreDegradationCurve(
        kind=TyreDegradationModelKind.LINEAR,
        linear_rate_seconds_per_lap=rate,
    )


def estimate(
    curve=None,
    *,
    configuration=None,
    current_age=10,
    reference_age=5,
    minimum_age=3,
    maximum_age=50,
):
    return TyreLifeEstimator(configuration).estimate(
        curve or linear_curve(),
        current_age_laps=current_age,
        reference_age_laps=reference_age,
        observed_minimum_age_laps=minimum_age,
        observed_maximum_age_laps=maximum_age,
    )


def test_exact_linear_threshold_crossing():
    result = estimate()

    assert result.status == TyreLifeStatus.THRESHOLD_PREDICTED
    assert result.first_threshold_crossing_laps == 20
    assert result.remaining_competitive_laps == 19

    assert result.limiting_reasons == (TyreLifeLimitReason.ADDITIONAL_DEGRADATION,)

    assert len(result.forecast) == 21
    assert not result.is_lower_bound


def test_current_forecast_point():
    result = estimate()

    current = result.forecast[0]

    assert current.additional_laps == 0
    assert current.tyre_age_laps == 10
    assert current.additional_degradation_seconds == 0.0

    assert current.total_degradation_seconds == pytest.approx(0.5)

    assert current.marginal_rate_seconds_per_lap == pytest.approx(0.1)


def test_forecast_stops_at_first_crossing():
    result = estimate()

    assert all(not point.threshold_reached for point in result.forecast[:-1])

    assert result.forecast[-1].threshold_reached


def test_total_budget_limits_remaining_life():
    result = estimate(
        current_age=35,
        reference_age=5,
    )

    assert result.first_threshold_crossing_laps == 10
    assert result.remaining_competitive_laps == 9

    assert result.limiting_reasons == (TyreLifeLimitReason.TOTAL_DEGRADATION,)


def test_current_total_budget_exhausted():
    result = estimate(
        current_age=45,
        reference_age=5,
    )

    assert result.status == TyreLifeStatus.THRESHOLD_REACHED
    assert result.remaining_competitive_laps == 0
    assert result.first_threshold_crossing_laps == 0
    assert len(result.forecast) == 1


def test_current_marginal_rate_exhausted():
    result = estimate(
        linear_curve(0.4),
    )

    assert result.status == TyreLifeStatus.THRESHOLD_REACHED

    assert result.limiting_reasons == (TyreLifeLimitReason.MARGINAL_DEGRADATION,)


def test_multiple_thresholds_reconcile():
    configuration = TyreLifeConfig(
        maximum_additional_degradation_seconds=1.0,
        maximum_total_degradation_seconds=1.5,
    )

    result = estimate(
        configuration=configuration,
    )

    assert result.first_threshold_crossing_laps == 10

    assert result.limiting_reasons == (
        TyreLifeLimitReason.ADDITIONAL_DEGRADATION,
        TyreLifeLimitReason.TOTAL_DEGRADATION,
    )


def test_zero_rate_is_horizon_censored():
    result = estimate(
        linear_curve(0.0),
    )

    assert result.status == TyreLifeStatus.HORIZON_CENSORED
    assert result.remaining_competitive_laps == 30
    assert result.first_threshold_crossing_laps is None
    assert result.is_lower_bound


def test_observed_domain_limits_forecast():
    result = estimate(
        maximum_age=15,
    )

    assert result.status == TyreLifeStatus.HORIZON_CENSORED
    assert result.remaining_competitive_laps == 5

    assert result.limiting_reasons == (TyreLifeLimitReason.OBSERVED_AGE_LIMIT,)

    assert not result.extrapolated


def test_current_age_at_observed_limit():
    result = estimate(
        maximum_age=10,
    )

    assert result.status == TyreLifeStatus.HORIZON_CENSORED
    assert result.remaining_competitive_laps == 0
    assert result.is_lower_bound
    assert len(result.forecast) == 1


def test_current_age_outside_observed_domain():
    result = estimate(
        maximum_age=9,
    )

    assert result.status == TyreLifeStatus.INSUFFICIENT_DOMAIN
    assert result.forecast == ()
    assert result.first_threshold_crossing_laps is None
    assert not result.is_lower_bound


def test_reference_age_outside_observed_domain():
    result = estimate(
        reference_age=2,
    )

    assert result.status == TyreLifeStatus.INSUFFICIENT_DOMAIN


def test_extrapolation_explicitly_enabled():
    result = estimate(
        configuration=TyreLifeConfig(
            allow_extrapolation=True,
        ),
        maximum_age=15,
    )

    assert result.first_threshold_crossing_laps == 20
    assert result.extrapolated

    assert not result.forecast[0].extrapolated
    assert result.forecast[-1].extrapolated


def test_extrapolated_reference_marked():
    result = estimate(
        configuration=TyreLifeConfig(
            allow_extrapolation=True,
        ),
        reference_age=2,
    )

    assert all(point.extrapolated for point in result.forecast)


def test_maximum_age_limits_forecast():
    result = estimate(
        linear_curve(0.0),
        configuration=TyreLifeConfig(
            maximum_forecast_laps=10,
            maximum_tyre_age_laps=15,
            allow_extrapolation=True,
        ),
    )

    assert result.remaining_competitive_laps == 5

    assert result.limiting_reasons == (TyreLifeLimitReason.MAXIMUM_TYRE_AGE,)


def test_current_age_above_maximum():
    result = estimate(
        current_age=81,
        maximum_age=90,
    )

    assert result.status == TyreLifeStatus.INSUFFICIENT_DOMAIN

    assert result.limiting_reasons == (TyreLifeLimitReason.MAXIMUM_TYRE_AGE,)


def test_multiple_horizon_limits():
    result = estimate(
        linear_curve(0.0),
        configuration=TyreLifeConfig(
            maximum_forecast_laps=5,
            maximum_tyre_age_laps=15,
        ),
        maximum_age=15,
    )

    assert result.remaining_competitive_laps == 5

    assert set(result.limiting_reasons) == {
        TyreLifeLimitReason.FORECAST_HORIZON,
        TyreLifeLimitReason.MAXIMUM_TYRE_AGE,
        TyreLifeLimitReason.OBSERVED_AGE_LIMIT,
    }


def test_quadratic_marginal_threshold():
    curve = TyreDegradationCurve(
        kind=TyreDegradationModelKind.QUADRATIC,
        linear_rate_seconds_per_lap=0.05,
        quadratic_rate_seconds_per_lap_squared=0.01,
    )

    result = estimate(
        curve,
        configuration=TyreLifeConfig(
            maximum_additional_degradation_seconds=10.0,
            maximum_total_degradation_seconds=20.0,
        ),
    )

    assert result.first_threshold_crossing_laps == 5

    assert result.limiting_reasons == (TyreLifeLimitReason.MARGINAL_DEGRADATION,)


def test_piecewise_cliff_limits_life():
    curve = TyreDegradationCurve(
        kind=TyreDegradationModelKind.PIECEWISE,
        linear_rate_seconds_per_lap=0.05,
        cliff_age_laps=15.0,
        cliff_rate_seconds_per_lap=0.4,
    )

    result = estimate(curve)

    assert result.first_threshold_crossing_laps == 5
    assert result.remaining_competitive_laps == 4

    assert result.limiting_reasons == (TyreLifeLimitReason.MARGINAL_DEGRADATION,)


def test_exponential_curve_forecast():
    curve = TyreDegradationCurve(
        kind=TyreDegradationModelKind.EXPONENTIAL,
        exponential_scale_seconds=0.5,
        exponential_growth_per_lap=0.08,
    )

    result = estimate(curve)

    assert result.status == TyreLifeStatus.THRESHOLD_PREDICTED

    assert result.first_threshold_crossing_laps is not None
    assert result.first_threshold_crossing_laps > 0

    assert result.forecast[-1].threshold_reached


@pytest.mark.parametrize(
    "curve",
    [
        linear_curve(),
        TyreDegradationCurve(
            kind=TyreDegradationModelKind.QUADRATIC,
            linear_rate_seconds_per_lap=0.03,
            quadratic_rate_seconds_per_lap_squared=0.001,
        ),
        TyreDegradationCurve(
            kind=TyreDegradationModelKind.EXPONENTIAL,
            exponential_scale_seconds=0.5,
            exponential_growth_per_lap=0.05,
        ),
        TyreDegradationCurve(
            kind=TyreDegradationModelKind.PIECEWISE,
            linear_rate_seconds_per_lap=0.05,
            cliff_age_laps=15.0,
            cliff_rate_seconds_per_lap=0.1,
        ),
    ],
)
def test_monotonic_forecast(curve):
    result = estimate(curve)

    additional = [point.additional_degradation_seconds for point in result.forecast]

    total = [point.total_degradation_seconds for point in result.forecast]

    marginal = [point.marginal_rate_seconds_per_lap for point in result.forecast]

    assert additional == sorted(additional)
    assert total == sorted(total)
    assert marginal == sorted(marginal)


def test_tighter_budget_cannot_extend_life():
    original = estimate()

    stricter = estimate(
        configuration=TyreLifeConfig(
            maximum_additional_degradation_seconds=1.0,
        ),
    )

    assert stricter.remaining_competitive_laps < original.remaining_competitive_laps


def test_higher_degradation_cannot_extend_life():
    slow = estimate(
        linear_curve(0.05),
    )

    fast = estimate(
        linear_curve(0.2),
    )

    assert fast.remaining_competitive_laps < slow.remaining_competitive_laps


@pytest.mark.parametrize(
    "kwargs",
    [
        {"current_age": -1},
        {"current_age": True},
        {"current_age": 10.5},
        {"reference_age": 11},
        {"minimum_age": 20, "maximum_age": 10},
        {"maximum_age": -1},
    ],
)
def test_invalid_age_inputs(kwargs):
    with pytest.raises(TyreDegradationError):
        estimate(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maximum_additional_degradation_seconds": 0.0},
        {"maximum_total_degradation_seconds": -1.0},
        {"maximum_marginal_rate_seconds_per_lap": 0.0},
        {"maximum_forecast_laps": 0},
        {"maximum_forecast_laps": True},
        {"maximum_tyre_age_laps": 81},
        {"maximum_tyre_age_laps": 0},
        {"maximum_forecast_laps": 81},
        {"maximum_additional_degradation_seconds": 5.0},
        {"maximum_total_degradation_seconds": float("nan")},
        {"maximum_total_degradation_seconds": float("inf")},
        {"allow_extrapolation": 1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(TyreDegradationError):
        TyreLifeConfig(**kwargs)


def test_invalid_result_inventory_rejected():
    result = estimate()

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            remaining_competitive_laps=100,
        )


def test_invalid_crossing_rejected():
    result = estimate()

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            first_threshold_crossing_laps=5,
        )


def test_invalid_curve_fingerprint_rejected():
    result = estimate()

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            curve_fingerprint="invalid",
        )


def test_deterministic_result():
    first = estimate()
    second = estimate()

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_configuration_fingerprint_changes():
    original = TyreLifeConfig()

    modified = replace(
        original,
        maximum_additional_degradation_seconds=1.0,
    )

    assert original.fingerprint() != modified.fingerprint()


def test_curve_provenance():
    curve = linear_curve()

    result = estimate(curve)

    assert result.curve_fingerprint == curve.fingerprint


def test_no_unsupported_claims():
    payload = estimate().payload()

    assert payload["physical_tyre_life_established"] is False
    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False
