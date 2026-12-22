from dataclasses import replace

import pytest

from f1_rsai.modeling.tyre_composite_life import (
    TyreLifeScenario,
    evaluate_composite_life,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_intelligence_contract import (
    TyreIntelligenceForecastPoint,
    TyreIntelligenceLimit,
)
from f1_rsai.modeling.tyre_life_contract import TyreLifeConfig


def make_forecast(
    *,
    rate=0.1,
    horizon=30,
    radius=0.2,
):
    return tuple(
        TyreIntelligenceForecastPoint(
            additional_laps=offset,
            tyre_age_laps=10 + offset,
            total_degradation_seconds=(0.5 + offset * rate),
            additional_degradation_seconds=offset * rate,
            marginal_rate_seconds_per_lap=rate,
            radius_seconds=radius,
        )
        for offset in range(horizon + 1)
    )


def evaluate(
    forecast=None,
    *,
    configuration=None,
    scenario=TyreLifeScenario.NOMINAL,
):
    return evaluate_composite_life(
        forecast if forecast is not None else make_forecast(),
        configuration or TyreLifeConfig(),
        (TyreIntelligenceLimit.FORECAST_HORIZON,),
        scenario=scenario,
    )


def test_nominal_crossing():
    result = evaluate()

    assert result.remaining_competitive_laps == 19
    assert result.first_threshold_crossing_laps == 20
    assert result.censored is False


def test_conservative_crossing():
    result = evaluate(scenario=TyreLifeScenario.CONSERVATIVE)

    assert result.remaining_competitive_laps == 15
    assert result.first_threshold_crossing_laps == 16


def test_optimistic_crossing():
    result = evaluate(scenario=TyreLifeScenario.OPTIMISTIC)

    assert result.remaining_competitive_laps == 23
    assert result.first_threshold_crossing_laps == 24


def test_optimistic_forecast_extends_beyond_nominal():
    nominal = evaluate()

    optimistic = evaluate(scenario=TyreLifeScenario.OPTIMISTIC)

    assert optimistic.remaining_competitive_laps > nominal.remaining_competitive_laps


def test_censored_forecast():
    result = evaluate(make_forecast(horizon=5))

    assert result.censored is True
    assert result.remaining_competitive_laps == 5
    assert result.first_threshold_crossing_laps is None


def test_zero_horizon():
    result = evaluate(make_forecast(horizon=0))

    assert result.remaining_competitive_laps == 0
    assert result.censored is True


def test_current_marginal_threshold():
    result = evaluate(make_forecast(rate=0.4))

    assert result.remaining_competitive_laps == 0
    assert result.first_threshold_crossing_laps == 0

    assert TyreIntelligenceLimit.MARGINAL_DEGRADATION in result.limiting_reasons


def test_total_degradation_threshold():
    result = evaluate(
        configuration=TyreLifeConfig(
            maximum_additional_degradation_seconds=1.0,
            maximum_total_degradation_seconds=1.0,
        )
    )

    assert result.first_threshold_crossing_laps == 5

    assert TyreIntelligenceLimit.TOTAL_DEGRADATION in result.limiting_reasons


@pytest.mark.parametrize(
    "scenario",
    [
        TyreLifeScenario.CONSERVATIVE,
        TyreLifeScenario.OPTIMISTIC,
    ],
)
def test_unavailable_radius(scenario):
    assert (
        evaluate(
            make_forecast(radius=None),
            scenario=scenario,
        )
        is None
    )


@pytest.mark.parametrize(
    "scenario",
    list(TyreLifeScenario),
)
def test_zero_radius_matches_nominal(scenario):
    forecast = make_forecast(radius=0.0)

    assert evaluate(
        forecast,
        scenario=scenario,
    ) == evaluate(forecast)


def test_empty_forecast():
    with pytest.raises(TyreDegradationError):
        evaluate(())


def test_nonconsecutive_forecast():
    forecast = make_forecast()

    with pytest.raises(TyreDegradationError):
        evaluate((forecast[0], forecast[2]))


def test_inconsistent_additional_degradation():
    forecast = make_forecast()

    altered = replace(
        forecast[1],
        additional_degradation_seconds=0.01,
    )

    with pytest.raises(TyreDegradationError):
        evaluate((forecast[0], altered))


def test_nonconsecutive_tyre_ages():
    forecast = make_forecast()

    altered = replace(
        forecast[1],
        tyre_age_laps=99,
    )

    with pytest.raises(TyreDegradationError):
        evaluate((forecast[0], altered))


def test_missing_terminal_reason():
    with pytest.raises(TyreDegradationError):
        evaluate_composite_life(
            make_forecast(),
            TyreLifeConfig(),
            (),
        )


def test_invalid_scenario():
    with pytest.raises(TyreDegradationError):
        evaluate(scenario="invalid")


def test_missing_single_radius():
    forecast = make_forecast()

    altered = (
        *forecast[:-1],
        replace(
            forecast[-1],
            radius_seconds=None,
        ),
    )

    assert (
        evaluate(
            altered,
            scenario=TyreLifeScenario.CONSERVATIVE,
        )
        is None
    )


def test_current_additional_uncertainty_remains_zero():
    result = evaluate(
        make_forecast(
            horizon=0,
            radius=1.0,
        ),
        scenario=TyreLifeScenario.CONSERVATIVE,
    )

    assert result.censored is True
