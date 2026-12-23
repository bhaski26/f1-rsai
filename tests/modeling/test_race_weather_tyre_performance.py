"""Weather-dependent tyre performance and switching regression tests."""

from dataclasses import replace

import pytest

from f1_rsai.modeling.race_simulation_events import SimulationWeather
from f1_rsai.modeling.race_weather_tyre_performance import (
    SIMULATION_TYRE_COMPOUNDS,
    WeatherTyrePerformanceConfig,
    WeatherTyreSwitchEstimate,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
)

CONFIG = WeatherTyrePerformanceConfig()

SOFT = TyreDegradationCompound.SOFT
MEDIUM = TyreDegradationCompound.MEDIUM
HARD = TyreDegradationCompound.HARD
INTERMEDIATE = TyreDegradationCompound.INTERMEDIATE
WET = TyreDegradationCompound.WET

DRY_WEATHER = SimulationWeather.DRY
DAMP_WEATHER = SimulationWeather.DAMP
WET_WEATHER = SimulationWeather.WET


def make_estimate(
    *,
    current=MEDIUM,
    replacement=WET,
    weather=WET_WEATHER,
    remaining=5,
    pit_loss=21.0,
    configuration=CONFIG,
):
    return WeatherTyreSwitchEstimate(
        current_compound=current,
        replacement_compound=replacement,
        weather=weather,
        remaining_laps_after_stop=remaining,
        pit_loss_seconds=pit_loss,
        configuration=configuration,
    )


def test_supported_simulation_compounds():
    assert SIMULATION_TYRE_COMPOUNDS == {
        SOFT,
        MEDIUM,
        HARD,
        INTERMEDIATE,
        WET,
    }


@pytest.mark.parametrize(
    "compound",
    tuple(DRY_TYRE_COMPOUNDS),
)
def test_slicks_have_no_dry_weather_penalty(compound):
    assert (
        CONFIG.penalty_for(
            compound,
            DRY_WEATHER,
        )
        == 0.0
    )


@pytest.mark.parametrize(
    "compound",
    tuple(DRY_TYRE_COMPOUNDS),
)
def test_slicks_lose_performance_as_rain_increases(compound):
    dry = CONFIG.penalty_for(
        compound,
        DRY_WEATHER,
    )

    damp = CONFIG.penalty_for(
        compound,
        DAMP_WEATHER,
    )

    wet = CONFIG.penalty_for(
        compound,
        WET_WEATHER,
    )

    assert dry < damp < wet


def test_intermediate_preferred_in_damp_weather():
    assert CONFIG.preferred_compounds(DAMP_WEATHER)[0] == INTERMEDIATE


def test_wet_preferred_in_wet_weather():
    assert CONFIG.preferred_compounds(WET_WEATHER)[0] == WET


def test_dry_compounds_preferred_in_dry_weather():
    preferred = CONFIG.preferred_compounds(DRY_WEATHER)

    assert set(preferred[:3]) == set(DRY_TYRE_COMPOUNDS)


def test_intermediate_faster_than_wet_on_damp_track():
    assert CONFIG.penalty_for(
        INTERMEDIATE,
        DAMP_WEATHER,
    ) < CONFIG.penalty_for(
        WET,
        DAMP_WEATHER,
    )


def test_wet_faster_than_intermediate_on_wet_track():
    assert CONFIG.penalty_for(
        WET,
        WET_WEATHER,
    ) < CONFIG.penalty_for(
        INTERMEDIATE,
        WET_WEATHER,
    )


@pytest.mark.parametrize(
    "compound",
    [INTERMEDIATE, WET],
)
def test_wet_compounds_penalized_on_dry_track(compound):
    assert (
        CONFIG.penalty_for(
            compound,
            DRY_WEATHER,
        )
        > 0.0
    )


def test_unknown_compound_rejected():
    with pytest.raises(ValueError):
        CONFIG.penalty_for(
            TyreDegradationCompound.UNKNOWN,
            DRY_WEATHER,
        )


def test_invalid_weather_rejected():
    with pytest.raises(ValueError):
        CONFIG.penalty_for(
            MEDIUM,
            "snow",
        )


@pytest.mark.parametrize(
    "compound",
    [INTERMEDIATE, WET],
)
def test_fresh_wet_tyre_degradation_is_zero(compound):
    assert (
        CONFIG.assumed_degradation(
            compound,
            0,
        )
        == 0.0
    )


def test_intermediate_degradation_increases_with_age():
    assert CONFIG.assumed_degradation(
        INTERMEDIATE,
        10,
    ) == pytest.approx(1.2)


def test_wet_degradation_increases_with_age():
    assert CONFIG.assumed_degradation(
        WET,
        10,
    ) == pytest.approx(0.8)


@pytest.mark.parametrize(
    "compound",
    tuple(DRY_TYRE_COMPOUNDS),
)
def test_wet_degradation_cannot_replace_dry_model(compound):
    with pytest.raises(ValueError):
        CONFIG.assumed_degradation(
            compound,
            5,
        )


@pytest.mark.parametrize(
    "age",
    [-1, True, 0.5],
)
def test_invalid_wet_tyre_age(age):
    with pytest.raises(ValueError):
        CONFIG.assumed_degradation(
            WET,
            age,
        )


@pytest.mark.parametrize(
    "value",
    [-1.0, float("inf"), float("nan"), 121.0],
)
def test_invalid_weather_penalty(value):
    with pytest.raises(ValueError):
        replace(
            CONFIG,
            slick_wet_penalty_seconds=value,
        )


@pytest.mark.parametrize(
    "horizon",
    [0, -1, True, 1.5, 101],
)
def test_invalid_forecast_horizon(horizon):
    with pytest.raises(ValueError):
        replace(
            CONFIG,
            forecast_horizon_laps=horizon,
        )


def test_weather_switch_accounts_for_pit_loss():
    estimate = make_estimate()

    assert estimate.evaluated_laps == 3
    assert estimate.gross_improvement_seconds == 75.0
    assert estimate.net_improvement_seconds == 54.0
    assert estimate.switch_recommended


def test_dry_to_intermediate_switch():
    estimate = make_estimate(
        replacement=INTERMEDIATE,
        weather=DAMP_WEATHER,
    )

    assert estimate.net_improvement_seconds == 3.0
    assert estimate.switch_recommended


def test_intermediate_to_wet_switch():
    estimate = make_estimate(
        current=INTERMEDIATE,
    )

    assert estimate.net_improvement_seconds == 3.0
    assert estimate.switch_recommended


def test_wet_to_dry_switch():
    estimate = make_estimate(
        current=WET,
        replacement=MEDIUM,
        weather=DRY_WEATHER,
    )

    assert estimate.net_improvement_seconds == 15.0
    assert estimate.switch_recommended


def test_short_remaining_distance_can_prevent_switch():
    estimate = make_estimate(
        replacement=INTERMEDIATE,
        weather=DAMP_WEATHER,
        remaining=1,
    )

    assert estimate.evaluated_laps == 1
    assert estimate.net_improvement_seconds == -13.0
    assert not estimate.switch_recommended


def test_final_lap_switch_not_recommended():
    estimate = make_estimate(
        remaining=0,
    )

    assert estimate.evaluated_laps == 0
    assert not estimate.switch_recommended


def test_same_compound_weather_switch_not_recommended():
    estimate = make_estimate(
        current=WET,
        replacement=WET,
    )

    assert not estimate.switch_recommended


def test_inappropriate_replacement_not_recommended():
    estimate = make_estimate(
        current=WET,
        replacement=MEDIUM,
        weather=WET_WEATHER,
    )

    assert not estimate.switch_recommended


def test_minimum_improvement_threshold():
    estimate = make_estimate(
        replacement=INTERMEDIATE,
        weather=DAMP_WEATHER,
        configuration=replace(
            CONFIG,
            minimum_switch_improvement_seconds=4.0,
        ),
    )

    assert estimate.net_improvement_seconds == 3.0
    assert not estimate.switch_recommended


def test_zero_improvement_not_recommended():
    estimate = make_estimate(
        replacement=INTERMEDIATE,
        weather=DAMP_WEATHER,
        pit_loss=24.0,
        configuration=replace(
            CONFIG,
            minimum_switch_improvement_seconds=0.0,
        ),
    )

    assert estimate.net_improvement_seconds == 0.0
    assert not estimate.switch_recommended


def test_negative_net_pit_loss_supported():
    estimate = make_estimate(
        pit_loss=-2.0,
    )

    assert estimate.net_improvement_seconds == 77.0
    assert estimate.switch_recommended


def test_negative_pit_loss_cannot_justify_worse_compound():
    estimate = make_estimate(
        current=WET,
        replacement=MEDIUM,
        pit_loss=-100.0,
    )

    assert not estimate.switch_recommended


@pytest.mark.parametrize(
    "remaining",
    [-1, True, 1.5],
)
def test_invalid_remaining_distance(remaining):
    with pytest.raises(ValueError):
        make_estimate(
            remaining=remaining,
        )


def test_forecast_horizon_limits_assumed_weather_persistence():
    estimate = make_estimate(
        remaining=50,
    )

    assert estimate.evaluated_laps == 3


def test_configuration_fingerprint_reproducibility():
    assert CONFIG.fingerprint() == (WeatherTyrePerformanceConfig().fingerprint())


def test_configuration_fingerprint_changes_with_penalty():
    changed = replace(
        CONFIG,
        slick_wet_penalty_seconds=30.0,
    )

    assert CONFIG.fingerprint() != changed.fingerprint()


def test_estimate_fingerprint_reproducibility():
    assert make_estimate().fingerprint() == (make_estimate().fingerprint())


def test_estimate_fingerprint_changes_with_weather():
    assert make_estimate().fingerprint() != (
        make_estimate(
            weather=DAMP_WEATHER,
        ).fingerprint()
    )


def test_explicit_assumption_provenance():
    payload = CONFIG.payload()

    assert payload["performance_source"] == ("assumed_weather_model")

    assert payload["historically_calibrated"] is False
    assert payload["deployment_authorized"] is False


def test_switch_estimate_does_not_claim_weather_prediction():
    payload = make_estimate().payload()

    assert payload["forecast_assumption"] == ("persistent_current_weather")

    assert payload["historically_calibrated"] is False
    assert payload["deployment_authorized"] is False
