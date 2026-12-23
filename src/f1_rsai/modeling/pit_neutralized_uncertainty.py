"""Bridge neutralization forecasts into component uncertainty evaluation."""

from math import isclose

from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecast,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertainLap,
    PitUncertaintyBaseline,
)


def neutralized_uncertainty_baseline(
    forecast: PitNeutralizationForecast,
) -> PitUncertaintyBaseline:
    """Preserve condition-adjusted driving time and pit-loss bounds."""

    laps: list[PitUncertainLap] = []

    for baseline, adjusted in zip(
        forecast.baseline.laps,
        forecast.laps,
        strict=True,
    ):
        if baseline.race_lap != adjusted.race_lap:
            raise PitUncertaintyError("Neutralization lap alignment mismatch.")

        multiplier = adjusted.driving_time_multiplier
        pit_loss = adjusted.pit_loss

        laps.append(
            PitUncertainLap(
                race_lap=adjusted.race_lap,
                driving_time_seconds=(adjusted.adjusted_driving_seconds),
                degradation_change_seconds=(baseline.degradation_change_seconds * multiplier),
                compound_change_seconds=(baseline.compound_change_seconds * multiplier),
                fuel_change_seconds=(baseline.fuel_change_seconds * multiplier),
                track_change_seconds=(baseline.track_change_seconds * multiplier),
                pit_loss_seconds=(pit_loss.loss_seconds if pit_loss is not None else 0.0),
                lower_pit_loss_seconds=(
                    pit_loss.lower_loss_seconds if pit_loss is not None else 0.0
                ),
                upper_pit_loss_seconds=(
                    pit_loss.upper_loss_seconds if pit_loss is not None else 0.0
                ),
            )
        )

    result = PitUncertaintyBaseline(
        strategy_fingerprint=forecast.plan.fingerprint(),
        forecast_fingerprint=forecast.fingerprint(),
        laps=tuple(laps),
        source_kind="explicit_components",
    )

    if not isclose(
        result.nominal_time_seconds,
        forecast.remaining_race_time_seconds,
        rel_tol=1e-10,
        abs_tol=1e-8,
    ):
        raise PitUncertaintyError("Neutralized uncertainty baseline accounting mismatch.")

    return result
