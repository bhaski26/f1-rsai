"""Competitive-life estimation directly from composite model predictions."""

from enum import StrEnum

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_intelligence_contract import (
    TyreCompetitiveLife,
    TyreIntelligenceForecastPoint,
    TyreIntelligenceLimit,
    competitive_thresholds,
)
from f1_rsai.modeling.tyre_life_contract import TyreLifeConfig


class TyreLifeScenario(StrEnum):
    NOMINAL = "nominal"
    CONSERVATIVE = "conservative"
    OPTIMISTIC = "optimistic"


def evaluate_composite_life(
    forecast: tuple[TyreIntelligenceForecastPoint, ...],
    configuration: TyreLifeConfig,
    terminal_reasons: tuple[TyreIntelligenceLimit, ...],
    *,
    scenario: TyreLifeScenario = TyreLifeScenario.NOMINAL,
) -> TyreCompetitiveLife | None:
    """Evaluate thresholds over the entire supported forecast."""

    if not forecast:
        raise TyreDegradationError("Composite life requires a nonempty forecast.")

    if not isinstance(scenario, TyreLifeScenario):
        raise TyreDegradationError("Invalid competitive-life scenario.")

    if not terminal_reasons:
        raise TyreDegradationError("Forecast requires terminal reasons.")

    initial = forecast[0]

    for offset, point in enumerate(forecast):
        if point.additional_laps != offset:
            raise TyreDegradationError("Forecast offsets must be consecutive.")

        if point.tyre_age_laps != initial.tyre_age_laps + offset:
            raise TyreDegradationError("Forecast tyre ages must be consecutive.")

        expected_additional = point.total_degradation_seconds - initial.total_degradation_seconds

        if abs(point.additional_degradation_seconds - expected_additional) > 1e-9:
            raise TyreDegradationError("Inconsistent additional degradation.")

    if scenario != TyreLifeScenario.NOMINAL and any(
        point.radius_seconds is None for point in forecast
    ):
        return None

    for point in forecast:
        total = point.total_degradation_seconds
        additional = point.additional_degradation_seconds

        if scenario != TyreLifeScenario.NOMINAL:
            radius = point.radius_seconds
            initial_radius = initial.radius_seconds

            if radius is None or initial_radius is None:
                return None

            direction = 1.0 if scenario == TyreLifeScenario.CONSERVATIVE else -1.0

            total = max(
                0.0,
                total + direction * radius,
            )

            if point.additional_laps > 0:
                additional = max(
                    0.0,
                    additional + direction * (radius + initial_radius),
                )

        reasons = competitive_thresholds(
            configuration,
            total=total,
            additional=additional,
            marginal=point.marginal_rate_seconds_per_lap,
        )

        if reasons:
            return TyreCompetitiveLife(
                remaining_competitive_laps=max(
                    0,
                    point.additional_laps - 1,
                ),
                first_threshold_crossing_laps=(point.additional_laps),
                censored=False,
                limiting_reasons=reasons,
            )

    return TyreCompetitiveLife(
        remaining_competitive_laps=(forecast[-1].additional_laps),
        first_threshold_crossing_laps=None,
        censored=True,
        limiting_reasons=terminal_reasons,
    )
