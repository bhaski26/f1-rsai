"""Estimate remaining competitive tyre life from degradation curves."""

from dataclasses import replace

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    validate_integer,
)
from f1_rsai.modeling.tyre_degradation_math import (
    marginal_degradation_rate,
    relative_degradation,
)
from f1_rsai.modeling.tyre_hierarchical_contract import (
    TyreHierarchyLevel,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalFitResult,
)
from f1_rsai.modeling.tyre_life_contract import (
    TyreLifeConfig,
    TyreLifeEstimate,
    TyreLifeForecastPoint,
    TyreLifeLimitReason,
    TyreLifeStatus,
    threshold_reasons,
)


class TyreLifeEstimator:
    """Forecast competitive threshold crossings at integer lap ages."""

    def __init__(
        self,
        configuration: TyreLifeConfig | None = None,
    ) -> None:
        self.configuration = configuration or TyreLifeConfig()

    def estimate(
        self,
        curve: TyreDegradationCurve,
        *,
        current_age_laps: int,
        reference_age_laps: int,
        observed_minimum_age_laps: int,
        observed_maximum_age_laps: int,
    ) -> TyreLifeEstimate:
        config = self.configuration

        for name, value in (
            ("current_age_laps", current_age_laps),
            ("reference_age_laps", reference_age_laps),
            (
                "observed_minimum_age_laps",
                observed_minimum_age_laps,
            ),
            (
                "observed_maximum_age_laps",
                observed_maximum_age_laps,
            ),
        ):
            validate_integer(name, value)

        if reference_age_laps > current_age_laps:
            raise TyreDegradationError("Reference age exceeds current age.")

        if observed_minimum_age_laps > observed_maximum_age_laps:
            raise TyreDegradationError("Invalid observed age domain.")

        def build_result(
            status: TyreLifeStatus,
            remaining: int,
            crossing: int | None,
            reasons: tuple[TyreLifeLimitReason, ...],
            forecast: tuple[TyreLifeForecastPoint, ...],
        ) -> TyreLifeEstimate:
            return TyreLifeEstimate(
                configuration=config,
                curve_fingerprint=curve.fingerprint,
                current_age_laps=current_age_laps,
                reference_age_laps=reference_age_laps,
                observed_minimum_age_laps=(observed_minimum_age_laps),
                observed_maximum_age_laps=(observed_maximum_age_laps),
                status=status,
                remaining_competitive_laps=remaining,
                first_threshold_crossing_laps=crossing,
                limiting_reasons=reasons,
                forecast=forecast,
            )

        if current_age_laps > config.maximum_tyre_age_laps:
            return build_result(
                TyreLifeStatus.INSUFFICIENT_DOMAIN,
                0,
                None,
                (TyreLifeLimitReason.MAXIMUM_TYRE_AGE,),
                (),
            )

        current_outside_observed_domain = (
            reference_age_laps < observed_minimum_age_laps
            or current_age_laps > observed_maximum_age_laps
        )

        if current_outside_observed_domain and not config.allow_extrapolation:
            return build_result(
                TyreLifeStatus.INSUFFICIENT_DOMAIN,
                0,
                None,
                (TyreLifeLimitReason.OBSERVED_AGE_LIMIT,),
                (),
            )

        horizon_age = current_age_laps + config.maximum_forecast_laps

        age_limits: list[tuple[int, TyreLifeLimitReason]] = [
            (
                horizon_age,
                TyreLifeLimitReason.FORECAST_HORIZON,
            ),
            (
                config.maximum_tyre_age_laps,
                TyreLifeLimitReason.MAXIMUM_TYRE_AGE,
            ),
        ]

        if not config.allow_extrapolation:
            age_limits.append(
                (
                    observed_maximum_age_laps,
                    TyreLifeLimitReason.OBSERVED_AGE_LIMIT,
                )
            )

        final_age = min(age for age, _ in age_limits)

        forecast: list[TyreLifeForecastPoint] = []

        for age in range(
            current_age_laps,
            final_age + 1,
        ):
            additional_laps = age - current_age_laps

            additional_degradation = relative_degradation(
                curve,
                float(age),
                reference_age_laps=float(current_age_laps),
            )

            total_degradation = relative_degradation(
                curve,
                float(age),
                reference_age_laps=float(reference_age_laps),
            )

            marginal_rate = marginal_degradation_rate(
                curve,
                float(age),
            )

            reasons = threshold_reasons(
                config,
                additional_degradation_seconds=(additional_degradation),
                total_degradation_seconds=total_degradation,
                marginal_rate_seconds_per_lap=marginal_rate,
            )

            point = TyreLifeForecastPoint(
                additional_laps=additional_laps,
                tyre_age_laps=age,
                additional_degradation_seconds=(additional_degradation),
                total_degradation_seconds=total_degradation,
                marginal_rate_seconds_per_lap=marginal_rate,
                extrapolated=(
                    reference_age_laps < observed_minimum_age_laps
                    or age > observed_maximum_age_laps
                ),
                limiting_reasons=reasons,
            )

            forecast.append(point)

            if point.threshold_reached:
                status = (
                    TyreLifeStatus.THRESHOLD_REACHED
                    if additional_laps == 0
                    else TyreLifeStatus.THRESHOLD_PREDICTED
                )

                return build_result(
                    status,
                    max(0, additional_laps - 1),
                    additional_laps,
                    reasons,
                    tuple(forecast),
                )

        horizon_reasons = tuple(reason for age, reason in age_limits if age == final_age)

        return build_result(
            TyreLifeStatus.HORIZON_CENSORED,
            final_age - current_age_laps,
            None,
            horizon_reasons,
            tuple(forecast),
        )

    def estimate_from_hierarchy(
        self,
        model: TyreHierarchicalFitResult,
        compound: TyreDegradationCompound,
        *,
        driver_id: str,
        circuit_id: str,
        current_age_laps: int,
        reference_age_laps: int,
    ) -> TyreLifeEstimate:
        """Use the hierarchy-adjusted linear or polynomial curve."""

        kind = model.configuration.model_kind

        curve = model.baseline.curve_for(
            compound,
            kind,
        )

        circuit = model.effect_for(
            TyreHierarchyLevel.CIRCUIT,
            compound,
            circuit_id,
        )

        driver = model.effect_for(
            TyreHierarchyLevel.DRIVER,
            compound,
            driver_id,
        )

        adjustment = circuit.adjustment_seconds_per_lap + driver.adjustment_seconds_per_lap

        if kind == TyreDegradationModelKind.EXPONENTIAL:
            if adjustment != 0:
                raise TyreDegradationError(
                    "Adjusted exponential curves require a composite " "forecast representation."
                )

            effective_curve = curve

        else:
            effective_rate = curve.linear_rate_seconds_per_lap + adjustment

            if effective_rate < -1e-12:
                raise TyreDegradationError("Hierarchy produced a negative effective rate.")

            effective_curve = replace(
                curve,
                linear_rate_seconds_per_lap=max(
                    0.0,
                    effective_rate,
                ),
            )

        if kind == TyreDegradationModelKind.LINEAR:
            linear_estimate = model.baseline.linear_result.estimate_for(compound)

            if linear_estimate.fit is None:
                raise TyreDegradationError("Linear hierarchy baseline unavailable.")

            summary = linear_estimate.fit.summary

        else:
            nonlinear_estimate = model.baseline.estimate_for(compound)

            if nonlinear_estimate.fit is None:
                raise TyreDegradationError("Nonlinear hierarchy baseline unavailable.")

            summary = nonlinear_estimate.fit.linear_summary

        effective_configuration = replace(
            self.configuration,
            maximum_tyre_age_laps=min(
                self.configuration.maximum_tyre_age_laps,
                int(model.configuration.maximum_prediction_age_laps),
            ),
            maximum_forecast_laps=min(
                self.configuration.maximum_forecast_laps,
                int(model.configuration.maximum_prediction_age_laps),
            ),
            maximum_total_degradation_seconds=min(
                self.configuration.maximum_total_degradation_seconds,
                model.configuration.maximum_degradation_seconds,
            ),
            maximum_additional_degradation_seconds=min(
                self.configuration.maximum_additional_degradation_seconds,
                model.configuration.maximum_degradation_seconds,
            ),
            allow_extrapolation=(
                self.configuration.allow_extrapolation and model.configuration.allow_extrapolation
            ),
        )

        return TyreLifeEstimator(effective_configuration).estimate(
            effective_curve,
            current_age_laps=current_age_laps,
            reference_age_laps=reference_age_laps,
            observed_minimum_age_laps=(summary.minimum_observed_age_laps),
            observed_maximum_age_laps=(summary.maximum_observed_age_laps),
        )
