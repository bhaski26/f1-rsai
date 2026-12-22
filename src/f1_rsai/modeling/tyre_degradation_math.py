from __future__ import annotations

import math

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationConfig,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    TyreDegradationPrediction,
    validate_finite_number,
)


def _validate_age(
    tyre_age_laps: float,
) -> None:
    validate_finite_number(
        "tyre_age_laps",
        tyre_age_laps,
        minimum=0.0,
    )


def _checked_result(
    name: str,
    value: float,
) -> float:
    validate_finite_number(
        name,
        value,
        minimum=0.0,
    )

    return float(value)


def degradation_at_age(
    curve: TyreDegradationCurve,
    tyre_age_laps: float,
) -> float:
    """Evaluate cumulative degradation at absolute tyre age."""

    _validate_age(tyre_age_laps)

    age = float(tyre_age_laps)

    try:
        if curve.kind == TyreDegradationModelKind.LINEAR:
            result = curve.linear_rate_seconds_per_lap * age

        elif curve.kind == TyreDegradationModelKind.QUADRATIC:
            result = (
                curve.linear_rate_seconds_per_lap * age
                + curve.quadratic_rate_seconds_per_lap_squared * age**2
            )

        elif curve.kind == TyreDegradationModelKind.EXPONENTIAL:
            if curve.exponential_scale_seconds == 0:
                return 0.0

            result = curve.exponential_scale_seconds * math.expm1(
                curve.exponential_growth_per_lap * age
            )

        elif curve.kind == TyreDegradationModelKind.PIECEWISE:
            cliff = curve.cliff_age_laps

            if cliff is None:
                raise TyreDegradationError("Missing piecewise cliff age.")

            result = (
                curve.linear_rate_seconds_per_lap * age
                + curve.cliff_rate_seconds_per_lap * max(0.0, age - cliff)
            )

        else:
            raise TyreDegradationError("Unsupported degradation curve.")

    except OverflowError as exc:
        raise TyreDegradationError("Degradation calculation overflowed.") from exc

    return _checked_result(
        "degradation_seconds",
        result,
    )


def marginal_degradation_rate(
    curve: TyreDegradationCurve,
    tyre_age_laps: float,
) -> float:
    """Evaluate the local degradation rate.

    Piecewise curves use the right-hand derivative
    at the cliff boundary.
    """

    _validate_age(tyre_age_laps)

    age = float(tyre_age_laps)

    try:
        if curve.kind == TyreDegradationModelKind.LINEAR:
            result = curve.linear_rate_seconds_per_lap

        elif curve.kind == TyreDegradationModelKind.QUADRATIC:
            result = (
                curve.linear_rate_seconds_per_lap
                + 2.0 * curve.quadratic_rate_seconds_per_lap_squared * age
            )

        elif curve.kind == TyreDegradationModelKind.EXPONENTIAL:
            if curve.exponential_scale_seconds == 0 or curve.exponential_growth_per_lap == 0:
                return 0.0

            result = (
                curve.exponential_scale_seconds
                * curve.exponential_growth_per_lap
                * math.exp(curve.exponential_growth_per_lap * age)
            )

        elif curve.kind == TyreDegradationModelKind.PIECEWISE:
            cliff = curve.cliff_age_laps

            if cliff is None:
                raise TyreDegradationError("Missing piecewise cliff age.")

            result = curve.linear_rate_seconds_per_lap

            if age >= cliff:
                result += curve.cliff_rate_seconds_per_lap

        else:
            raise TyreDegradationError("Unsupported degradation curve.")

    except OverflowError as exc:
        raise TyreDegradationError("Marginal degradation calculation overflowed.") from exc

    return _checked_result(
        "marginal_rate_seconds_per_lap",
        result,
    )


def relative_degradation(
    curve: TyreDegradationCurve,
    tyre_age_laps: float,
    *,
    reference_age_laps: float = 0.0,
) -> float:
    """Calculate degradation relative to an observed tyre age."""

    _validate_age(tyre_age_laps)
    _validate_age(reference_age_laps)

    if tyre_age_laps < reference_age_laps:
        raise TyreDegradationError("Tyre age precedes reference age.")

    if tyre_age_laps == reference_age_laps:
        return 0.0

    age = float(tyre_age_laps)
    reference = float(reference_age_laps)
    elapsed = age - reference

    try:
        if curve.kind == TyreDegradationModelKind.LINEAR:
            result = curve.linear_rate_seconds_per_lap * elapsed

        elif curve.kind == TyreDegradationModelKind.QUADRATIC:
            result = elapsed * (
                curve.linear_rate_seconds_per_lap
                + curve.quadratic_rate_seconds_per_lap_squared * (age + reference)
            )

        elif curve.kind == TyreDegradationModelKind.EXPONENTIAL:
            if curve.exponential_scale_seconds == 0 or curve.exponential_growth_per_lap == 0:
                return 0.0

            growth = curve.exponential_growth_per_lap

            result = (
                curve.exponential_scale_seconds
                * math.exp(growth * reference)
                * math.expm1(growth * elapsed)
            )

        elif curve.kind == TyreDegradationModelKind.PIECEWISE:
            cliff = curve.cliff_age_laps

            if cliff is None:
                raise TyreDegradationError("Missing piecewise cliff age.")

            result = (
                curve.linear_rate_seconds_per_lap * elapsed
                + curve.cliff_rate_seconds_per_lap
                * (max(0.0, age - cliff) - max(0.0, reference - cliff))
            )

        else:
            raise TyreDegradationError("Unsupported degradation curve.")

    except OverflowError as exc:
        raise TyreDegradationError("Relative degradation calculation overflowed.") from exc

    return _checked_result(
        "relative_degradation_seconds",
        result,
    )


def predict_degradation(
    curve: TyreDegradationCurve,
    config: TyreDegradationConfig,
    tyre_age_laps: float,
    *,
    reference_age_laps: float,
    observed_minimum_age_laps: float,
    observed_maximum_age_laps: float,
) -> TyreDegradationPrediction:
    """Predict degradation with explicit domain restrictions."""

    if curve.kind != config.model_kind:
        raise TyreDegradationError("Curve and configuration model kinds do not match.")

    for age in (
        tyre_age_laps,
        reference_age_laps,
        observed_minimum_age_laps,
        observed_maximum_age_laps,
    ):
        _validate_age(age)

    if observed_minimum_age_laps > observed_maximum_age_laps:
        raise TyreDegradationError("Invalid observed tyre age range.")

    if tyre_age_laps < reference_age_laps:
        raise TyreDegradationError("Prediction age precedes reference age.")

    if tyre_age_laps > config.maximum_prediction_age_laps:
        raise TyreDegradationError("Prediction exceeds the configured tyre age limit.")

    extrapolated = (
        tyre_age_laps > observed_maximum_age_laps
        or tyre_age_laps < observed_minimum_age_laps
        or reference_age_laps < observed_minimum_age_laps
        or reference_age_laps > observed_maximum_age_laps
    )

    if extrapolated and not config.allow_extrapolation:
        raise TyreDegradationError("Tyre age extrapolation is disabled.")

    degradation = relative_degradation(
        curve,
        tyre_age_laps,
        reference_age_laps=reference_age_laps,
    )

    if degradation > config.maximum_degradation_seconds:
        raise TyreDegradationError("Predicted degradation exceeds the configured limit.")

    marginal_rate = marginal_degradation_rate(
        curve,
        tyre_age_laps,
    )

    return TyreDegradationPrediction(
        tyre_age_laps=tyre_age_laps,
        reference_age_laps=reference_age_laps,
        degradation_seconds=degradation,
        marginal_rate_seconds_per_lap=marginal_rate,
        extrapolated=extrapolated,
        curve_fingerprint=curve.fingerprint,
    )
