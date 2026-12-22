"""Propagate degradation uncertainty into competitive-life scenarios."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)
from f1_rsai.modeling.tyre_life_contract import (
    TyreLifeEstimate,
    TyreLifeStatus,
)
from f1_rsai.modeling.tyre_uncertainty_calibration import (
    TyreUncertaintyCalibration,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TYRE_UNCERTAINTY_VERSION,
    TyreUncertaintyStatus,
)


@dataclass(frozen=True, slots=True)
class TyreLifeSensitivityResult:
    compound: TyreDegradationCompound

    status: TyreUncertaintyStatus

    model_fingerprint: str
    calibration_fingerprint: str
    life_estimate_fingerprint: str

    radius_seconds: float | None

    nominal_competitive_laps: int

    conservative_competitive_laps: int | None
    optimistic_competitive_laps: int | None

    conservative_censored: bool
    optimistic_censored: bool

    evaluated_forecast_laps: int

    def __post_init__(self) -> None:
        for name in (
            "model_fingerprint",
            "calibration_fingerprint",
            "life_estimate_fingerprint",
        ):
            validate_digest(
                name,
                getattr(self, name),
            )

        validate_integer(
            "nominal_competitive_laps",
            self.nominal_competitive_laps,
        )

        validate_integer(
            "evaluated_forecast_laps",
            self.evaluated_forecast_laps,
        )

        if not isinstance(
            self.status,
            TyreUncertaintyStatus,
        ):
            raise TyreDegradationError("Invalid life uncertainty status.")

        if (
            type(self.conservative_censored) is not bool
            or type(self.optimistic_censored) is not bool
        ):
            raise TyreDegradationError("Invalid life uncertainty censoring flag.")

        conservative = self.conservative_competitive_laps
        optimistic = self.optimistic_competitive_laps
        radius = self.radius_seconds

        if self.status == TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE:
            if (
                conservative is not None
                or optimistic is not None
                or radius is not None
                or self.conservative_censored
                or self.optimistic_censored
            ):
                raise TyreDegradationError("Unsupported life uncertainty must not provide bounds.")

        else:
            if conservative is None or optimistic is None or radius is None:
                raise TyreDegradationError("Incomplete life uncertainty scenario.")

            validate_finite_number(
                "radius_seconds",
                radius,
                minimum=0.0,
            )

            validate_integer(
                "conservative_competitive_laps",
                conservative,
            )

            validate_integer(
                "optimistic_competitive_laps",
                optimistic,
            )

            if not (
                conservative
                <= self.nominal_competitive_laps
                <= optimistic
                <= self.evaluated_forecast_laps
            ):
                raise TyreDegradationError("Life uncertainty scenarios are not ordered.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_UNCERTAINTY_VERSION,
            "compound": self.compound.value,
            "status": self.status.value,
            "model_fingerprint": self.model_fingerprint,
            "calibration_fingerprint": self.calibration_fingerprint,
            "life_estimate_fingerprint": (self.life_estimate_fingerprint),
            "radius_seconds": self.radius_seconds,
            "nominal_competitive_laps": (self.nominal_competitive_laps),
            "conservative_competitive_laps": (self.conservative_competitive_laps),
            "optimistic_competitive_laps": (self.optimistic_competitive_laps),
            "conservative_censored": self.conservative_censored,
            "optimistic_censored": self.optimistic_censored,
            "evaluated_forecast_laps": self.evaluated_forecast_laps,
            "marginal_rate_uncertainty_estimated": False,
            "remaining_life_coverage_calibrated": False,
            "physical_tyre_life_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def _scenario_life(
    estimate: TyreLifeEstimate,
    radius: float,
    *,
    conservative: bool,
) -> tuple[int, bool]:
    """Evaluate a scenario over the supplied forecast inventory."""

    config = estimate.configuration
    direction = 1.0 if conservative else -1.0

    for point in estimate.forecast:
        total = point.total_degradation_seconds + direction * radius

        # Additional degradation is a difference between
        # two uncertain degradation values.
        #
        # Without a joint error model, the conservative
        # difference radius is twice the pointwise radius.
        additional = (
            point.additional_degradation_seconds + direction * 2.0 * radius
            if point.additional_laps > 0
            else 0.0
        )

        if (
            total + 1e-12 >= config.maximum_total_degradation_seconds
            or additional + 1e-12 >= config.maximum_additional_degradation_seconds
            or point.marginal_rate_seconds_per_lap + 1e-12
            >= config.maximum_marginal_rate_seconds_per_lap
        ):
            return (
                max(
                    0,
                    point.additional_laps - 1,
                ),
                False,
            )

    return estimate.forecast[-1].additional_laps, True


def competitive_life_sensitivity(
    estimate: TyreLifeEstimate,
    calibration: TyreUncertaintyCalibration,
    compound: TyreDegradationCompound,
    *,
    model_fingerprint: str,
) -> TyreLifeSensitivityResult:
    """Propagate a degradation radius without inventing future forecasts."""

    if model_fingerprint != calibration.model_fingerprint:
        raise TyreDegradationError("Life model does not match calibration model.")

    compound_calibration = calibration.estimate_for(compound)

    radius = compound_calibration.radius_seconds

    forecast_laps = estimate.forecast[-1].additional_laps if estimate.forecast else 0

    if radius is None or estimate.status == TyreLifeStatus.INSUFFICIENT_DOMAIN:
        return TyreLifeSensitivityResult(
            compound=compound,
            status=TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE,
            model_fingerprint=model_fingerprint,
            calibration_fingerprint=calibration.fingerprint(),
            life_estimate_fingerprint=estimate.fingerprint(),
            radius_seconds=None,
            nominal_competitive_laps=(estimate.remaining_competitive_laps),
            conservative_competitive_laps=None,
            optimistic_competitive_laps=None,
            conservative_censored=False,
            optimistic_censored=False,
            evaluated_forecast_laps=forecast_laps,
        )

    conservative_laps, conservative_censored = _scenario_life(
        estimate,
        radius,
        conservative=True,
    )

    optimistic_laps, optimistic_censored = _scenario_life(
        estimate,
        radius,
        conservative=False,
    )

    return TyreLifeSensitivityResult(
        compound=compound,
        status=compound_calibration.status,
        model_fingerprint=model_fingerprint,
        calibration_fingerprint=calibration.fingerprint(),
        life_estimate_fingerprint=estimate.fingerprint(),
        radius_seconds=radius,
        nominal_competitive_laps=(estimate.remaining_competitive_laps),
        conservative_competitive_laps=conservative_laps,
        optimistic_competitive_laps=optimistic_laps,
        conservative_censored=conservative_censored,
        optimistic_censored=optimistic_censored,
        evaluated_forecast_laps=forecast_laps,
    )
