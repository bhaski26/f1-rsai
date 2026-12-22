"""Race-grouped conformal calibration for tyre degradation."""

from collections import defaultdict
from dataclasses import dataclass

from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TYRE_UNCERTAINTY_VERSION,
    TyreCalibrationDataset,
    TyreCalibrationEstimate,
    TyreCalibrationObservation,
    TyreRaceCalibrationScore,
    TyreUncertaintyConfig,
    TyreUncertaintyStatus,
)


def race_calibration_scores(
    observations: tuple[TyreCalibrationObservation, ...],
) -> tuple[TyreRaceCalibrationScore, ...]:
    """Aggregate residuals without overweighting long races."""

    grouped: dict[
        tuple[int, int],
        list[float],
    ] = defaultdict(list)

    for row in observations:
        grouped[row.race_key].append(row.absolute_residual_seconds)

    return tuple(
        TyreRaceCalibrationScore(
            season=key[0],
            round_number=key[1],
            observation_count=len(grouped[key]),
            maximum_absolute_residual_seconds=max(grouped[key]),
        )
        for key in sorted(grouped)
    )


def conformal_radius(
    scores: tuple[TyreRaceCalibrationScore, ...],
    configuration: TyreUncertaintyConfig,
) -> float | None:
    """Return a finite radius only when evidence is sufficient."""

    race_count = len(scores)

    observation_count = sum(score.observation_count for score in scores)

    rank = configuration.conformal_rank(race_count)

    if (
        race_count < configuration.minimum_calibration_races
        or observation_count < configuration.minimum_calibration_observations
        or rank > race_count
    ):
        return None

    ordered = sorted(score.maximum_absolute_residual_seconds for score in scores)

    return ordered[rank - 1]


@dataclass(frozen=True, slots=True)
class TyreUncertaintyCalibration:
    configuration: TyreUncertaintyConfig

    model_fingerprint: str
    calibration_dataset_fingerprint: str

    pooled: TyreCalibrationEstimate
    estimates: tuple[TyreCalibrationEstimate, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "model_fingerprint",
            self.model_fingerprint,
        )

        validate_digest(
            "calibration_dataset_fingerprint",
            self.calibration_dataset_fingerprint,
        )

        if self.pooled.compound is not None:
            raise TyreDegradationError("Pooled calibration must not specify a compound.")

        expected_compounds = tuple(
            sorted(
                DRY_TYRE_COMPOUNDS,
                key=lambda compound: compound.value,
            )
        )

        if tuple(estimate.compound for estimate in self.estimates) != expected_compounds:
            raise TyreDegradationError("Invalid compound calibration inventory.")

        for estimate in (self.pooled, *self.estimates):
            local_radius = conformal_radius(
                estimate.local_scores,
                self.configuration,
            )

            if estimate.status == TyreUncertaintyStatus.CALIBRATED:
                if estimate.radius_seconds != local_radius:
                    raise TyreDegradationError("Local calibration radius mismatch.")

            elif estimate.status == TyreUncertaintyStatus.POOLED_FALLBACK:
                if (
                    not self.configuration.allow_pooled_fallback
                    or local_radius is not None
                    or self.pooled.radius_seconds is None
                    or estimate.radius_seconds != self.pooled.radius_seconds
                    or estimate.effective_scores != self.pooled.effective_scores
                ):
                    raise TyreDegradationError("Invalid pooled calibration fallback.")

            elif local_radius is not None:
                raise TyreDegradationError("Available local calibration evidence was discarded.")

            score_count = (
                len(estimate.effective_scores)
                if estimate.radius_seconds is not None
                else len(estimate.local_scores)
            )

            if estimate.conformal_rank != self.configuration.conformal_rank(score_count):
                raise TyreDegradationError("Calibration conformal rank mismatch.")

    def estimate_for(
        self,
        compound: TyreDegradationCompound,
    ) -> TyreCalibrationEstimate:
        for estimate in self.estimates:
            if estimate.compound == compound:
                return estimate

        raise TyreDegradationError("Unsupported calibration compound.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_UNCERTAINTY_VERSION,
            "configuration": self.configuration.payload(),
            "model_fingerprint": self.model_fingerprint,
            "calibration_dataset_fingerprint": (self.calibration_dataset_fingerprint),
            "pooled": self.pooled.payload(),
            "estimates": [estimate.payload() for estimate in self.estimates],
            "exchangeability_verified": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreDegradationInterval:
    compound: TyreDegradationCompound
    status: TyreUncertaintyStatus

    prediction_seconds: float

    lower_seconds: float | None
    upper_seconds: float | None
    radius_seconds: float | None

    nominal_coverage: float

    model_fingerprint: str
    calibration_fingerprint: str

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Unsupported prediction interval compound.")

        if not isinstance(
            self.status,
            TyreUncertaintyStatus,
        ):
            raise TyreDegradationError("Invalid prediction interval status.")

        validate_finite_number(
            "prediction_seconds",
            self.prediction_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "nominal_coverage",
            self.nominal_coverage,
            minimum=0.0,
            maximum=1.0,
        )

        if not 0 < self.nominal_coverage < 1:
            raise TyreDegradationError("Invalid nominal coverage.")

        validate_digest(
            "model_fingerprint",
            self.model_fingerprint,
        )

        validate_digest(
            "calibration_fingerprint",
            self.calibration_fingerprint,
        )

        if self.status == TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE:
            if any(
                value is not None
                for value in (
                    self.lower_seconds,
                    self.upper_seconds,
                    self.radius_seconds,
                )
            ):
                raise TyreDegradationError("Unsupported interval must not contain bounds.")

        else:
            lower = self.lower_seconds
            upper = self.upper_seconds
            radius = self.radius_seconds

            if lower is None or upper is None or radius is None:
                raise TyreDegradationError("Calibrated interval requires complete bounds.")

            validate_finite_number(
                "lower_seconds",
                lower,
            )

            validate_finite_number(
                "upper_seconds",
                upper,
            )

            validate_finite_number(
                "radius_seconds",
                radius,
                minimum=0.0,
            )

            if (
                lower != self.prediction_seconds - radius
                or upper != self.prediction_seconds + radius
            ):
                raise TyreDegradationError("Prediction interval bounds do not reconcile.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_UNCERTAINTY_VERSION,
            "compound": self.compound.value,
            "status": self.status.value,
            "prediction_seconds": self.prediction_seconds,
            "lower_seconds": self.lower_seconds,
            "upper_seconds": self.upper_seconds,
            "radius_seconds": self.radius_seconds,
            "nominal_coverage": self.nominal_coverage,
            "model_fingerprint": self.model_fingerprint,
            "calibration_fingerprint": (self.calibration_fingerprint),
            "coverage_empirically_verified": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreUncertaintyCalibrator:
    """Fit conformal radii using chronological calibration races."""

    def __init__(
        self,
        configuration: TyreUncertaintyConfig | None = None,
    ) -> None:
        self.configuration = configuration or TyreUncertaintyConfig()

    def _estimate(
        self,
        compound: TyreDegradationCompound | None,
        scores: tuple[TyreRaceCalibrationScore, ...],
        pooled: TyreCalibrationEstimate | None = None,
    ) -> TyreCalibrationEstimate:
        radius = conformal_radius(
            scores,
            self.configuration,
        )

        if radius is not None:
            return TyreCalibrationEstimate(
                compound=compound,
                status=TyreUncertaintyStatus.CALIBRATED,
                local_scores=scores,
                effective_scores=scores,
                conformal_rank=self.configuration.conformal_rank(len(scores)),
                radius_seconds=radius,
            )

        if (
            pooled is not None
            and self.configuration.allow_pooled_fallback
            and pooled.radius_seconds is not None
        ):
            return TyreCalibrationEstimate(
                compound=compound,
                status=TyreUncertaintyStatus.POOLED_FALLBACK,
                local_scores=scores,
                effective_scores=pooled.effective_scores,
                conformal_rank=pooled.conformal_rank,
                radius_seconds=pooled.radius_seconds,
            )

        return TyreCalibrationEstimate(
            compound=compound,
            status=TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE,
            local_scores=scores,
            effective_scores=(),
            conformal_rank=self.configuration.conformal_rank(len(scores)),
            radius_seconds=None,
        )

    def fit(
        self,
        dataset: TyreCalibrationDataset,
    ) -> TyreUncertaintyCalibration:
        pooled = self._estimate(
            None,
            race_calibration_scores(dataset.observations),
        )

        estimates = tuple(
            self._estimate(
                compound,
                race_calibration_scores(
                    tuple(row for row in dataset.observations if row.compound == compound)
                ),
                pooled,
            )
            for compound in sorted(
                DRY_TYRE_COMPOUNDS,
                key=lambda item: item.value,
            )
        )

        return TyreUncertaintyCalibration(
            configuration=self.configuration,
            model_fingerprint=dataset.model_fingerprint,
            calibration_dataset_fingerprint=dataset.fingerprint(),
            pooled=pooled,
            estimates=estimates,
        )


def degradation_interval(
    calibration: TyreUncertaintyCalibration,
    compound: TyreDegradationCompound,
    *,
    prediction_seconds: float,
    model_fingerprint: str,
) -> TyreDegradationInterval:
    """Apply a calibrated radius to a matching model prediction."""

    if model_fingerprint != calibration.model_fingerprint:
        raise TyreDegradationError("Prediction model does not match calibration model.")

    validate_finite_number(
        "prediction_seconds",
        prediction_seconds,
        minimum=0.0,
    )

    estimate = calibration.estimate_for(compound)
    radius = estimate.radius_seconds

    return TyreDegradationInterval(
        compound=compound,
        status=estimate.status,
        prediction_seconds=prediction_seconds,
        lower_seconds=(prediction_seconds - radius if radius is not None else None),
        upper_seconds=(prediction_seconds + radius if radius is not None else None),
        radius_seconds=radius,
        nominal_coverage=(calibration.configuration.nominal_coverage),
        model_fingerprint=model_fingerprint,
        calibration_fingerprint=calibration.fingerprint(),
    )
