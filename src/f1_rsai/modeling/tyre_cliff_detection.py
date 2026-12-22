"""Robust tyre cliff detection using cutoff-safe observations."""

import itertools
from dataclasses import dataclass
from statistics import median

from f1_rsai.modeling.tyre_cliff_contract import (
    TYRE_CLIFF_VERSION,
    TyreCliffAssessment,
    TyreCliffConfig,
    TyreCliffEvidenceStatus,
    TyreCliffPoint,
    TyreModelCliffAssessment,
)
from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreObservation,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    TyreDegradationRegime,
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


def robust_degradation_rate(
    points: tuple[TyreCliffPoint, ...],
) -> float:
    """Calculate the median of all pairwise slopes."""

    if len(points) < 2:
        raise TyreDegradationError("At least two points are required.")

    ages = tuple(point.tyre_age_laps for point in points)

    if ages != tuple(sorted(set(ages))):
        raise TyreDegradationError("Cliff points must be strictly ordered.")

    slopes = [
        (second.adjusted_pace_change_seconds - first.adjusted_pace_change_seconds)
        / (second.tyre_age_laps - first.tyre_age_laps)
        for index, first in enumerate(points)
        for second in points[index + 1 :]
    ]

    result = float(median(slopes))

    validate_finite_number(
        "robust_degradation_rate",
        result,
    )

    return result


@dataclass(frozen=True, slots=True)
class TyreCliffDetectionResult:
    configuration: TyreCliffConfig
    history: tuple[TyreCliffPoint, ...]
    assessment: TyreCliffAssessment

    def __post_init__(self) -> None:
        if self.assessment.observations_used != len(self.history):
            raise TyreDegradationError("Cliff result history inventory mismatch.")

        expected_cutoff = self.history[-1].tyre_age_laps if self.history else None

        if self.assessment.cutoff_age_laps != expected_cutoff:
            raise TyreDegradationError("Cliff result cutoff mismatch.")

        ages = tuple(point.tyre_age_laps for point in self.history)

        if ages != tuple(sorted(set(ages))):
            raise TyreDegradationError("Cliff history must be strictly ordered.")

        if len(self.history) > self.configuration.required_history_laps:
            raise TyreDegradationError("Cliff history exceeds configured window.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_CLIFF_VERSION,
            "configuration": self.configuration.payload(),
            "history": [point.payload() for point in self.history],
            "assessment": self.assessment.payload(),
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreCliffDetector:
    """Detect sustained degradation acceleration."""

    def __init__(
        self,
        configuration: TyreCliffConfig | None = None,
    ) -> None:
        self.configuration = configuration or TyreCliffConfig()

    def _unknown(
        self,
        history: tuple[TyreCliffPoint, ...],
        status: TyreCliffEvidenceStatus,
    ) -> TyreCliffDetectionResult:
        return TyreCliffDetectionResult(
            configuration=self.configuration,
            history=history,
            assessment=TyreCliffAssessment(
                regime=TyreDegradationRegime.UNKNOWN,
                evidence_status=status,
                observations_used=len(history),
                cutoff_age_laps=(history[-1].tyre_age_laps if history else None),
                historical_rate=None,
                recent_rate=None,
                acceleration_rate=None,
                persistent_intervals=0,
                cliff_detected=False,
            ),
        )

    def detect(
        self,
        points: tuple[TyreCliffPoint, ...],
    ) -> TyreCliffDetectionResult:
        config = self.configuration

        ages = tuple(point.tyre_age_laps for point in points)

        if ages != tuple(sorted(set(ages))):
            raise TyreDegradationError("Cliff points must be strictly ordered.")

        history = points[-config.required_history_laps :]

        if len(history) < config.required_history_laps:
            return self._unknown(
                history,
                TyreCliffEvidenceStatus.INSUFFICIENT_HISTORY,
            )

        if any(
            second.tyre_age_laps - first.tyre_age_laps != 1
            for first, second in itertools.pairwise(history)
        ):
            return self._unknown(
                history,
                TyreCliffEvidenceStatus.DISCONTINUOUS_HISTORY,
            )

        historical = history[: config.historical_window_laps]

        recent = history[config.historical_window_laps :]

        historical_rate = robust_degradation_rate(historical)

        recent_rate = robust_degradation_rate(recent)

        acceleration = recent_rate - historical_rate

        persistence_threshold = max(
            config.minimum_cliff_rate,
            historical_rate + config.minimum_cliff_acceleration,
        )

        # Count consecutive qualifying intervals ending
        # at the latest available observation.
        persistent_intervals = 0

        intervals = tuple(
            (second.adjusted_pace_change_seconds - first.adjusted_pace_change_seconds)
            / (second.tyre_age_laps - first.tyre_age_laps)
            for first, second in itertools.pairwise(recent)
        )

        for interval_rate in reversed(intervals):
            if interval_rate < persistence_threshold:
                break

            persistent_intervals += 1

        cliff_candidate = (
            recent_rate >= config.minimum_cliff_rate
            and acceleration >= config.minimum_cliff_acceleration
        )

        if cliff_candidate and persistent_intervals >= config.minimum_persistence_intervals:
            regime = TyreDegradationRegime.CLIFF

            status = TyreCliffEvidenceStatus.SUPPORTED

        elif cliff_candidate:
            regime = TyreDegradationRegime.ACCELERATED

            status = TyreCliffEvidenceStatus.INSUFFICIENT_PERSISTENCE

        elif (
            acceleration >= config.minimum_acceleration_rate
            and recent_rate >= config.minimum_stable_rate
        ):
            regime = TyreDegradationRegime.ACCELERATED

            status = TyreCliffEvidenceStatus.INSUFFICIENT_ACCELERATION

        elif recent_rate >= config.minimum_stable_rate:
            regime = TyreDegradationRegime.DEGRADING

            status = TyreCliffEvidenceStatus.INSUFFICIENT_ACCELERATION

        else:
            regime = TyreDegradationRegime.STABLE

            status = TyreCliffEvidenceStatus.INSUFFICIENT_ACCELERATION

        return TyreCliffDetectionResult(
            configuration=config,
            history=history,
            assessment=TyreCliffAssessment(
                regime=regime,
                evidence_status=status,
                observations_used=len(history),
                cutoff_age_laps=history[-1].tyre_age_laps,
                historical_rate=historical_rate,
                recent_rate=recent_rate,
                acceleration_rate=acceleration,
                persistent_intervals=persistent_intervals,
                cliff_detected=(regime == TyreDegradationRegime.CLIFF),
            ),
        )

    def detect_from_observations(
        self,
        observations: tuple[
            AdjustedTyreObservation,
            ...,
        ],
        *,
        cutoff_seconds: float,
    ) -> TyreCliffDetectionResult:
        """Evaluate one stint using only cutoff-available rows."""

        validate_finite_number(
            "cutoff_seconds",
            cutoff_seconds,
            minimum=0.0,
        )

        available = tuple(
            row for row in observations if row.observation.completed_at_seconds <= cutoff_seconds
        )

        if not available:
            return self.detect(())

        first = available[0]

        for row in available:
            if (
                row.observation.identity != first.observation.identity
                or row.observation.compound != first.observation.compound
            ):
                raise TyreDegradationError("Cliff detection requires one stint.")

            if row.configuration_fingerprint != first.configuration_fingerprint:
                raise TyreDegradationError("Cliff context configuration mismatch.")

            if (
                row.observation.reference_race_lap != first.observation.reference_race_lap
                or row.observation.reference_age_laps != first.observation.reference_age_laps
                or row.observation.reference_lap_time_seconds
                != first.observation.reference_lap_time_seconds
            ):
                raise TyreDegradationError("Cliff reference observation mismatch.")

        for previous, current in itertools.pairwise(available):
            if (
                current.observation.completed_at_seconds
                <= previous.observation.completed_at_seconds
                or current.observation.race_lap <= previous.observation.race_lap
            ):
                raise TyreDegradationError("Cliff observations must be chronological.")

        return self.detect(
            tuple(
                TyreCliffPoint(
                    tyre_age_laps=(row.observation.tyre_age_laps),
                    adjusted_pace_change_seconds=(row.adjusted_pace_change_seconds),
                )
                for row in available
            )
        )

    def assess_piecewise_model(
        self,
        curve: TyreDegradationCurve,
        training_ages: tuple[int, ...],
        *,
        linear_rmse_seconds: float,
        piecewise_rmse_seconds: float,
    ) -> TyreModelCliffAssessment:
        """Assess a fitted breakpoint without claiming validation."""

        config = self.configuration

        if curve.kind != TyreDegradationModelKind.PIECEWISE:
            raise TyreDegradationError("Model cliff assessment requires a piecewise curve.")

        breakpoint = curve.cliff_age_laps

        if breakpoint is None:
            raise TyreDegradationError("Piecewise curve has no breakpoint.")

        for age in training_ages:
            validate_integer(
                "training_age",
                age,
                minimum=1,
            )

        validate_finite_number(
            "linear_rmse_seconds",
            linear_rmse_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "piecewise_rmse_seconds",
            piecewise_rmse_seconds,
            minimum=0.0,
        )

        before = sum(age <= breakpoint for age in training_ages)

        after = len(training_ages) - before

        additional_rate = curve.cliff_rate_seconds_per_lap

        post_cliff_rate = curve.linear_rate_seconds_per_lap + additional_rate

        improvement = (
            1.0 - piecewise_rmse_seconds / linear_rmse_seconds if linear_rmse_seconds > 0 else None
        )

        if (
            before < config.minimum_model_side_observations
            or after < config.minimum_model_side_observations
        ):
            status = TyreCliffEvidenceStatus.UNSUPPORTED_BREAKPOINT

        elif (
            additional_rate < config.minimum_cliff_acceleration
            or post_cliff_rate < config.minimum_cliff_rate
        ):
            status = TyreCliffEvidenceStatus.INSUFFICIENT_ACCELERATION

        elif improvement is None or improvement < config.minimum_model_rmse_improvement_fraction:
            status = TyreCliffEvidenceStatus.INSUFFICIENT_MODEL_IMPROVEMENT

        else:
            status = TyreCliffEvidenceStatus.SUPPORTED

        return TyreModelCliffAssessment(
            breakpoint_age_laps=breakpoint,
            additional_rate_seconds_per_lap=additional_rate,
            post_cliff_rate_seconds_per_lap=post_cliff_rate,
            observations_before_or_at=before,
            observations_after=after,
            rmse_improvement_fraction=improvement,
            evidence_status=status,
            cliff_supported=(status == TyreCliffEvidenceStatus.SUPPORTED),
        )
