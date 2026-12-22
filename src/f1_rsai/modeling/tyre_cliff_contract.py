"""Contracts for evidence-gated tyre cliff detection."""

from dataclasses import asdict, dataclass
from enum import StrEnum

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    TyreDegradationRegime,
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)

TYRE_CLIFF_VERSION = "1.0.0"


class TyreCliffEvidenceStatus(StrEnum):
    SUPPORTED = "supported"
    INSUFFICIENT_HISTORY = "insufficient_history"
    DISCONTINUOUS_HISTORY = "discontinuous_history"
    INSUFFICIENT_ACCELERATION = "insufficient_acceleration"
    INSUFFICIENT_PERSISTENCE = "insufficient_persistence"
    UNSUPPORTED_BREAKPOINT = "unsupported_breakpoint"
    INSUFFICIENT_MODEL_IMPROVEMENT = "insufficient_model_improvement"


@dataclass(frozen=True, slots=True)
class TyreCliffConfig:
    historical_window_laps: int = 6
    recent_window_laps: int = 5

    minimum_stable_rate: float = 0.025
    minimum_acceleration_rate: float = 0.075
    minimum_cliff_acceleration: float = 0.15
    minimum_cliff_rate: float = 0.25

    minimum_persistence_intervals: int = 3

    minimum_model_side_observations: int = 10
    minimum_model_rmse_improvement_fraction: float = 0.05

    def __post_init__(self) -> None:
        validate_integer(
            "historical_window_laps",
            self.historical_window_laps,
            minimum=3,
        )

        validate_integer(
            "recent_window_laps",
            self.recent_window_laps,
            minimum=3,
        )

        validate_integer(
            "minimum_persistence_intervals",
            self.minimum_persistence_intervals,
            minimum=2,
        )

        validate_integer(
            "minimum_model_side_observations",
            self.minimum_model_side_observations,
            minimum=2,
        )

        if self.minimum_persistence_intervals >= self.recent_window_laps:
            raise TyreDegradationError("Persistence exceeds recent window capacity.")

        for name in (
            "minimum_stable_rate",
            "minimum_acceleration_rate",
            "minimum_cliff_acceleration",
            "minimum_cliff_rate",
        ):
            value = getattr(self, name)

            validate_finite_number(
                name,
                value,
                minimum=0.0,
            )

            if value == 0:
                raise TyreDegradationError(f"{name} must be positive.")

        if not (
            self.minimum_stable_rate
            < self.minimum_acceleration_rate
            < self.minimum_cliff_acceleration
        ):
            raise TyreDegradationError("Cliff acceleration thresholds must increase.")

        if self.minimum_cliff_rate < self.minimum_cliff_acceleration:
            raise TyreDegradationError("Cliff rate is below acceleration threshold.")

        validate_finite_number(
            "minimum_model_rmse_improvement_fraction",
            self.minimum_model_rmse_improvement_fraction,
            minimum=0.0,
            maximum=1.0,
        )

        if self.minimum_model_rmse_improvement_fraction == 0:
            raise TyreDegradationError("Model improvement threshold must be positive.")

    @property
    def required_history_laps(self) -> int:
        return self.historical_window_laps + self.recent_window_laps

    def payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload["version"] = TYRE_CLIFF_VERSION
        return payload

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreCliffPoint:
    tyre_age_laps: int
    adjusted_pace_change_seconds: float

    def __post_init__(self) -> None:
        validate_integer(
            "tyre_age_laps",
            self.tyre_age_laps,
            minimum=1,
        )

        validate_finite_number(
            "adjusted_pace_change_seconds",
            self.adjusted_pace_change_seconds,
        )

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TyreCliffAssessment:
    regime: TyreDegradationRegime
    evidence_status: TyreCliffEvidenceStatus

    observations_used: int
    cutoff_age_laps: int | None

    historical_rate: float | None
    recent_rate: float | None
    acceleration_rate: float | None

    persistent_intervals: int
    cliff_detected: bool

    def __post_init__(self) -> None:
        if not isinstance(
            self.regime,
            TyreDegradationRegime,
        ):
            raise TyreDegradationError("Invalid degradation regime.")

        if not isinstance(
            self.evidence_status,
            TyreCliffEvidenceStatus,
        ):
            raise TyreDegradationError("Invalid cliff evidence status.")

        validate_integer(
            "observations_used",
            self.observations_used,
        )

        validate_integer(
            "persistent_intervals",
            self.persistent_intervals,
        )

        if self.cutoff_age_laps is not None:
            validate_integer(
                "cutoff_age_laps",
                self.cutoff_age_laps,
                minimum=1,
            )

        if (self.observations_used == 0) != (self.cutoff_age_laps is None):
            raise TyreDegradationError("Cliff cutoff and inventory mismatch.")

        rates = (
            self.historical_rate,
            self.recent_rate,
            self.acceleration_rate,
        )

        if any(rate is None for rate in rates):
            if any(rate is not None for rate in rates):
                raise TyreDegradationError("Cliff rate inventory is incomplete.")

            if self.regime != TyreDegradationRegime.UNKNOWN or self.persistent_intervals != 0:
                raise TyreDegradationError("Missing rates require an unknown regime.")

        else:
            for rate in rates:
                if rate is not None:
                    validate_finite_number(
                        "degradation_rate",
                        rate,
                    )

            historical = self.historical_rate
            recent = self.recent_rate
            acceleration = self.acceleration_rate

            if (
                historical is not None
                and recent is not None
                and acceleration is not None
                and abs(recent - historical - acceleration) > 1e-9
            ):
                raise TyreDegradationError("Acceleration components do not reconcile.")

        if self.persistent_intervals > max(
            0,
            self.observations_used - 1,
        ):
            raise TyreDegradationError("Invalid persistence inventory.")

        if type(self.cliff_detected) is not bool:
            raise TyreDegradationError("Invalid cliff detection flag.")

        if self.cliff_detected != (self.regime == TyreDegradationRegime.CLIFF):
            raise TyreDegradationError("Cliff flag and regime mismatch.")

        if self.cliff_detected and self.evidence_status != TyreCliffEvidenceStatus.SUPPORTED:
            raise TyreDegradationError("Detected cliff requires supporting evidence.")

    def payload(self) -> dict[str, object]:
        payload = asdict(self)

        payload["regime"] = self.regime.value
        payload["evidence_status"] = self.evidence_status.value

        payload["physical_tyre_failure_established"] = False

        return payload


@dataclass(frozen=True, slots=True)
class TyreModelCliffAssessment:
    breakpoint_age_laps: float
    additional_rate_seconds_per_lap: float
    post_cliff_rate_seconds_per_lap: float

    observations_before_or_at: int
    observations_after: int

    rmse_improvement_fraction: float | None

    evidence_status: TyreCliffEvidenceStatus
    cliff_supported: bool

    def __post_init__(self) -> None:
        for name in (
            "breakpoint_age_laps",
            "additional_rate_seconds_per_lap",
            "post_cliff_rate_seconds_per_lap",
        ):
            validate_finite_number(
                name,
                getattr(self, name),
                minimum=0.0,
            )

        if self.post_cliff_rate_seconds_per_lap < self.additional_rate_seconds_per_lap:
            raise TyreDegradationError("Post-cliff rate is inconsistent.")

        validate_integer(
            "observations_before_or_at",
            self.observations_before_or_at,
        )

        validate_integer(
            "observations_after",
            self.observations_after,
        )

        if self.rmse_improvement_fraction is not None:
            validate_finite_number(
                "rmse_improvement_fraction",
                self.rmse_improvement_fraction,
                maximum=1.0,
            )

        if not isinstance(
            self.evidence_status,
            TyreCliffEvidenceStatus,
        ):
            raise TyreDegradationError("Invalid model cliff evidence status.")

        if type(self.cliff_supported) is not bool:
            raise TyreDegradationError("Invalid model cliff support flag.")

        if self.cliff_supported != (self.evidence_status == TyreCliffEvidenceStatus.SUPPORTED):
            raise TyreDegradationError("Model cliff evidence and support mismatch.")

    def payload(self) -> dict[str, object]:
        payload = asdict(self)

        payload["evidence_status"] = self.evidence_status.value

        payload["metrics_scope"] = "training_only"
        payload["historically_validated"] = False

        return payload
