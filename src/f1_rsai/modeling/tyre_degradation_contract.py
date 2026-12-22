from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum

TYRE_DEGRADATION_VERSION = "1.0.0"


class TyreDegradationError(ValueError):
    """Raised when a tyre degradation contract is violated."""


class TyreDegradationModelKind(StrEnum):
    LINEAR = "linear"
    QUADRATIC = "quadratic"
    EXPONENTIAL = "exponential"
    PIECEWISE = "piecewise"


class TyreDegradationCompound(StrEnum):
    SOFT = "soft"
    MEDIUM = "medium"
    HARD = "hard"
    INTERMEDIATE = "intermediate"
    WET = "wet"
    UNKNOWN = "unknown"


class TyreDegradationEvidenceKind(StrEnum):
    SYNTHETIC = "synthetic"
    HISTORICAL = "historical"


class TyreDegradationRegime(StrEnum):
    STABLE = "stable"
    DEGRADING = "degrading"
    ACCELERATED = "accelerated"
    CLIFF = "cliff"
    UNKNOWN = "unknown"


DRY_TYRE_COMPOUNDS = frozenset(
    {
        TyreDegradationCompound.SOFT,
        TyreDegradationCompound.MEDIUM,
        TyreDegradationCompound.HARD,
    }
)


WET_TYRE_COMPOUNDS = frozenset(
    {
        TyreDegradationCompound.INTERMEDIATE,
        TyreDegradationCompound.WET,
    }
)


def validate_finite_number(
    name: str,
    value: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> None:
    if type(value) not in (int, float):
        raise TyreDegradationError(f"{name} must be a real number.")

    if not math.isfinite(value):
        raise TyreDegradationError(f"{name} must be finite.")

    if minimum is not None and value < minimum:
        raise TyreDegradationError(f"{name} must be at least {minimum}.")

    if maximum is not None and value > maximum:
        raise TyreDegradationError(f"{name} must not exceed {maximum}.")


def validate_integer(
    name: str,
    value: int,
    *,
    minimum: int = 0,
) -> None:
    if type(value) is not int:
        raise TyreDegradationError(f"{name} must be an integer.")

    if value < minimum:
        raise TyreDegradationError(f"{name} must be at least {minimum}.")


def validate_digest(
    name: str,
    value: str,
) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise TyreDegradationError(f"{name} must be a lowercase SHA-256 digest.")


def degradation_fingerprint(
    payload: dict[str, object],
) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class TyreStintIdentity:
    season: int
    round_number: int
    driver_id: str
    stint_number: int

    def __post_init__(self) -> None:
        validate_integer(
            "season",
            self.season,
            minimum=1950,
        )

        validate_integer(
            "round_number",
            self.round_number,
            minimum=1,
        )

        validate_integer(
            "stint_number",
            self.stint_number,
            minimum=1,
        )

        if (
            not isinstance(self.driver_id, str)
            or not self.driver_id.strip()
            or self.driver_id != self.driver_id.strip()
        ):
            raise TyreDegradationError("driver_id must be a nonempty canonical identifier.")

    @property
    def race_key(self) -> tuple[int, int]:
        return self.season, self.round_number

    @property
    def stint_key(self) -> tuple[int, int, str, int]:
        return (
            self.season,
            self.round_number,
            self.driver_id,
            self.stint_number,
        )

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TyreDegradationConfig:
    model_kind: TyreDegradationModelKind = TyreDegradationModelKind.LINEAR

    minimum_stint_laps: int = 5
    minimum_training_stints: int = 5
    minimum_training_races: int = 3
    maximum_prediction_age_laps: float = 80.0
    maximum_degradation_seconds: float = 30.0
    allow_extrapolation: bool = False
    include_wet_compounds: bool = False
    race_balanced_weights: bool = True
    random_state: int = 42

    def __post_init__(self) -> None:
        if not isinstance(
            self.model_kind,
            TyreDegradationModelKind,
        ):
            raise TyreDegradationError("Invalid tyre degradation model kind.")

        validate_integer(
            "minimum_stint_laps",
            self.minimum_stint_laps,
            minimum=2,
        )

        validate_integer(
            "minimum_training_stints",
            self.minimum_training_stints,
            minimum=1,
        )

        validate_integer(
            "minimum_training_races",
            self.minimum_training_races,
            minimum=1,
        )

        validate_integer(
            "random_state",
            self.random_state,
        )

        if self.random_state > 2**32 - 1:
            raise TyreDegradationError("random_state exceeds the supported range.")

        validate_finite_number(
            "maximum_prediction_age_laps",
            self.maximum_prediction_age_laps,
            minimum=1.0,
        )

        validate_finite_number(
            "maximum_degradation_seconds",
            self.maximum_degradation_seconds,
            minimum=0.001,
        )

        if self.minimum_training_stints < self.minimum_training_races:
            raise TyreDegradationError(
                "Training stint count cannot be smaller " "than training race count."
            )

        for name in (
            "allow_extrapolation",
            "include_wet_compounds",
            "race_balanced_weights",
        ):
            if type(getattr(self, name)) is not bool:
                raise TyreDegradationError(f"{name} must be a boolean.")

    @property
    def eligible_compounds(
        self,
    ) -> frozenset[TyreDegradationCompound]:
        if self.include_wet_compounds:
            return DRY_TYRE_COMPOUNDS | WET_TYRE_COMPOUNDS

        return DRY_TYRE_COMPOUNDS

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_DEGRADATION_VERSION,
            **asdict(self),
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreDegradationCurve:
    kind: TyreDegradationModelKind

    linear_rate_seconds_per_lap: float = 0.0
    quadratic_rate_seconds_per_lap_squared: float = 0.0

    exponential_scale_seconds: float = 0.0
    exponential_growth_per_lap: float = 0.0

    cliff_age_laps: float | None = None
    cliff_rate_seconds_per_lap: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(
            self.kind,
            TyreDegradationModelKind,
        ):
            raise TyreDegradationError("Invalid degradation curve kind.")

        for name in (
            "linear_rate_seconds_per_lap",
            "quadratic_rate_seconds_per_lap_squared",
            "exponential_scale_seconds",
            "exponential_growth_per_lap",
            "cliff_rate_seconds_per_lap",
        ):
            validate_finite_number(
                name,
                getattr(self, name),
                minimum=0.0,
            )

        if self.cliff_age_laps is not None:
            validate_finite_number(
                "cliff_age_laps",
                self.cliff_age_laps,
                minimum=0.0,
            )

        if (
            self.kind != TyreDegradationModelKind.QUADRATIC
            and self.quadratic_rate_seconds_per_lap_squared != 0
        ):
            raise TyreDegradationError("Quadratic coefficients require a quadratic curve.")

        if self.kind != TyreDegradationModelKind.EXPONENTIAL:
            if self.exponential_scale_seconds != 0 or self.exponential_growth_per_lap != 0:
                raise TyreDegradationError(
                    "Exponential coefficients require an " "exponential curve."
                )

        elif self.linear_rate_seconds_per_lap != 0:
            raise TyreDegradationError("Exponential curves cannot contain a linear term.")

        if self.kind == TyreDegradationModelKind.PIECEWISE:
            if self.cliff_age_laps is None:
                raise TyreDegradationError("Piecewise curves require a cliff age.")

        elif self.cliff_age_laps is not None or self.cliff_rate_seconds_per_lap != 0:
            raise TyreDegradationError("Cliff coefficients require a piecewise curve.")

    def payload(self) -> dict[str, object]:
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreDegradationPrediction:
    tyre_age_laps: float
    reference_age_laps: float
    degradation_seconds: float
    marginal_rate_seconds_per_lap: float
    extrapolated: bool
    curve_fingerprint: str

    def __post_init__(self) -> None:
        for name in (
            "tyre_age_laps",
            "reference_age_laps",
            "degradation_seconds",
            "marginal_rate_seconds_per_lap",
        ):
            validate_finite_number(
                name,
                getattr(self, name),
                minimum=0.0,
            )

        if self.tyre_age_laps < self.reference_age_laps:
            raise TyreDegradationError("Prediction age precedes reference age.")

        if self.tyre_age_laps == self.reference_age_laps and self.degradation_seconds != 0:
            raise TyreDegradationError("Degradation must be zero at the reference age.")

        if type(self.extrapolated) is not bool:
            raise TyreDegradationError("extrapolated must be a boolean.")

        validate_digest(
            "curve_fingerprint",
            self.curve_fingerprint,
        )

    def payload(self) -> dict[str, object]:
        return asdict(self)
