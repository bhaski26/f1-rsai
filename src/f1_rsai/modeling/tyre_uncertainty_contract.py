"""Contracts for race-grouped tyre degradation uncertainty."""

from dataclasses import asdict, dataclass
from enum import StrEnum
from math import ceil

from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

TYRE_UNCERTAINTY_VERSION = "1.0.0"


class TyreUncertaintyStatus(StrEnum):
    CALIBRATED = "calibrated"
    POOLED_FALLBACK = "pooled_fallback"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class TyreUncertaintyConfig:
    miscoverage: float = 0.1
    minimum_calibration_races: int = 10
    minimum_calibration_observations: int = 100
    allow_pooled_fallback: bool = True

    def __post_init__(self) -> None:
        validate_finite_number(
            "miscoverage",
            self.miscoverage,
            minimum=0.0,
            maximum=1.0,
        )

        if not 0 < self.miscoverage < 1:
            raise TyreDegradationError("Miscoverage must be strictly between zero and one.")

        validate_integer(
            "minimum_calibration_races",
            self.minimum_calibration_races,
            minimum=2,
        )

        validate_integer(
            "minimum_calibration_observations",
            self.minimum_calibration_observations,
            minimum=2,
        )

        if type(self.allow_pooled_fallback) is not bool:
            raise TyreDegradationError("Pooled fallback must be boolean.")

    @property
    def nominal_coverage(self) -> float:
        return 1.0 - self.miscoverage

    def conformal_rank(self, race_count: int) -> int:
        validate_integer(
            "race_count",
            race_count,
        )

        return ceil((race_count + 1) * self.nominal_coverage)

    def payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload["version"] = TYRE_UNCERTAINTY_VERSION
        payload["score_method"] = "race_maximum_absolute_residual"
        return payload

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreCalibrationObservation:
    season: int
    round_number: int
    driver_id: str
    stint_number: int
    race_lap: int

    compound: TyreDegradationCompound

    observed_degradation_seconds: float
    predicted_degradation_seconds: float

    model_fingerprint: str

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

        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        if (
            not isinstance(self.driver_id, str)
            or not self.driver_id.strip()
            or self.driver_id != self.driver_id.strip()
        ):
            raise TyreDegradationError("Invalid calibration driver identifier.")

        if (
            not isinstance(
                self.compound,
                TyreDegradationCompound,
            )
            or self.compound not in DRY_TYRE_COMPOUNDS
        ):
            raise TyreDegradationError("Calibration requires a supported dry compound.")

        validate_finite_number(
            "observed_degradation_seconds",
            self.observed_degradation_seconds,
        )

        validate_finite_number(
            "predicted_degradation_seconds",
            self.predicted_degradation_seconds,
            minimum=0.0,
        )

        validate_digest(
            "model_fingerprint",
            self.model_fingerprint,
        )

        validate_finite_number(
            "absolute_residual_seconds",
            self.absolute_residual_seconds,
            minimum=0.0,
        )

    @property
    def race_key(self) -> tuple[int, int]:
        return self.season, self.round_number

    @property
    def row_key(self) -> tuple[int, int, str, int, int]:
        return (
            self.season,
            self.round_number,
            self.driver_id,
            self.stint_number,
            self.race_lap,
        )

    @property
    def absolute_residual_seconds(self) -> float:
        return abs(self.observed_degradation_seconds - self.predicted_degradation_seconds)

    def payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload["compound"] = self.compound.value
        return payload


@dataclass(frozen=True, slots=True)
class TyreCalibrationDataset:
    model_fingerprint: str
    source_dataset_fingerprint: str

    training_races: tuple[tuple[int, int], ...]
    observations: tuple[TyreCalibrationObservation, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "model_fingerprint",
            self.model_fingerprint,
        )

        validate_digest(
            "source_dataset_fingerprint",
            self.source_dataset_fingerprint,
        )

        if not self.training_races:
            raise TyreDegradationError("Calibration requires training race provenance.")

        for season, round_number in self.training_races:
            validate_integer(
                "training_season",
                season,
                minimum=1950,
            )

            validate_integer(
                "training_round",
                round_number,
                minimum=1,
            )

        if self.training_races != tuple(sorted(set(self.training_races))):
            raise TyreDegradationError("Training races must be unique and ordered.")

        keys = tuple(row.row_key for row in self.observations)

        if keys != tuple(sorted(set(keys))):
            raise TyreDegradationError("Calibration rows must be unique and ordered.")

        for row in self.observations:
            if row.model_fingerprint != self.model_fingerprint:
                raise TyreDegradationError("Calibration model fingerprint mismatch.")

            if row.race_key in self.training_races:
                raise TyreDegradationError("Training and calibration races overlap.")

            if row.race_key <= self.training_races[-1]:
                raise TyreDegradationError("Calibration races must follow training races.")

    @property
    def calibration_races(self) -> tuple[tuple[int, int], ...]:
        return tuple(sorted({row.race_key for row in self.observations}))

    @property
    def race_count(self) -> int:
        return len(self.calibration_races)

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_UNCERTAINTY_VERSION,
            "model_fingerprint": self.model_fingerprint,
            "source_dataset_fingerprint": (self.source_dataset_fingerprint),
            "training_races": [list(key) for key in self.training_races],
            "observations": [row.payload() for row in self.observations],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreRaceCalibrationScore:
    season: int
    round_number: int
    observation_count: int
    maximum_absolute_residual_seconds: float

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
            "observation_count",
            self.observation_count,
            minimum=1,
        )

        validate_finite_number(
            "maximum_absolute_residual_seconds",
            self.maximum_absolute_residual_seconds,
            minimum=0.0,
        )

    @property
    def race_key(self) -> tuple[int, int]:
        return self.season, self.round_number

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TyreCalibrationEstimate:
    compound: TyreDegradationCompound | None

    status: TyreUncertaintyStatus

    local_scores: tuple[TyreRaceCalibrationScore, ...]
    effective_scores: tuple[TyreRaceCalibrationScore, ...]

    conformal_rank: int
    radius_seconds: float | None

    def __post_init__(self) -> None:
        if self.compound is not None and (
            not isinstance(
                self.compound,
                TyreDegradationCompound,
            )
            or self.compound not in DRY_TYRE_COMPOUNDS
        ):
            raise TyreDegradationError("Invalid calibration compound.")

        if not isinstance(
            self.status,
            TyreUncertaintyStatus,
        ):
            raise TyreDegradationError("Invalid uncertainty status.")

        validate_integer(
            "conformal_rank",
            self.conformal_rank,
            minimum=1,
        )

        for scores in (
            self.local_scores,
            self.effective_scores,
        ):
            keys = tuple(score.race_key for score in scores)

            if keys != tuple(sorted(set(keys))):
                raise TyreDegradationError("Calibration scores must be unique and ordered.")

        if self.status == TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE:
            if self.radius_seconds is not None or self.effective_scores:
                raise TyreDegradationError("Insufficient evidence cannot provide a radius.")

        else:
            if self.radius_seconds is None:
                raise TyreDegradationError("Calibrated estimate requires a radius.")

            validate_finite_number(
                "radius_seconds",
                self.radius_seconds,
                minimum=0.0,
            )

            if self.conformal_rank > len(self.effective_scores):
                raise TyreDegradationError("Conformal rank exceeds calibration evidence.")

            ordered = sorted(
                score.maximum_absolute_residual_seconds for score in self.effective_scores
            )

            if self.radius_seconds != ordered[self.conformal_rank - 1]:
                raise TyreDegradationError("Conformal radius does not match race scores.")

        if (
            self.status == TyreUncertaintyStatus.CALIBRATED
            and self.local_scores != self.effective_scores
        ):
            raise TyreDegradationError("Local calibration score mismatch.")

        if self.compound is None and self.status == TyreUncertaintyStatus.POOLED_FALLBACK:
            raise TyreDegradationError("Pooled calibration cannot use pooled fallback.")

    @property
    def local_race_count(self) -> int:
        return len(self.local_scores)

    @property
    def local_observation_count(self) -> int:
        return sum(score.observation_count for score in self.local_scores)

    @property
    def effective_race_count(self) -> int:
        return len(self.effective_scores)

    @property
    def effective_observation_count(self) -> int:
        return sum(score.observation_count for score in self.effective_scores)

    def payload(self) -> dict[str, object]:
        return {
            "compound": (self.compound.value if self.compound is not None else None),
            "status": self.status.value,
            "local_scores": [score.payload() for score in self.local_scores],
            "effective_scores": [score.payload() for score in self.effective_scores],
            "conformal_rank": self.conformal_rank,
            "radius_seconds": self.radius_seconds,
            "local_race_count": self.local_race_count,
            "local_observation_count": (self.local_observation_count),
            "effective_race_count": self.effective_race_count,
            "effective_observation_count": (self.effective_observation_count),
        }
