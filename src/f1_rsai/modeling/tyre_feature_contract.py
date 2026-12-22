from __future__ import annotations

from dataclasses import dataclass

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreStintIdentity,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

TYRE_FEATURE_VERSION = "1.0.0"

TYRE_FEATURE_NAMES = (
    "reference_tyre_age_laps",
    "current_tyre_age_laps",
    "target_tyre_age_laps",
    "target_age_since_reference",
    "reference_lap_time_seconds",
    "current_lap_time_seconds",
    "current_pace_change_seconds",
    "previous_lap_time_seconds",
    "rolling_mean_3_seconds",
    "rolling_mean_5_seconds",
    "rolling_std_5_seconds",
    "observed_history_laps",
    "consecutive_history_laps",
    "current_race_lap",
    "target_race_lap",
    "current_position",
    "session_elapsed_seconds",
    "compound_soft",
    "compound_medium",
    "compound_hard",
    "compound_intermediate",
    "compound_wet",
)


@dataclass(frozen=True, slots=True)
class TyreFeatureConfig:
    minimum_history_laps: int = 1

    def __post_init__(self) -> None:
        validate_integer(
            "minimum_history_laps",
            self.minimum_history_laps,
            minimum=1,
        )

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_FEATURE_VERSION,
            "minimum_history_laps": self.minimum_history_laps,
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreFeatures:
    compound: TyreDegradationCompound

    reference_tyre_age_laps: int
    current_tyre_age_laps: int
    target_tyre_age_laps: int

    reference_lap_time_seconds: float
    current_lap_time_seconds: float
    previous_lap_time_seconds: float | None

    rolling_mean_3_seconds: float
    rolling_mean_5_seconds: float
    rolling_std_5_seconds: float

    observed_history_laps: int
    consecutive_history_laps: int

    current_race_lap: int
    target_race_lap: int

    current_position: int | None
    session_elapsed_seconds: float

    def __post_init__(self) -> None:
        if (
            not isinstance(
                self.compound,
                TyreDegradationCompound,
            )
            or self.compound is TyreDegradationCompound.UNKNOWN
        ):
            raise TyreDegradationError("Features require a known compound.")

        for name in (
            "reference_tyre_age_laps",
            "current_tyre_age_laps",
            "target_tyre_age_laps",
        ):
            validate_integer(
                name,
                getattr(self, name),
                minimum=0,
            )

        for name in (
            "observed_history_laps",
            "consecutive_history_laps",
            "current_race_lap",
            "target_race_lap",
        ):
            validate_integer(
                name,
                getattr(self, name),
                minimum=1,
            )

        if self.current_tyre_age_laps < self.reference_tyre_age_laps:
            raise TyreDegradationError("Current tyre age precedes reference age.")

        if self.target_tyre_age_laps != self.current_tyre_age_laps + 1:
            raise TyreDegradationError("Target tyre age must be the next age.")

        if self.target_race_lap != self.current_race_lap + 1:
            raise TyreDegradationError("Target must be the next race lap.")

        if self.consecutive_history_laps > self.observed_history_laps:
            raise TyreDegradationError("Consecutive history exceeds observed history.")

        if self.observed_history_laps > (
            self.current_tyre_age_laps - self.reference_tyre_age_laps + 1
        ):
            raise TyreDegradationError("History exceeds elapsed tyre ages.")

        for name in (
            "reference_lap_time_seconds",
            "current_lap_time_seconds",
            "rolling_mean_3_seconds",
            "rolling_mean_5_seconds",
        ):
            value = getattr(self, name)

            validate_finite_number(name, value)

            if value <= 0:
                raise TyreDegradationError(f"{name} must be positive.")

        if self.previous_lap_time_seconds is not None:
            validate_finite_number(
                "previous_lap_time_seconds",
                self.previous_lap_time_seconds,
            )

            if self.previous_lap_time_seconds <= 0:
                raise TyreDegradationError("Previous lap time must be positive.")

        if self.consecutive_history_laps == 1:
            if self.previous_lap_time_seconds is not None:
                raise TyreDegradationError("Previous lap requires consecutive history.")

        elif self.previous_lap_time_seconds is None:
            raise TyreDegradationError("Consecutive history requires a previous lap.")

        validate_finite_number(
            "rolling_std_5_seconds",
            self.rolling_std_5_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "session_elapsed_seconds",
            self.session_elapsed_seconds,
            minimum=0.0,
        )

        if self.current_position is not None:
            validate_integer(
                "current_position",
                self.current_position,
                minimum=1,
            )

    @property
    def target_age_since_reference(self) -> int:
        return self.target_tyre_age_laps - self.reference_tyre_age_laps

    @property
    def current_pace_change_seconds(self) -> float:
        return self.current_lap_time_seconds - self.reference_lap_time_seconds

    def predictors(self) -> dict[str, int | float | None]:
        return {
            "reference_tyre_age_laps": (self.reference_tyre_age_laps),
            "current_tyre_age_laps": (self.current_tyre_age_laps),
            "target_tyre_age_laps": (self.target_tyre_age_laps),
            "target_age_since_reference": (self.target_age_since_reference),
            "reference_lap_time_seconds": (self.reference_lap_time_seconds),
            "current_lap_time_seconds": (self.current_lap_time_seconds),
            "current_pace_change_seconds": (self.current_pace_change_seconds),
            "previous_lap_time_seconds": (self.previous_lap_time_seconds),
            "rolling_mean_3_seconds": (self.rolling_mean_3_seconds),
            "rolling_mean_5_seconds": (self.rolling_mean_5_seconds),
            "rolling_std_5_seconds": (self.rolling_std_5_seconds),
            "observed_history_laps": (self.observed_history_laps),
            "consecutive_history_laps": (self.consecutive_history_laps),
            "current_race_lap": self.current_race_lap,
            "target_race_lap": self.target_race_lap,
            "current_position": self.current_position,
            "session_elapsed_seconds": (self.session_elapsed_seconds),
            "compound_soft": int(self.compound is TyreDegradationCompound.SOFT),
            "compound_medium": int(self.compound is TyreDegradationCompound.MEDIUM),
            "compound_hard": int(self.compound is TyreDegradationCompound.HARD),
            "compound_intermediate": int(self.compound is TyreDegradationCompound.INTERMEDIATE),
            "compound_wet": int(self.compound is TyreDegradationCompound.WET),
        }

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "predictors": self.predictors(),
        }


@dataclass(frozen=True, slots=True)
class TyreFeatureRow:
    identity: TyreStintIdentity
    reference_race_lap: int
    reference_completed_at_seconds: float
    prediction_at_seconds: float
    features: TyreFeatures

    def __post_init__(self) -> None:
        validate_integer(
            "reference_race_lap",
            self.reference_race_lap,
            minimum=1,
        )

        validate_finite_number(
            "reference_completed_at_seconds",
            self.reference_completed_at_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "prediction_at_seconds",
            self.prediction_at_seconds,
            minimum=0.0,
        )

        if self.reference_race_lap > self.features.current_race_lap:
            raise TyreDegradationError("Reference lap follows current lap.")

        if self.reference_completed_at_seconds > self.prediction_at_seconds:
            raise TyreDegradationError("Reference observation follows prediction cutoff.")

        if self.features.session_elapsed_seconds != self.prediction_at_seconds:
            raise TyreDegradationError("Feature and prediction cutoffs differ.")

        if (
            self.features.current_tyre_age_laps - self.features.reference_tyre_age_laps
            != self.features.current_race_lap - self.reference_race_lap
        ):
            raise TyreDegradationError("Reference age and race lap progression differ.")

    @property
    def row_key(self) -> tuple[int, int, str, int, int]:
        return (
            self.identity.season,
            self.identity.round_number,
            self.identity.driver_id,
            self.identity.stint_number,
            self.features.current_race_lap,
        )

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity.payload(),
            "reference_race_lap": self.reference_race_lap,
            "reference_completed_at_seconds": (self.reference_completed_at_seconds),
            "prediction_at_seconds": self.prediction_at_seconds,
            "features": self.features.payload(),
        }


@dataclass(frozen=True, slots=True)
class TyreTrainingRow:
    feature_row: TyreFeatureRow
    target_lap_time_seconds: float
    target_completed_at_seconds: float

    def __post_init__(self) -> None:
        validate_finite_number(
            "target_lap_time_seconds",
            self.target_lap_time_seconds,
        )

        if self.target_lap_time_seconds <= 0:
            raise TyreDegradationError("Target lap time must be positive.")

        validate_finite_number(
            "target_completed_at_seconds",
            self.target_completed_at_seconds,
            minimum=0.0,
        )

        if self.target_completed_at_seconds <= self.feature_row.prediction_at_seconds:
            raise TyreDegradationError("Target must follow prediction cutoff.")

    @property
    def target_pace_change_seconds(self) -> float:
        return self.target_lap_time_seconds - self.feature_row.features.reference_lap_time_seconds

    @property
    def next_lap_delta_seconds(self) -> float:
        return self.target_lap_time_seconds - self.feature_row.features.current_lap_time_seconds

    def payload(self) -> dict[str, object]:
        return {
            "feature_row": self.feature_row.payload(),
            "target_lap_time_seconds": self.target_lap_time_seconds,
            "target_completed_at_seconds": (self.target_completed_at_seconds),
            "target_pace_change_seconds": (self.target_pace_change_seconds),
            "next_lap_delta_seconds": self.next_lap_delta_seconds,
        }


@dataclass(frozen=True, slots=True)
class TyrePaceObservation:
    identity: TyreStintIdentity
    compound: TyreDegradationCompound

    reference_race_lap: int
    race_lap: int

    reference_age_laps: int
    tyre_age_laps: int

    reference_lap_time_seconds: float
    lap_time_seconds: float

    reference_completed_at_seconds: float
    completed_at_seconds: float

    def __post_init__(self) -> None:
        if (
            not isinstance(
                self.compound,
                TyreDegradationCompound,
            )
            or self.compound is TyreDegradationCompound.UNKNOWN
        ):
            raise TyreDegradationError("Pace observation requires a known compound.")

        for name in ("reference_race_lap", "race_lap"):
            validate_integer(
                name,
                getattr(self, name),
                minimum=1,
            )

        for name in ("reference_age_laps", "tyre_age_laps"):
            validate_integer(
                name,
                getattr(self, name),
                minimum=0,
            )

        if self.race_lap < self.reference_race_lap:
            raise TyreDegradationError("Observation precedes reference lap.")

        if self.tyre_age_laps < self.reference_age_laps:
            raise TyreDegradationError("Observation precedes reference tyre age.")

        if self.tyre_age_laps - self.reference_age_laps != self.race_lap - self.reference_race_lap:
            raise TyreDegradationError("Age and lap progression differ.")

        for name in (
            "reference_lap_time_seconds",
            "lap_time_seconds",
        ):
            value = getattr(self, name)

            validate_finite_number(name, value)

            if value <= 0:
                raise TyreDegradationError(f"{name} must be positive.")

        for name in (
            "reference_completed_at_seconds",
            "completed_at_seconds",
        ):
            validate_finite_number(
                name,
                getattr(self, name),
                minimum=0.0,
            )

        if self.race_lap == self.reference_race_lap:
            if (
                self.completed_at_seconds != self.reference_completed_at_seconds
                or self.lap_time_seconds != self.reference_lap_time_seconds
            ):
                raise TyreDegradationError("Reference observation is inconsistent.")

        elif self.completed_at_seconds <= self.reference_completed_at_seconds:
            raise TyreDegradationError("Observation completion must follow reference.")

    @property
    def age_since_reference(self) -> int:
        return self.tyre_age_laps - self.reference_age_laps

    @property
    def observed_pace_change_seconds(self) -> float:
        return self.lap_time_seconds - self.reference_lap_time_seconds

    @property
    def row_key(self) -> tuple[int, int, str, int, int]:
        return (
            self.identity.season,
            self.identity.round_number,
            self.identity.driver_id,
            self.identity.stint_number,
            self.race_lap,
        )

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity.payload(),
            "compound": self.compound.value,
            "reference_race_lap": self.reference_race_lap,
            "race_lap": self.race_lap,
            "reference_age_laps": self.reference_age_laps,
            "tyre_age_laps": self.tyre_age_laps,
            "reference_lap_time_seconds": (self.reference_lap_time_seconds),
            "lap_time_seconds": self.lap_time_seconds,
            "reference_completed_at_seconds": (self.reference_completed_at_seconds),
            "completed_at_seconds": self.completed_at_seconds,
            "age_since_reference": self.age_since_reference,
            "observed_pace_change_seconds": (self.observed_pace_change_seconds),
        }


@dataclass(frozen=True, slots=True)
class TyreFeatureDataset:
    source_dataset_fingerprint: str
    extraction_fingerprint: str
    configuration_fingerprint: str

    observations: tuple[TyrePaceObservation, ...]
    feature_rows: tuple[TyreFeatureRow, ...]
    training_rows: tuple[TyreTrainingRow, ...]

    def __post_init__(self) -> None:
        for name in (
            "source_dataset_fingerprint",
            "extraction_fingerprint",
            "configuration_fingerprint",
        ):
            validate_digest(name, getattr(self, name))

        observation_index = {row.row_key: row for row in self.observations}

        feature_index = {row.row_key: row for row in self.feature_rows}

        if len(observation_index) != len(self.observations):
            raise TyreDegradationError("Duplicate pace observation identity.")

        if len(feature_index) != len(self.feature_rows):
            raise TyreDegradationError("Duplicate feature identity.")

        training_keys = [row.feature_row.row_key for row in self.training_rows]

        if len(training_keys) != len(set(training_keys)):
            raise TyreDegradationError("Duplicate training identity.")

        for feature in self.feature_rows:
            source = observation_index.get(feature.row_key)

            if source is None:
                raise TyreDegradationError("Feature has no source observation.")

            values = feature.features

            if (
                source.compound != values.compound
                or source.tyre_age_laps != values.current_tyre_age_laps
                or source.reference_age_laps != values.reference_tyre_age_laps
                or source.lap_time_seconds != values.current_lap_time_seconds
                or source.reference_lap_time_seconds != values.reference_lap_time_seconds
                or source.completed_at_seconds != feature.prediction_at_seconds
                or source.reference_race_lap != feature.reference_race_lap
                or source.reference_completed_at_seconds != feature.reference_completed_at_seconds
            ):
                raise TyreDegradationError("Feature does not match source observation.")

        for training in self.training_rows:
            feature = training.feature_row

            if feature_index.get(feature.row_key) != feature:
                raise TyreDegradationError("Training feature is not in feature inventory.")

            target_key = (
                feature.identity.season,
                feature.identity.round_number,
                feature.identity.driver_id,
                feature.identity.stint_number,
                feature.features.target_race_lap,
            )

            target = observation_index.get(target_key)

            if target is None:
                raise TyreDegradationError("Training target has no source observation.")

            if (
                target.lap_time_seconds != training.target_lap_time_seconds
                or target.completed_at_seconds != training.target_completed_at_seconds
                or target.tyre_age_laps != feature.features.target_tyre_age_laps
                or target.compound != feature.features.compound
            ):
                raise TyreDegradationError("Training target does not match source observation.")

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    @property
    def feature_count(self) -> int:
        return len(self.feature_rows)

    @property
    def training_count(self) -> int:
        return len(self.training_rows)

    @property
    def stint_count(self) -> int:
        return len({row.identity.stint_key for row in self.observations})

    @property
    def race_count(self) -> int:
        return len({row.identity.race_key for row in self.observations})

    def summary(self) -> dict[str, object]:
        return {
            "observations": self.observation_count,
            "feature_rows": self.feature_count,
            "training_rows": self.training_count,
            "stints": self.stint_count,
            "races": self.race_count,
            "predictors": len(TYRE_FEATURE_NAMES),
            "negative_pace_changes": sum(
                row.observed_pace_change_seconds < 0 for row in self.observations
            ),
            "positive_pace_changes": sum(
                row.observed_pace_change_seconds > 0 for row in self.observations
            ),
            "zero_pace_changes": sum(
                row.observed_pace_change_seconds == 0 for row in self.observations
            ),
        }

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_FEATURE_VERSION,
            "source_dataset_fingerprint": (self.source_dataset_fingerprint),
            "extraction_fingerprint": self.extraction_fingerprint,
            "configuration_fingerprint": (self.configuration_fingerprint),
            "feature_names": list(TYRE_FEATURE_NAMES),
            "observations": [row.payload() for row in self.observations],
            "feature_rows": [row.payload() for row in self.feature_rows],
            "training_rows": [row.payload() for row in self.training_rows],
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
