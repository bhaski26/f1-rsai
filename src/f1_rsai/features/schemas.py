from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from f1_rsai.data.canonical import QualityFlag

RACE_PACE_FEATURE_SCHEMA_VERSION = "1.0.0"

RACE_PACE_NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "lap_number",
    "current_lap_time_seconds",
    "previous_lap_time_seconds",
    "lap_time_delta_seconds",
    "rolling_mean_3",
    "rolling_mean_5",
    "rolling_median_5",
    "rolling_std_5",
    "personal_best_so_far",
    "delta_to_personal_best",
    "current_position",
    "previous_position",
    "positions_gained",
    "consecutive_history_laps",
)

PositiveFiniteFloat = Annotated[
    float,
    Field(gt=0, allow_inf_nan=False),
]

NonNegativeFiniteFloat = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
]

FiniteFloat = Annotated[
    float,
    Field(allow_inf_nan=False),
]

PositiveInteger = Annotated[
    int,
    Field(ge=1),
]


class FeatureSchemaModel(BaseModel):
    """Base model for race pace feature schemas."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


class RaceDriverIdentity(FeatureSchemaModel):
    """Identify a driver within a particular race."""

    season: int = Field(ge=1950)

    round: PositiveInteger

    driver_id: str = Field(min_length=1)


class RacePaceFeatureRecord(RaceDriverIdentity):
    """Historical features available after a completed lap."""

    feature_schema_version: str = RACE_PACE_FEATURE_SCHEMA_VERSION

    lap_number: PositiveInteger

    current_lap_time_seconds: PositiveFiniteFloat

    previous_lap_time_seconds: PositiveFiniteFloat | None = None

    lap_time_delta_seconds: FiniteFloat | None = None

    rolling_mean_3: PositiveFiniteFloat | None = None

    rolling_mean_5: PositiveFiniteFloat | None = None

    rolling_median_5: PositiveFiniteFloat | None = None

    rolling_std_5: NonNegativeFiniteFloat | None = None

    personal_best_so_far: PositiveFiniteFloat

    delta_to_personal_best: NonNegativeFiniteFloat

    current_position: PositiveInteger | None = None

    previous_position: PositiveInteger | None = None

    positions_gained: int | None = None

    consecutive_history_laps: PositiveInteger

    source: str = Field(min_length=1)

    source_record_id: str = Field(min_length=1)

    retrieved_at: datetime

    quality_flag: QualityFlag = QualityFlag.VALID

    @field_validator("retrieved_at")
    @classmethod
    def validate_retrieved_at(
        cls,
        value: datetime,
    ) -> datetime:
        """Require timezone-aware provenance timestamps."""

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware.")

        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_history_availability(self) -> Self:
        """Validate historical feature availability."""

        if self.consecutive_history_laps > self.lap_number:
            raise ValueError("Consecutive history cannot exceed lap number.")

        if self.consecutive_history_laps < 2:
            if (
                self.previous_lap_time_seconds is not None
                or self.previous_position is not None
                or self.lap_time_delta_seconds is not None
                or self.positions_gained is not None
            ):
                raise ValueError(
                    "Previous-lap features require at least " "two consecutive usable laps."
                )

        elif self.previous_lap_time_seconds is None:
            raise ValueError(
                "Previous lap time is required when at least "
                "two consecutive usable laps are available."
            )

        if self.consecutive_history_laps < 3:
            if self.rolling_mean_3 is not None:
                raise ValueError(
                    "rolling_mean_3 requires at least " "three consecutive usable laps."
                )

        elif self.rolling_mean_3 is None:
            raise ValueError(
                "rolling_mean_3 is required when at least "
                "three consecutive usable laps are available."
            )

        window_five_features = (
            self.rolling_mean_5,
            self.rolling_median_5,
            self.rolling_std_5,
        )

        if self.consecutive_history_laps < 5:
            if any(value is not None for value in window_five_features):
                raise ValueError(
                    "Five-lap rolling features require at least " "five consecutive usable laps."
                )

        elif any(value is None for value in window_five_features):
            raise ValueError(
                "All five-lap rolling features are required "
                "when sufficient history is available."
            )

        return self

    @model_validator(mode="after")
    def validate_lap_time_relationships(self) -> Self:
        """Validate historical lap-time relationships."""

        if self.previous_lap_time_seconds is None:
            if self.lap_time_delta_seconds is not None:
                raise ValueError("Lap-time delta requires a previous lap time.")

        else:
            if self.lap_time_delta_seconds is None:
                raise ValueError(
                    "Lap-time delta is required when the " "previous lap time is available."
                )

            expected_delta = self.current_lap_time_seconds - self.previous_lap_time_seconds

            if not math.isclose(
                self.lap_time_delta_seconds,
                expected_delta,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "Lap-time delta does not match the " "current and previous lap times."
                )

        if self.personal_best_so_far > self.current_lap_time_seconds:
            raise ValueError("Personal best cannot exceed current lap time.")

        if (
            self.previous_lap_time_seconds is not None
            and self.personal_best_so_far > self.previous_lap_time_seconds
        ):
            raise ValueError("Personal best cannot exceed previous lap time.")

        if self.lap_number == 1 and not math.isclose(
            self.personal_best_so_far,
            self.current_lap_time_seconds,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("First-lap personal best must equal current lap time.")

        historical_statistics = (
            self.rolling_mean_3,
            self.rolling_mean_5,
            self.rolling_median_5,
        )

        for value in historical_statistics:
            if (
                value is not None
                and self.personal_best_so_far > value
                and not math.isclose(
                    self.personal_best_so_far,
                    value,
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                )
            ):
                raise ValueError(
                    "Personal best cannot exceed historical " "rolling means or median."
                )

        expected_best_delta = self.current_lap_time_seconds - self.personal_best_so_far

        if not math.isclose(
            self.delta_to_personal_best,
            expected_best_delta,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Delta to personal best does not match " "the current lap time and personal best."
            )

        return self

    @model_validator(mode="after")
    def validate_position_relationships(self) -> Self:
        """Validate position-change feature consistency."""

        if self.current_position is None or self.previous_position is None:
            if self.positions_gained is not None:
                raise ValueError(
                    "Positions gained requires both current " "and previous positions."
                )

            return self

        expected_positions_gained = self.previous_position - self.current_position

        if self.positions_gained != expected_positions_gained:
            raise ValueError("Positions gained does not match " "current and previous positions.")

        return self


class NextLapTarget(RaceDriverIdentity):
    """Observed outcome for a completed target lap."""

    target_lap_number: PositiveInteger

    target_lap_time_seconds: PositiveFiniteFloat

    source: str = Field(min_length=1)

    source_record_id: str = Field(min_length=1)

    retrieved_at: datetime

    quality_flag: QualityFlag = QualityFlag.VALID

    @field_validator("retrieved_at")
    @classmethod
    def validate_retrieved_at(
        cls,
        value: datetime,
    ) -> datetime:
        """Require timezone-aware target provenance."""

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware.")

        return value.astimezone(UTC)


class RacePaceTrainingRecord(FeatureSchemaModel):
    """Associate historical features with the next-lap outcome."""

    features: RacePaceFeatureRecord

    target: NextLapTarget

    @model_validator(mode="after")
    def validate_feature_target_alignment(self) -> Self:
        """Require matching race, driver, and consecutive laps."""

        feature_identity = (
            self.features.season,
            self.features.round,
            self.features.driver_id,
        )

        target_identity = (
            self.target.season,
            self.target.round,
            self.target.driver_id,
        )

        if feature_identity != target_identity:
            raise ValueError("Feature and target race-driver identities must match.")

        if self.target.target_lap_number != self.features.lap_number + 1:
            raise ValueError("Target lap must immediately follow the feature lap.")

        return self
