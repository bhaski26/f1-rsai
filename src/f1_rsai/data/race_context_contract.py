from __future__ import annotations

from typing import Annotated

from pydantic import Field, model_validator

from f1_rsai.data.canonical_race import (
    CanonicalRaceModel,
    SessionIdentity,
    TyreCompound,
)

RACE_CONTEXT_FEATURE_VERSION = "1.0.0"

FiniteFloat = Annotated[
    float,
    Field(allow_inf_nan=False),
]

PositiveFloat = Annotated[
    float,
    Field(gt=0, allow_inf_nan=False),
]

NonNegativeFloat = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
]

PositiveInt = Annotated[
    int,
    Field(strict=True, ge=1),
]

NonNegativeInt = Annotated[
    int,
    Field(strict=True, ge=0),
]


RACE_CONTEXT_FEATURE_NAMES = (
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
    "consecutive_history_laps",
    "current_position",
    "previous_position",
    "positions_gained",
    "stint_number",
    "tyre_age_laps",
    "observed_stint_laps",
    "compound_soft",
    "compound_medium",
    "compound_hard",
    "compound_intermediate",
    "compound_wet",
    "compound_unknown",
    "fresh_tyre",
    "current_pit_lap",
    "previous_pit_lap",
    "observed_pit_entries",
    "laps_since_pit_entry",
    "track_status_green",
    "track_status_yellow",
    "track_status_safety_car",
    "track_status_virtual_safety_car",
    "track_status_red",
    "track_status_unknown",
    "air_temperature_celsius",
    "track_temperature_celsius",
    "humidity_percent",
    "pressure_hpa",
    "rainfall",
    "wind_speed_mps",
    "wind_direction_sin",
    "wind_direction_cos",
    "weather_age_seconds",
    "session_elapsed_seconds",
    "scheduled_race_progress",
)


class RaceContextFeatures(CanonicalRaceModel):
    lap_number: PositiveInt

    current_lap_time_seconds: PositiveFloat

    previous_lap_time_seconds: PositiveFloat | None = None
    lap_time_delta_seconds: FiniteFloat | None = None

    rolling_mean_3: PositiveFloat | None = None
    rolling_mean_5: PositiveFloat | None = None
    rolling_median_5: PositiveFloat | None = None
    rolling_std_5: NonNegativeFloat | None = None

    personal_best_so_far: PositiveFloat
    delta_to_person_best: NonNegativeFloat = Field(serialization_alias="delta_to_personal_best")

    consecutive_history_laps: PositiveInt

    current_position: PositiveInt | None = None
    previous_position: PositiveInt | None = None
    positions_gained: int | None = None

    stint_number: PositiveInt | None = None
    tyre_age_laps: NonNegativeInt | None = None
    observed_stint_laps: PositiveInt | None = None

    compound: TyreCompound

    fresh_tyre: bool | None = None

    current_pit_lap: bool
    previous_pit_lap: bool | None = None

    observed_pit_entries: NonNegativeInt
    laps_since_pit_entry: NonNegativeInt | None = None

    track_status_green: bool
    track_status_yellow: bool
    track_status_safety_car: bool
    track_status_virtual_safety_car: bool
    track_status_red: bool
    track_status_unknown: bool

    air_temperature_celsius: FiniteFloat | None = None
    track_temperature_celsius: FiniteFloat | None = None

    humidity_percent: (
        Annotated[
            float,
            Field(ge=0, le=100, allow_inf_nan=False),
        ]
        | None
    ) = None

    pressure_hpa: PositiveFloat | None = None
    rainfall: bool | None = None

    wind_speed_mps: NonNegativeFloat | None = None

    wind_direction_sin: (
        Annotated[
            float,
            Field(ge=-1, le=1, allow_inf_nan=False),
        ]
        | None
    ) = None

    wind_direction_cos: (
        Annotated[
            float,
            Field(ge=-1, le=1, allow_inf_nan=False),
        ]
        | None
    ) = None

    weather_age_seconds: NonNegativeFloat | None = None

    session_elapsed_seconds: NonNegativeFloat

    scheduled_race_progress: (
        Annotated[
            float,
            Field(ge=0, le=1, allow_inf_nan=False),
        ]
        | None
    ) = None

    def as_numeric_features(
        self,
    ) -> dict[str, float | None]:
        values = self.model_dump(
            mode="python",
            by_alias=True,
            exclude={"compound"},
        )

        for compound in TyreCompound:
            values[f"compound_{compound.value.lower()}"] = self.compound is compound

        return {
            name: (float(values[name]) if values[name] is not None else None)
            for name in RACE_CONTEXT_FEATURE_NAMES
        }


class RaceContextFeatureRow(CanonicalRaceModel):
    session: SessionIdentity
    driver_id: str

    feature_lap_number: PositiveInt
    target_lap_number: PositiveInt

    prediction_at_seconds: NonNegativeFloat

    features: RaceContextFeatures

    @property
    def row_key(self) -> tuple[str, str, int]:
        return (
            self.session.session_key,
            self.driver_id,
            self.feature_lap_number,
        )

    @model_validator(mode="after")
    def validate_prediction_boundary(
        self,
    ) -> RaceContextFeatureRow:
        if self.target_lap_number != self.feature_lap_number + 1:
            raise ValueError("Target must be the next consecutive lap.")

        if self.features.lap_number != self.feature_lap_number:
            raise ValueError("Feature lap identity mismatch.")

        if self.features.session_elapsed_seconds != self.prediction_at_seconds:
            raise ValueError("Prediction timestamp mismatch.")

        return self


class RaceContextTrainingRow(CanonicalRaceModel):
    feature_row: RaceContextFeatureRow

    target_lap_time_seconds: PositiveFloat
    target_completed_at_seconds: NonNegativeFloat

    @model_validator(mode="after")
    def validate_target_time(
        self,
    ) -> RaceContextTrainingRow:
        if self.target_completed_at_seconds <= self.feature_row.prediction_at_seconds:
            raise ValueError("Target completion must follow prediction.")

        return self


class RaceContextFeatureDataset(CanonicalRaceModel):
    feature_version: str = RACE_CONTEXT_FEATURE_VERSION

    source_dataset_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")

    rows: tuple[RaceContextFeatureRow, ...]

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @model_validator(mode="after")
    def validate_rows(
        self,
    ) -> RaceContextFeatureDataset:
        if self.feature_version != RACE_CONTEXT_FEATURE_VERSION:
            raise ValueError("Unsupported feature schema version.")

        keys = [row.row_key for row in self.rows]

        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate race-context feature rows.")

        return self


class RaceContextTrainingDataset(CanonicalRaceModel):
    feature_version: str = RACE_CONTEXT_FEATURE_VERSION

    source_dataset_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")

    rows: tuple[RaceContextTrainingRow, ...]

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @model_validator(mode="after")
    def validate_rows(
        self,
    ) -> RaceContextTrainingDataset:
        if self.feature_version != RACE_CONTEXT_FEATURE_VERSION:
            raise ValueError("Unsupported feature schema version.")

        keys = [row.feature_row.row_key for row in self.rows]

        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate race-context training rows.")

        return self
