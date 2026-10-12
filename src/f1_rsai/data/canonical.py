from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QualityFlag(StrEnum):
    """Data-quality classifications used by F1-RSAI."""

    VALID = "VALID"
    MISSING = "MISSING"
    SUSPECT = "SUSPECT"
    CONFLICTING = "CONFLICTING"
    DERIVED = "DERIVED"
    INTERPOLATED = "INTERPOLATED"
    UNAVAILABLE = "UNAVAILABLE"


class CanonicalLapRecord(BaseModel):
    """Canonical representation of one driver's observed lap."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    season: int = Field(ge=1950)
    round: int = Field(ge=1)
    driver_id: str = Field(min_length=1)
    lap_number: int = Field(ge=1)

    lap_time_seconds: float | None = Field(
        default=None,
        gt=0,
    )

    position: int | None = Field(
        default=None,
        ge=1,
    )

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
        """Require a timezone-aware retrieval timestamp."""

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware.")

        return value.astimezone(UTC)
