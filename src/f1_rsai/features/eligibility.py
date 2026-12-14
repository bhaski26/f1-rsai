from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from enum import StrEnum

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag


class ObservationRejectionReason(StrEnum):
    """Reasons why a canonical lap observation is ineligible."""

    DUPLICATE_LAP = "DUPLICATE_LAP"

    MISSING_LAP_TIME = "MISSING_LAP_TIME"

    INVALID_LAP_TIME = "INVALID_LAP_TIME"

    QUALITY_FLAG_NOT_ACCEPTED = "QUALITY_FLAG_NOT_ACCEPTED"


def is_valid_lap_time(
    lap_time_seconds: float,
) -> bool:
    """Determine whether a lap time is finite and positive."""

    return math.isfinite(lap_time_seconds) and lap_time_seconds > 0


def evaluate_observation(
    records: Sequence[CanonicalLapRecord],
    accepted_quality_flags: Collection[QualityFlag],
) -> tuple[ObservationRejectionReason, ...]:
    """Evaluate observations associated with one logical lap key.

    The caller must supply observations belonging to the same
    season, race, driver, and lap number.

    A unique observation is eligible when its lap time is
    available, finite, positive, and its quality flag is accepted.

    Ambiguous observations are rejected without selecting an
    arbitrary record.
    """

    if not records:
        raise ValueError("At least one observation is required.")

    if len(records) > 1:
        return (ObservationRejectionReason.DUPLICATE_LAP,)

    record = records[0]

    reasons: list[ObservationRejectionReason] = []

    if record.lap_time_seconds is None:
        reasons.append(ObservationRejectionReason.MISSING_LAP_TIME)

    elif not is_valid_lap_time(record.lap_time_seconds):
        reasons.append(ObservationRejectionReason.INVALID_LAP_TIME)

    if record.quality_flag not in accepted_quality_flags:
        reasons.append(ObservationRejectionReason.QUALITY_FLAG_NOT_ACCEPTED)

    return tuple(reasons)


def is_observation_eligible(
    records: Sequence[CanonicalLapRecord],
    accepted_quality_flags: Collection[QualityFlag],
) -> bool:
    """Determine whether a logical lap observation is eligible."""

    return not evaluate_observation(
        records=records,
        accepted_quality_flags=accepted_quality_flags,
    )
