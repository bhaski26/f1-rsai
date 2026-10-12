from __future__ import annotations

import math


class LapTimeParseError(ValueError):
    """Raised when a lap-time value cannot be parsed safely."""


def parse_lap_time_seconds(value: str | None) -> float | None:
    """Convert a lap-time string into seconds.

    Supported formats:
    - MM:SS.sss
    - SS.sss

    Missing values return None. Malformed values raise
    LapTimeParseError rather than being silently accepted.
    """

    if value is None:
        return None

    normalized = value.strip()

    if not normalized:
        return None

    parts = normalized.split(":")

    if len(parts) not in (1, 2):
        raise LapTimeParseError(f"Unsupported lap-time format: {value!r}")

    try:
        if len(parts) == 1:
            seconds = float(parts[0])

        else:
            minutes_text, seconds_text = parts

            minutes = int(minutes_text)
            seconds_component = float(seconds_text)

            if minutes < 0:
                raise LapTimeParseError(f"Minutes cannot be negative: {value!r}")

            if not 0 <= seconds_component < 60:
                raise LapTimeParseError(f"Seconds component must be in [0, 60): {value!r}")

            seconds = minutes * 60 + seconds_component

    except ValueError as exc:
        if isinstance(exc, LapTimeParseError):
            raise

        raise LapTimeParseError(f"Invalid lap-time value: {value!r}") from exc

    if not math.isfinite(seconds) or seconds <= 0:
        raise LapTimeParseError(f"Lap time must be finite and positive: {value!r}")

    return seconds
