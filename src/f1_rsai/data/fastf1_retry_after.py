from __future__ import annotations

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from requests.exceptions import HTTPError

MAX_RETRY_AFTER_SECONDS = 86400.0


class FastF1RetryAfterError(ValueError):
    """Raised when a server delay exceeds supported scheduling limits."""

    def __init__(
        self,
        message: str,
        *,
        deadline: datetime | None = None,
    ) -> None:
        super().__init__(message)
        self.deadline = deadline


def parse_retry_after(
    value: object,
    *,
    now: datetime | None = None,
) -> float | None:
    """Parse HTTP Retry-After delta seconds or an HTTP date."""

    if not isinstance(value, str):
        return None

    value = value.strip()

    if not value:
        return None

    reference = datetime.now(UTC) if now is None else now

    if not isinstance(reference, datetime) or reference.utcoffset() is None:
        raise FastF1RetryAfterError("Retry-After reference time must be timezone-aware.")

    reference = reference.astimezone(UTC)

    if value.isascii() and value.isdecimal():
        digits = value.lstrip("0") or "0"

        if len(digits) > 12:
            raise FastF1RetryAfterError(
                "Retry-After exceeds representable scheduling limits.",
                deadline=datetime.max.replace(tzinfo=UTC),
            )

        delay = float(int(digits))

    else:
        try:
            timestamp = parsedate_to_datetime(value)

        except (ValueError, TypeError, OverflowError):
            return None

        if timestamp is None or timestamp.utcoffset() is None:
            return None

        delay = max(
            0.0,
            (timestamp.astimezone(UTC) - reference).total_seconds(),
        )

    if delay > MAX_RETRY_AFTER_SECONDS:
        from datetime import timedelta

        try:
            deadline = reference + timedelta(seconds=delay)

        except OverflowError:
            deadline = datetime.max.replace(tzinfo=UTC)

        raise FastF1RetryAfterError(
            "Retry-After exceeds supported scheduling limits.",
            deadline=deadline,
        )

    return delay


def extract_retry_after(
    error: BaseException,
    *,
    now: datetime | None = None,
) -> float | None:
    """Extract the longest HTTP 429 Retry-After from explicit causes."""

    reference = datetime.now(UTC) if now is None else now

    current: BaseException | None = error

    visited: set[int] = set()
    delays: list[float] = []

    extended_deadline: datetime | None = None

    while current is not None:
        identity = id(current)

        if identity in visited:
            break

        visited.add(identity)

        if isinstance(current, HTTPError):
            response = current.response

            if response is not None and response.status_code == 429:
                try:
                    delay = parse_retry_after(
                        response.headers.get("Retry-After"),
                        now=reference,
                    )

                except FastF1RetryAfterError as exc:
                    if exc.deadline is None:
                        raise

                    extended_deadline = (
                        exc.deadline
                        if extended_deadline is None
                        else max(
                            extended_deadline,
                            exc.deadline,
                        )
                    )

                else:
                    if delay is not None:
                        delays.append(delay)

        current = current.__cause__

    if extended_deadline is not None:
        raise FastF1RetryAfterError(
            "Provider requested an extended cooldown.",
            deadline=extended_deadline,
        )

    return max(delays) if delays else None
