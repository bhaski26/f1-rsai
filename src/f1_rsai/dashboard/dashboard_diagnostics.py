"""Local dashboard operational diagnostics without request data leakage."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from threading import Lock
from time import monotonic_ns
from typing import TextIO

LOGGER = logging.getLogger("f1_rsai.dashboard")

LOGGER.addHandler(logging.NullHandler())


_METHODS = frozenset(
    {
        "GET",
        "POST",
        "PUT",
        "DELETE",
        "PATCH",
        "OPTIONS",
        "HEAD",
    }
)


_ROUTES = {
    "/api/health": "health",
    "/api/catalog": "catalog",
    "/api/frame": "frame",
    "/api/historical/catalog": "historical_catalog",
    "/api/historical/session": "historical_session",
    "/api/historical/replay": "historical_replay",
    "/api/historical/counterfactual": "historical_counterfactual",
    "/": "interface",
    "/dashboard.js": "asset",
    "/dashboard.css": "asset",
}


class DashboardJsonFormatter(logging.Formatter):
    """Format only deliberately selected diagnostic fields."""

    def format(
        self,
        record: logging.LogRecord,
    ) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                UTC,
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": getattr(
                record,
                "dashboard_event",
                "dashboard_event",
            ),
        }

        fields = getattr(
            record,
            "dashboard_fields",
            None,
        )

        if isinstance(fields, dict):
            payload.update(fields)

        return json.dumps(
            payload,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
        )


@contextmanager
def dashboard_logging(
    level: str = "INFO",
    *,
    stream: TextIO | None = None,
) -> Iterator[None]:
    """Install a scoped JSON stream handler."""

    if level not in {
        "INFO",
        "WARNING",
        "ERROR",
    }:
        raise ValueError("Unsupported dashboard logging level.")

    handler = logging.StreamHandler(stream)

    handler.setFormatter(DashboardJsonFormatter())

    previous_level = LOGGER.level

    previous_propagate = LOGGER.propagate

    LOGGER.addHandler(handler)

    LOGGER.setLevel(level)

    LOGGER.propagate = False

    try:
        yield

    finally:
        LOGGER.removeHandler(handler)

        LOGGER.setLevel(previous_level)

        LOGGER.propagate = previous_propagate

        handler.close()


def _emit(
    level: int,
    event: str,
    **fields: object,
) -> None:
    """Emit a structured internal diagnostic event."""

    LOGGER.log(
        level,
        event,
        extra={
            "dashboard_event": event,
            "dashboard_fields": fields,
        },
    )


def log_lifecycle(
    event: str,
    *,
    profile: str,
    port: int | None = None,
    stage: str | None = None,
    failed: bool = False,
) -> None:
    """Emit application-controlled lifecycle fields."""

    _emit(
        logging.ERROR if failed else logging.INFO,
        event,
        profile=profile,
        port=port,
        stage=stage,
    )


def _route(
    target: str,
) -> str:
    """Map a request target to a fixed diagnostic route label."""

    path = target.partition("?")[0]

    if path in _ROUTES:
        return _ROUTES[path]

    if path.startswith("/assets/"):
        return "asset"

    return "other"


def _request_identifier(
    value: str,
) -> str:
    """Only accept correlation identifiers with the generated format."""

    if len(value) == 32 and all(character in "0123456789abcdef" for character in value):
        return value

    return "invalid"


class DashboardDiagnostics:
    """Thread-safe in-memory operational request counters."""

    def __init__(self) -> None:
        self._lock = Lock()

        self._started_ns = monotonic_ns()

        self._total = 0

        self._status_classes = {
            "1xx": 0,
            "2xx": 0,
            "3xx": 0,
            "4xx": 0,
            "5xx": 0,
            "no_response": 0,
        }

        self._unhandled_errors = 0

        self._disconnects = 0

        self._transport_failures = 0

    def record_request(
        self,
        *,
        request_id: str,
        method: str,
        target: str,
        status: int | None,
        duration_ms: int,
        failed: bool = False,
        disconnected: bool = False,
    ) -> None:
        """Record request statistics without retaining raw request data."""

        bucket = f"{status // 100}xx" if status is not None else "no_response"

        if bucket not in self._status_classes:
            bucket = "no_response"

        with self._lock:
            self._total += 1

            self._status_classes[bucket] += 1

            self._unhandled_errors += int(failed)

            self._disconnects += int(disconnected)

        level = logging.INFO

        if failed or (status is not None and status >= 500):
            level = logging.ERROR

        elif disconnected or (status is not None and status >= 400):
            level = logging.WARNING

        _emit(
            level,
            "http_request",
            request_id=_request_identifier(request_id),
            method=(method if method in _METHODS else "OTHER"),
            route=_route(target),
            status=status,
            duration_ms=max(
                0,
                duration_ms,
            ),
            failed=failed,
            disconnected=disconnected,
        )

    def record_transport_failure(
        self,
    ) -> None:
        """Record a failure outside normal HTTP request dispatch."""

        with self._lock:
            self._transport_failures += 1

        _emit(
            logging.ERROR,
            "transport_failure",
        )

    def snapshot(
        self,
    ) -> dict[str, object]:
        """Return process health without making data-readiness claims."""

        with self._lock:
            counts = {
                "total": self._total,
                "status_classes": dict(self._status_classes),
                "unhandled_errors": self._unhandled_errors,
                "disconnects": self._disconnects,
                "transport_failures": self._transport_failures,
            }

        return {
            "status": "ok",
            "host": "127.0.0.1",
            "read_only": True,
            "deployment_authorized": False,
            "historical_readiness_checked": False,
            "uptime_ms": max(
                0,
                (monotonic_ns() - self._started_ns) // 1_000_000,
            ),
            "request_counts": counts,
        }
