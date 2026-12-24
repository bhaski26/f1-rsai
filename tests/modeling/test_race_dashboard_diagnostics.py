"""Phase 11.2 logging, diagnostics and operational failure tests."""

import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from f1_rsai.dashboard.dashboard_config import ENV_PREFIX
from f1_rsai.dashboard.dashboard_diagnostics import (
    LOGGER,
    DashboardDiagnostics,
    dashboard_logging,
)
from f1_rsai.dashboard.dashboard_server import main


def test_structured_logging_redacts_request_inputs() -> None:
    diagnostics = DashboardDiagnostics()

    stream = io.StringIO()

    with dashboard_logging(stream=stream):
        diagnostics.record_request(
            request_id="a" * 32,
            method="GET",
            target=("/api/frame?" "driver_id=PRIVATE_DRIVER" "&cutoff_ms=123"),
            status=400,
            duration_ms=4,
        )

        diagnostics.record_request(
            request_id="b" * 32,
            method="PRIVATE_METHOD",
            target=("/private-location?" "digest=PRIVATE_DIGEST"),
            status=500,
            duration_ms=7,
            failed=True,
        )

    raw = stream.getvalue()

    records = [json.loads(line) for line in raw.splitlines()]

    assert len(records) == 2

    assert records[0]["event"] == "http_request"

    assert records[0]["route"] == "frame"

    assert records[0]["level"] == "WARNING"

    assert records[1]["route"] == "other"

    assert records[1]["method"] == "OTHER"

    assert records[1]["level"] == "ERROR"

    assert records[1]["failed"] is True

    assert "PRIVATE_DRIVER" not in raw

    assert "PRIVATE_DIGEST" not in raw

    assert "PRIVATE_METHOD" not in raw

    assert "private-location" not in raw

    assert "cutoff_ms" not in raw


def test_logging_threshold_and_configuration_restoration() -> None:
    diagnostics = DashboardDiagnostics()

    stream = io.StringIO()

    previous_level = LOGGER.level

    previous_propagate = LOGGER.propagate

    previous_handlers = tuple(LOGGER.handlers)

    with dashboard_logging(
        "WARNING",
        stream=stream,
    ):
        diagnostics.record_request(
            request_id="a" * 32,
            method="GET",
            target="/api/catalog",
            status=200,
            duration_ms=1,
        )

        diagnostics.record_request(
            request_id="b" * 32,
            method="GET",
            target="/unknown",
            status=404,
            duration_ms=1,
        )

    events = [json.loads(line) for line in stream.getvalue().splitlines()]

    assert len(events) == 1

    assert events[0]["status"] == 404

    assert LOGGER.level == previous_level

    assert LOGGER.propagate == previous_propagate

    assert tuple(LOGGER.handlers) == previous_handlers


def test_request_counters_are_thread_safe() -> None:
    diagnostics = DashboardDiagnostics()

    def record(
        index: int,
    ) -> None:
        statuses = (
            200,
            400,
            500,
        )

        status = statuses[index % len(statuses)]

        diagnostics.record_request(
            request_id=f"{index:032x}",
            method="GET",
            target="/api/catalog",
            status=status,
            duration_ms=1,
            failed=status == 500,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(
            executor.map(
                record,
                range(60),
            )
        )

    payload = diagnostics.snapshot()

    counts = payload["request_counts"]

    assert isinstance(counts, dict)

    assert counts["total"] == 60

    assert counts["unhandled_errors"] == 20

    assert counts["status_classes"] == {
        "1xx": 0,
        "2xx": 20,
        "3xx": 0,
        "4xx": 20,
        "5xx": 20,
        "no_response": 0,
    }


def test_disconnect_transport_and_snapshot_isolation() -> None:
    diagnostics = DashboardDiagnostics()

    diagnostics.record_request(
        request_id="c" * 32,
        method="GET",
        target="/api/catalog",
        status=None,
        duration_ms=5,
        disconnected=True,
    )

    diagnostics.record_transport_failure()

    first = diagnostics.snapshot()

    first_counts = first["request_counts"]

    assert isinstance(first_counts, dict)

    assert first_counts["total"] == 1

    assert first_counts["disconnects"] == 1

    assert first_counts["transport_failures"] == 1

    status_classes = first_counts["status_classes"]

    assert isinstance(
        status_classes,
        dict,
    )

    assert status_classes["no_response"] == 1

    status_classes["no_response"] = 999

    first_counts["total"] = 999

    second = diagnostics.snapshot()

    second_counts = second["request_counts"]

    assert isinstance(
        second_counts,
        dict,
    )

    assert second_counts["total"] == 1

    second_status_classes = second_counts["status_classes"]

    assert isinstance(
        second_status_classes,
        dict,
    )

    assert second_status_classes["no_response"] == 1

    assert second["status"] == "ok"

    assert second["read_only"] is True

    assert second["deployment_authorized"] is False

    assert second["historical_readiness_checked"] is False


def test_startup_failure_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for key in tuple(os.environ):
        if key.startswith(ENV_PREFIX):
            monkeypatch.delenv(
                key,
                raising=False,
            )

    with patch(
        "f1_rsai.dashboard.dashboard_demo.build_studio_demo_history",
        side_effect=RuntimeError("PRIVATE_STARTUP_FAILURE_DETAILS"),
    ):
        result = main(
            [
                "--demo",
                "--profile",
                "studio",
                "--legacy-ui",
                "--log-level",
                "ERROR",
            ]
        )

    captured = capsys.readouterr()

    assert result == 1

    assert '"event": "dashboard_failure"' in captured.err

    assert "demo_generation" in captured.err

    assert "PRIVATE_STARTUP_FAILURE_DETAILS" not in captured.err

    assert "PRIVATE_STARTUP_FAILURE_DETAILS" not in captured.out
