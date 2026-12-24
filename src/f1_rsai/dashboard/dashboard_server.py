"""Loopback-only read-only dashboard HTTP service and synthetic demo entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic, monotonic_ns
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from f1_rsai.dashboard.dashboard_cache import DashboardWorkBusyError
from f1_rsai.dashboard.dashboard_config import (
    DashboardConfigurationError,
    DashboardRuntimeConfig,
    load_dashboard_config,
)
from f1_rsai.dashboard.dashboard_contract import (
    DashboardDataset,
    DashboardError,
)
from f1_rsai.dashboard.dashboard_data import (
    build_dashboard_catalog,
    build_dashboard_dataset,
    build_dashboard_frame,
    encode_dashboard_payload,
)
from f1_rsai.dashboard.dashboard_diagnostics import (
    DashboardDiagnostics,
    dashboard_logging,
    log_lifecycle,
)
from f1_rsai.dashboard.dashboard_historical import (
    HistoricalRaceLibrary,
    encode_historical_json,
)
from f1_rsai.dashboard.dashboard_security import (
    MAX_HTTP_RESPONSE_BYTES,
    ConnectionGate,
    local_request_allowed,
    read_static_asset,
    validate_static_directory,
)
from f1_rsai.dashboard.dashboard_web import (
    CSS,
    HTML,
    JS,
)
from f1_rsai.data.telemetry_stream import TelemetryView
from f1_rsai.modeling.race_strategy_history import (
    StrategyDecisionHistory,
)

HOST = "127.0.0.1"

MAXIMUM_REQUEST_TARGET = 2048

CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; img-src 'self'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'none'"
)

SPA_CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data:; font-src 'self'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
)

SPA_ROUTES = frozenset(
    {
        "/",
        "/command",
        "/historical",
        "/strategy",
        "/explanations",
        "/simulation",
        "/telemetry",
        "/tyres",
        "/scenarios",
        "/history",
        "/experiments",
        "/data",
        "/integrity",
        "/settings",
        "/help",
    }
)

STATIC_MIME_TYPES: Mapping[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
    ".woff2": "font/woff2",
}


def _validated_static_dir(
    static_dir: Path | None,
) -> Path | None:
    return validate_static_directory(static_dir)


def _parse_query(
    query: str,
    *,
    max_num_fields: int,
) -> dict[str, list[str]]:
    """Translate malformed query strings into explicit client errors."""

    try:
        return parse_qs(
            query,
            strict_parsing=True,
            keep_blank_values=True,
            max_num_fields=max_num_fields,
            encoding="utf-8",
            errors="strict",
        )

    except ValueError as exc:
        raise DashboardError("Invalid query parameters.") from exc


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        dataset: DashboardDataset,
        port: int,
        *,
        static_dir: Path | None = None,
        historical_dir: Path | None = None,
    ) -> None:
        self._connection_gate = ConnectionGate()
        self._operations_started = monotonic()
        if type(port) is not int or not 0 <= port <= 65535:
            raise DashboardError("Invalid local server port.")

        self.diagnostics = DashboardDiagnostics()
        self.dataset = dataset
        self.static_dir = _validated_static_dir(static_dir)
        self.historical_library = HistoricalRaceLibrary(historical_dir)

        self.catalog_payload = encode_dashboard_payload(build_dashboard_catalog(dataset))

        super().__init__(
            (HOST, port),
            DashboardRequestHandler,
        )

    def handle_error(
        self,
        request: object,
        client_address: object,
    ) -> None:
        """Record transport failures without printing private tracebacks."""

        self.diagnostics.record_transport_failure()

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.server_port}"

    def process_request(
        self,
        request: Any,
        client_address: Any,
    ) -> None:
        """Bound concurrent connection workers."""

        if not self._connection_gate.try_acquire():
            self.shutdown_request(request)
            return

        try:
            super().process_request(
                request,
                client_address,
            )

        except BaseException:
            self._connection_gate.release()
            raise

    def process_request_thread(
        self,
        request: Any,
        client_address: Any,
    ) -> None:
        """Release connection capacity on every worker exit."""

        try:
            super().process_request_thread(
                request,
                client_address,
            )

        finally:
            self._connection_gate.release()

    def operational_metrics(
        self,
    ) -> dict[str, Any]:
        """Return sanitized, process-local operational statistics."""

        return {
            "schema_version": "1.0.0",
            "deployment_authorized": False,
            "read_only": True,
            "host": HOST,
            "uptime_seconds": round(
                monotonic() - self._operations_started,
                3,
            ),
            "connections": asdict(self._connection_gate.statistics()),
            "archive": asdict(self.historical_library.archive_statistics()),
            "caches": {
                name: asdict(statistics)
                for name, statistics in self.historical_library.cache_statistics().items()
            },
        }


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server_version = "F1-RSAI"
    sys_version = ""

    def handle_one_request(self) -> None:
        """Contain failures and record sanitized per-request diagnostics."""

        started_ns = monotonic_ns()

        self._request_id = uuid4().hex

        self._request_status: int | None = None

        self._request_disconnected = False

        self.path = ""

        self.command = ""

        failed = False

        try:
            super().handle_one_request()

        except (ConnectionError, TimeoutError):
            self._request_disconnected = True

            self.close_connection = True

        except Exception:  # noqa: BLE001
            # This is the HTTP service exception boundary.
            # Never expose exception text, request data or traceback details.
            failed = True

            self.close_connection = True

            if self._request_status is None and self.command:
                try:
                    self._error(
                        500,
                        "Internal dashboard error.",
                    )

                except Exception:  # noqa: BLE001
                    self._request_disconnected = True

        finally:
            if self._request_status is not None or failed or self._request_disconnected:
                server = cast(
                    DashboardHTTPServer,
                    self.server,
                )

                server.diagnostics.record_request(
                    request_id=self._request_id,
                    method=self.command or "",
                    target=self.path,
                    status=self._request_status,
                    duration_ms=max(
                        0,
                        (monotonic_ns() - started_ns) // 1_000_000,
                    ),
                    failed=failed,
                    disconnected=self._request_disconnected,
                )

    def send_response(
        self,
        code: int,
        message: str | None = None,
    ) -> None:
        """Attach a server-generated correlation identifier."""

        self._request_status = int(code)

        super().send_response(
            code,
            message,
        )

        self.send_header(
            "X-Request-ID",
            self._request_id,
        )

    def log_error(
        self,
        format: str,
        *args: object,
    ) -> None:
        """Suppress raw HTTP error text while tracking socket timeouts."""

        if format.startswith("Request timed out"):
            self._request_disconnected = True

    def setup(self) -> None:
        super().setup()

        self.connection.settimeout(5.0)

    def log_message(
        self,
        format: str,
        *args: object,
    ) -> None:
        """Avoid logging query values and telemetry identifiers."""

    def _send(
        self,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        if len(body) > MAX_HTTP_RESPONSE_BYTES:
            self._error(
                413,
                "Dashboard response exceeds resource budget.",
            )
            return
        self.send_response(status)

        self.send_header(
            "Content-Type",
            content_type,
        )

        self.send_header(
            "Content-Length",
            str(len(body)),
        )

        self.send_header(
            "Cache-Control",
            "no-store",
        )

        self.send_header(
            "X-Content-Type-Options",
            "nosniff",
        )

        self.send_header(
            "Referrer-Policy",
            "no-referrer",
        )

        self.send_header(
            "Cross-Origin-Resource-Policy",
            "same-origin",
        )

        self.send_header(
            "Content-Security-Policy",
            (
                SPA_CONTENT_SECURITY_POLICY
                if cast(DashboardHTTPServer, self.server).static_dir is not None
                else CONTENT_SECURITY_POLICY
            ),
        )

        self.close_connection = True
        self.send_header("Connection", "close")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=(), payment=()",
        )
        self.end_headers()

        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(
        self,
        status: int,
        message: str,
    ) -> None:
        self._send(
            status,
            "application/json; charset=utf-8",
            json.dumps(
                {
                    "error": message,
                }
            ).encode(),
        )

    def _allowed_origin(
        self,
        server: DashboardHTTPServer,
    ) -> bool:
        """Reject ambiguous or non-local request authority."""

        return local_request_allowed(
            self.headers,
            server.server_port,
        )

    def do_GET(self) -> None:
        server = cast(
            DashboardHTTPServer,
            self.server,
        )

        if not self._allowed_origin(server):
            self._error(
                403,
                "Local same-origin access required.",
            )
            return

        if len(self.path) > MAXIMUM_REQUEST_TARGET:
            self._error(
                414,
                "Request target too large.",
            )
            return

        try:
            try:
                target = urlsplit(self.path)

            except ValueError as exc:
                raise DashboardError("Invalid request target.") from exc

            if target.scheme or target.netloc or target.fragment:
                raise DashboardError("Unsupported request target.")

            if target.path == "/api/frame":
                self._frame(
                    server,
                    target.query,
                )
                return

            if target.path == "/api/historical/session":
                self._historical_session(server, target.query)
                return

            if target.path == "/api/historical/replay":
                self._historical_replay(server, target.query)
                return

            if target.path == "/api/historical/counterfactual":
                self._historical_counterfactual(server, target.query)
                return

        except DashboardError:
            self._error(
                400,
                "Invalid dashboard request.",
            )
            return

        if target.query:
            self._error(
                400,
                "Unsupported query.",
            )
            return

        if target.path == "/api/health":
            self._send(
                200,
                "application/json; charset=utf-8",
                json.dumps(
                    server.diagnostics.snapshot(),
                    sort_keys=True,
                ).encode("utf-8"),
            )
            return

        if target.path == "/api/catalog":
            self._send(
                200,
                "application/json; charset=utf-8",
                server.catalog_payload,
            )
            return

        if target.path == "/api/metrics":
            self._send(
                200,
                "application/json; charset=utf-8",
                encode_historical_json(server.operational_metrics()),
            )
            return
        if target.path == "/api/historical/catalog":
            self._send(
                200,
                "application/json; charset=utf-8",
                encode_historical_json(server.historical_library.catalog_payload()),
            )
            return

        if server.static_dir is not None:
            asset = self._static_asset(server.static_dir, target.path)
            if asset is None:
                self._error(
                    404,
                    "Dashboard resource not found.",
                )
                return
            self._send(200, *asset)
            return

        assets = {
            "/": (
                "text/html; charset=utf-8",
                HTML.encode("utf-8"),
            ),
            "/dashboard.css": (
                "text/css; charset=utf-8",
                CSS.encode("utf-8"),
            ),
            "/dashboard.js": (
                "application/javascript; charset=utf-8",
                JS.encode("utf-8"),
            ),
        }

        asset = assets.get(target.path)

        if asset is None:
            self._error(
                404,
                "Dashboard resource not found.",
            )
            return

        self._send(
            200,
            *asset,
        )

    def _static_asset(
        self,
        static_dir: Path,
        request_path: str,
    ) -> tuple[str, bytes] | None:
        """Read only bounded, validated frontend assets."""

        return read_static_asset(
            static_dir,
            request_path,
            SPA_ROUTES,
            STATIC_MIME_TYPES,
        )

    def _frame(
        self,
        server: DashboardHTTPServer,
        query: str,
    ) -> None:
        parameters = _parse_query(query, max_num_fields=2)

        if (
            "driver_id" not in parameters
            or set(parameters)
            - {
                "driver_id",
                "cutoff_ms",
            }
            or any(len(values) != 1 or not values[0] for values in parameters.values())
        ):
            raise DashboardError("Invalid frame parameters.")

        cutoff = None

        if "cutoff_ms" in parameters:
            value = parameters["cutoff_ms"][0]

            if len(value) > 19 or not value.isascii() or not value.isdecimal():
                raise DashboardError("Invalid cutoff.")

            cutoff = int(value)

        frame = build_dashboard_frame(
            server.dataset,
            parameters["driver_id"][0],
            cutoff_ms=cutoff,
        )

        self._send(
            200,
            "application/json; charset=utf-8",
            encode_dashboard_payload(frame),
        )

    def _historical_session(
        self,
        server: DashboardHTTPServer,
        query: str,
    ) -> None:
        params = _parse_query(query, max_num_fields=1)
        if set(params) != {"digest"} or len(params["digest"]) != 1 or not params["digest"][0]:
            raise DashboardError("Invalid historical session parameters.")

        payload = server.historical_library.session_payload(params["digest"][0])
        self._send(200, "application/json; charset=utf-8", encode_historical_json(payload))

    def _historical_replay(
        self,
        server: DashboardHTTPServer,
        query: str,
    ) -> None:
        params = _parse_query(query, max_num_fields=2)
        if set(params) != {"digest", "lap"} or any(
            len(vals) != 1 or not vals[0] for vals in params.values()
        ):
            raise DashboardError("Invalid historical replay parameters.")

        lap_raw = params["lap"][0]
        if len(lap_raw) > 4 or not lap_raw.isascii() or not lap_raw.isdecimal():
            raise DashboardError("Invalid replay lap.")

        try:
            payload = server.historical_library.replay_frame_payload(
                params["digest"][0],
                int(lap_raw),
            )
        except DashboardWorkBusyError:
            self._error(
                503,
                "Historical analysis is busy; retry shortly.",
            )
            return
        self._send(200, "application/json; charset=utf-8", encode_historical_json(payload))

    def _historical_counterfactual(
        self,
        server: DashboardHTTPServer,
        query: str,
    ) -> None:
        params = _parse_query(query, max_num_fields=3)
        if set(params) != {"digest", "driver_id", "lap"} or any(
            len(vals) != 1 or not vals[0] for vals in params.values()
        ):
            raise DashboardError("Invalid historical counterfactual parameters.")

        lap_raw = params["lap"][0]
        if len(lap_raw) > 4 or not lap_raw.isascii() or not lap_raw.isdecimal():
            raise DashboardError("Invalid counterfactual lap.")

        try:
            payload = server.historical_library.counterfactual_payload(
                params["digest"][0],
                params["driver_id"][0],
                int(lap_raw),
            )
        except DashboardWorkBusyError:
            self._error(
                503,
                "Historical analysis is busy; retry shortly.",
            )
            return
        self._send(200, "application/json; charset=utf-8", encode_historical_json(payload))

    def _method_not_allowed(self) -> None:
        self._error(
            405,
            "The dashboard is read only.",
        )

    do_POST = _method_not_allowed
    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_OPTIONS = _method_not_allowed
    do_HEAD = _method_not_allowed


def create_dashboard_server(
    view: TelemetryView,
    histories: tuple[StrategyDecisionHistory, ...],
    *,
    expected_history_fingerprints: Mapping[str, str],
    expected_view_fingerprint: str | None = None,
    port: int = 8765,
    static_dir: Path | None = None,
    historical_dir: Path | None = None,
) -> DashboardHTTPServer:
    """Build the server from anchored histories and verified prefixes."""

    dataset = build_dashboard_dataset(
        view,
        histories,
        expected_history_fingerprints=expected_history_fingerprints,
        expected_view_fingerprint=expected_view_fingerprint,
    )

    return DashboardHTTPServer(
        dataset,
        port,
        static_dir=static_dir,
        historical_dir=historical_dir,
    )


def main(
    argv: Sequence[str] | None = None,
) -> int:
    """Launch the explicit synthetic demonstration or inspect configuration."""

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--demo",
        action="store_true",
        help="generate a synthetic race demonstration",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="explicit dashboard TOML configuration file",
    )

    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate and display configuration without starting the server",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="local HTTP port, default 8765",
    )

    parser.add_argument(
        "--static-dir",
        type=Path,
        default=None,
        help="directory containing compiled frontend production assets",
    )

    parser.add_argument(
        "--historical-dir",
        type=Path,
        default=None,
        help="directory containing canonical historical race archives",
    )

    parser.add_argument(
        "--legacy-ui",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable or disable the embedded fallback UI",
    )

    parser.add_argument(
        "--profile",
        choices=("studio", "standard"),
        default=None,
        help="synthetic demo profile, default studio",
    )

    parser.add_argument(
        "--log-level",
        choices=("INFO", "WARNING", "ERROR"),
        default="INFO",
        help="structured operational logging verbosity",
    )

    args = parser.parse_args(argv)

    if not args.demo and not args.check_config:
        parser.error("--demo is required; real timing feeds are not connected.")

    try:
        configuration = load_dashboard_config(
            config_path=args.config,
            port=args.port,
            profile=args.profile,
            legacy_ui=args.legacy_ui,
            static_dir=args.static_dir,
            historical_dir=args.historical_dir,
        )

    except DashboardConfigurationError as exc:
        parser.error(str(exc))

    if args.check_config:
        print(
            json.dumps(
                configuration.as_dict(),
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        return 0

    with dashboard_logging(args.log_level):
        return _serve_dashboard(configuration)


def _serve_dashboard(
    configuration: DashboardRuntimeConfig,
) -> int:
    """Launch the configured research application with lifecycle diagnostics."""

    stage = "demo_generation"

    log_lifecycle(
        "startup_started",
        profile=configuration.profile,
        stage=stage,
    )

    try:
        from f1_rsai.dashboard.dashboard_demo import (
            build_demo_history,
            build_studio_demo_history,
        )

        print(
            f"Generating synthetic race evidence "
            f"({configuration.profile} profile). Please wait...",
            flush=True,
        )

        view, histories = (
            build_studio_demo_history()
            if configuration.profile == "studio"
            else build_demo_history()
        )

        anchors = {history.driver_id: history.fingerprint() for history in histories}

        stage = "server_initialization"

        with create_dashboard_server(
            view,
            histories,
            expected_history_fingerprints=anchors,
            port=configuration.port,
            static_dir=configuration.static_dir,
            historical_dir=configuration.historical_dir,
        ) as server:
            stage = "serving"

            mode = (
                f"compiled React Command Centre ({configuration.static_dir})"
                if configuration.static_dir is not None
                else "embedded fallback UI"
            )

            log_lifecycle(
                "server_started",
                profile=configuration.profile,
                port=server.server_port,
                stage=stage,
            )

            print(
                f"Serving {mode}. Open {server.url} in your browser. " "Press Ctrl+C to stop.",
                flush=True,
            )

            server.serve_forever()

    except KeyboardInterrupt:
        print("\nDashboard stopped.")

    except Exception:  # noqa: BLE001
        # Application-level boundary: report the failed stage without
        # writing sensitive exception text or traceback details.

        log_lifecycle(
            "dashboard_failure",
            profile=configuration.profile,
            stage=stage,
            failed=True,
        )

        print(
            f"Dashboard could not complete stage: {stage}.",
            file=sys.stderr,
            flush=True,
        )

        return 1

    log_lifecycle(
        "server_stopped",
        profile=configuration.profile,
        stage=stage,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
