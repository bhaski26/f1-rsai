"""Loopback-only read-only dashboard HTTP service and synthetic demo entrypoint."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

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
from f1_rsai.dashboard.dashboard_historical import (
    HistoricalRaceLibrary,
    encode_historical_json,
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


def _default_frontend_dist() -> Path | None:
    candidate = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    if (candidate / "index.html").is_file():
        return candidate
    return None


def _validated_static_dir(static_dir: Path | None) -> Path | None:
    if static_dir is None:
        return None
    resolved = static_dir.resolve()
    if not resolved.is_dir() or not (resolved / "index.html").is_file():
        raise DashboardError("Static frontend directory must contain index.html.")
    return resolved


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
        if type(port) is not int or not 0 <= port <= 65535:
            raise DashboardError("Invalid local server port.")

        self.dataset = dataset
        self.static_dir = _validated_static_dir(static_dir)
        self.historical_library = HistoricalRaceLibrary(historical_dir)

        self.catalog_payload = encode_dashboard_payload(build_dashboard_catalog(dataset))

        super().__init__(
            (HOST, port),
            DashboardRequestHandler,
        )

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.server_port}"


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server_version = "F1-RSAI"
    sys_version = ""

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

        self.end_headers()

        if self.command != "HEAD":
            try:
                self.wfile.write(body)

            except (
                BrokenPipeError,
                ConnectionResetError,
            ):
                return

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
        # Restrict browser access to local same-origin requests.

        allowed_hosts = {
            f"{HOST}:{server.server_port}",
            f"localhost:{server.server_port}",
        }

        host = self.headers.get(
            "Host",
            "",
        )

        origin = self.headers.get("Origin")

        return (
            host in allowed_hosts
            and (origin is None or origin == f"http://{host}")
            and self.headers.get("Sec-Fetch-Site") != "cross-site"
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
            target = urlsplit(self.path)

            if target.scheme or target.netloc or target.fragment:
                raise ValueError("Unsupported request target.")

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

        except ValueError:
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

        if target.path == "/api/catalog":
            self._send(
                200,
                "application/json; charset=utf-8",
                server.catalog_payload,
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
        if "\\" in request_path or "\x00" in request_path:
            return None

        if request_path in SPA_ROUTES:
            target_file = (static_dir / "index.html").resolve()
        else:
            relative = request_path.lstrip("/")
            if not relative or ".." in Path(relative).parts:
                return None
            target_file = (static_dir / relative).resolve()

        if not target_file.is_relative_to(static_dir) or not target_file.is_file():
            return None

        mime = STATIC_MIME_TYPES.get(target_file.suffix.lower())
        if mime is None:
            return None

        return mime, target_file.read_bytes()

    def _frame(
        self,
        server: DashboardHTTPServer,
        query: str,
    ) -> None:
        parameters = parse_qs(
            query,
            strict_parsing=True,
            keep_blank_values=True,
            max_num_fields=2,
            encoding="utf-8",
            errors="strict",
        )

        if (
            "driver_id" not in parameters
            or set(parameters)
            - {
                "driver_id",
                "cutoff_ms",
            }
            or any(len(values) != 1 or not values[0] for values in parameters.values())
        ):
            raise ValueError("Invalid frame parameters.")

        cutoff = None

        if "cutoff_ms" in parameters:
            value = parameters["cutoff_ms"][0]

            if len(value) > 19 or not value.isascii() or not value.isdecimal():
                raise ValueError("Invalid cutoff.")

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
        params = parse_qs(
            query,
            strict_parsing=True,
            keep_blank_values=True,
            max_num_fields=1,
            encoding="utf-8",
            errors="strict",
        )
        if set(params) != {"digest"} or len(params["digest"]) != 1 or not params["digest"][0]:
            raise ValueError("Invalid historical session parameters.")

        payload = server.historical_library.session_payload(params["digest"][0])
        self._send(200, "application/json; charset=utf-8", encode_historical_json(payload))

    def _historical_replay(
        self,
        server: DashboardHTTPServer,
        query: str,
    ) -> None:
        params = parse_qs(
            query,
            strict_parsing=True,
            keep_blank_values=True,
            max_num_fields=2,
            encoding="utf-8",
            errors="strict",
        )
        if set(params) != {"digest", "lap"} or any(
            len(vals) != 1 or not vals[0] for vals in params.values()
        ):
            raise ValueError("Invalid historical replay parameters.")

        lap_raw = params["lap"][0]
        if len(lap_raw) > 4 or not lap_raw.isascii() or not lap_raw.isdecimal():
            raise ValueError("Invalid replay lap.")

        payload = server.historical_library.replay_frame_payload(
            params["digest"][0],
            int(lap_raw),
        )
        self._send(200, "application/json; charset=utf-8", encode_historical_json(payload))

    def _historical_counterfactual(
        self,
        server: DashboardHTTPServer,
        query: str,
    ) -> None:
        params = parse_qs(
            query,
            strict_parsing=True,
            keep_blank_values=True,
            max_num_fields=3,
            encoding="utf-8",
            errors="strict",
        )
        if set(params) != {"digest", "driver_id", "lap"} or any(
            len(vals) != 1 or not vals[0] for vals in params.values()
        ):
            raise ValueError("Invalid historical counterfactual parameters.")

        lap_raw = params["lap"][0]
        if len(lap_raw) > 4 or not lap_raw.isascii() or not lap_raw.isdecimal():
            raise ValueError("Invalid counterfactual lap.")

        payload = server.historical_library.counterfactual_payload(
            params["digest"][0],
            params["driver_id"][0],
            int(lap_raw),
        )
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
    """Launch the explicit synthetic demonstration."""

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--demo",
        action="store_true",
        help="generate a synthetic race demonstration",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8765,
    )

    parser.add_argument(
        "--static-dir",
        type=Path,
        default=None,
        help="directory containing compiled frontend production assets (index.html)",
    )

    parser.add_argument(
        "--legacy-ui",
        action="store_true",
        help="serve the embedded single-file fallback UI instead of frontend/dist",
    )

    parser.add_argument(
        "--profile",
        choices=("studio", "standard"),
        default="studio",
        help="synthetic demo profile (studio: 5 drivers / 3 cutoffs, standard: 3 drivers / 2 cutoffs)",
    )

    args = parser.parse_args(argv)

    if not args.demo:
        parser.error("--demo is required; real timing feeds are not connected.")

    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535.")

    static_dir = (
        None
        if args.legacy_ui
        else (args.static_dir if args.static_dir else _default_frontend_dist())
    )

    from f1_rsai.dashboard.dashboard_demo import (
        build_demo_history,
        build_studio_demo_history,
    )

    print(
        f"Generating synthetic race evidence ({args.profile} profile). Please wait...",
        flush=True,
    )

    view, histories = (
        build_studio_demo_history() if args.profile == "studio" else build_demo_history()
    )

    anchors = {history.driver_id: history.fingerprint() for history in histories}

    with create_dashboard_server(
        view,
        histories,
        expected_history_fingerprints=anchors,
        port=args.port,
        static_dir=static_dir,
    ) as server:
        mode = (
            f"compiled React Command Centre ({static_dir})"
            if static_dir is not None
            else "embedded fallback UI"
        )
        print(
            f"Serving {mode}. Open {server.url} in your browser. Press Ctrl+C to stop.",
            flush=True,
        )

        try:
            server.serve_forever()

        except KeyboardInterrupt:
            print("\nDashboard stopped.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
