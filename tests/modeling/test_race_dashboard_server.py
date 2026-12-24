"""Phase 10.3/10.4 browser assets, read-only HTTP and synthetic replay."""

import json
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import urlencode

from f1_rsai.dashboard.dashboard_contract import (
    DashboardError,
    DashboardFrame,
)
from f1_rsai.dashboard.dashboard_demo import (
    build_demo_history,
)
from f1_rsai.dashboard.dashboard_server import (
    create_dashboard_server,
)


class DashboardServerTests(TestCase):
    @classmethod
    def setUpClass(cls):
        (
            cls.view,
            cls.histories,
        ) = build_demo_history()

        cls.anchors = {history.driver_id: history.fingerprint() for history in cls.histories}

        cls.server = create_dashboard_server(
            cls.view,
            cls.histories,
            expected_history_fingerprints=cls.anchors,
            port=0,
        )

        cls.thread = Thread(
            target=cls.server.serve_forever,
            daemon=True,
        )

        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

        cls.thread.join(timeout=5)

    def request(
        self,
        path,
        method="GET",
        headers=None,
    ):
        connection = HTTPConnection(
            "127.0.0.1",
            self.server.server_port,
            timeout=10,
        )

        try:
            connection.request(
                method,
                path,
                headers=headers or {},
            )

            response = connection.getresponse()

            return (
                response.status,
                dict(response.getheaders()),
                response.read(),
            )

        finally:
            connection.close()

    def test_static_assets_and_same_origin_security_headers(self):
        for path, mime in (
            (
                "/",
                "text/html",
            ),
            (
                "/dashboard.css",
                "text/css",
            ),
            (
                "/dashboard.js",
                "application/javascript",
            ),
        ):
            with self.subTest(path=path):
                (
                    status,
                    headers,
                    body,
                ) = self.request(path)

                self.assertEqual(
                    status,
                    200,
                )

                self.assertTrue(headers["Content-Type"].startswith(mime))

                self.assertEqual(
                    headers["Cache-Control"],
                    "no-store",
                )

                self.assertEqual(
                    headers["X-Content-Type-Options"],
                    "nosniff",
                )

                self.assertIn(
                    "frame-ancestors 'none'",
                    headers["Content-Security-Policy"],
                )

                self.assertNotIn(
                    "Access-Control-Allow-Origin",
                    headers,
                )

                self.assertGreater(
                    len(body),
                    100,
                )

        self.assertIn(
            b'id="decision"',
            self.request("/")[2],
        )

        self.assertIn(
            b'id="position-chart"',
            self.request("/")[2],
        )

        self.assertIn(
            b"/api/frame?",
            self.request("/dashboard.js")[2],
        )

        self.assertIn(
            b"textContent",
            self.request("/dashboard.js")[2],
        )

    def test_catalog_lists_three_drivers_and_two_ordered_decisions(self):
        status, _, body = self.request("/api/catalog")

        self.assertEqual(
            status,
            200,
        )

        catalog = json.loads(body)

        self.assertEqual(
            [row["driver_id"] for row in catalog["drivers"]],
            [
                "D01",
                "D02",
                "D03",
            ],
        )

        self.assertFalse(catalog["deployment_authorized"])

        for driver in catalog["drivers"]:
            decisions = driver["decisions"]

            self.assertEqual(
                len(decisions),
                2,
            )

            self.assertLess(
                decisions[0]["cutoff_ms"],
                decisions[1]["cutoff_ms"],
            )

            self.assertEqual(
                driver["history_fingerprint"],
                self.anchors[driver["driver_id"]],
            )

    def test_demo_replay_preserves_verified_report_and_synthetic_labels(self):
        history = self.histories[1]

        cutoff = history.records[0].report.explanation.features.observed.cutoff_ms

        query = urlencode(
            {
                "driver_id": history.driver_id,
                "cutoff_ms": cutoff,
            }
        )

        status, _, body = self.request("/api/frame?" + query)

        self.assertEqual(
            status,
            200,
        )

        frame = DashboardFrame.model_validate_json(body)

        self.assertEqual(
            frame.record,
            history.records[0],
        )

        self.assertEqual(
            frame.decision_cutoff_ms,
            cutoff,
        )

        self.assertEqual(
            frame.record.report.explanation.assumption_source,
            "synthetic_dashboard_demo",
        )

        self.assertEqual(
            frame.observations.evidence_source_modes,
            ("synthetic",),
        )

        self.assertFalse(frame.deployment_authorized)

        latest = DashboardFrame.model_validate_json(
            self.request("/api/frame?driver_id=" + history.driver_id)[2]
        )

        self.assertEqual(
            latest.record.sequence,
            2,
        )

        self.assertGreater(
            latest.decision_cutoff_ms,
            frame.decision_cutoff_ms,
        )

        self.assertNotEqual(
            latest.record.report.explanation.recommended_alternative_id,
            latest.record.report.sensitivity.robust_recommendation_id,
        )

    def test_invalid_queries_and_unknown_paths_rejected(self):
        for path in (
            "/api/frame",
            "/api/frame?driver_id=unknown",
            "/api/frame?driver_id=D01&cutoff_ms=-1",
            "/api/frame?driver_id=D01&cutoff_ms=0",
            "/api/frame?driver_id=D01&cutoff_ms=9999999999999",
            "/api/frame?driver_id=D01&driver_id=D02",
            "/api/frame?driver_id=D01&unexpected=1",
            "/api/catalog?unexpected=1",
        ):
            with self.subTest(path=path):
                status, _, body = self.request(path)

                self.assertEqual(
                    status,
                    400,
                )

                self.assertIn(
                    "error",
                    json.loads(body),
                )

        self.assertEqual(
            self.request("/unknown")[0],
            404,
        )

        self.assertEqual(
            self.request("/dashboard.js?" + "x" * 2049)[0],
            414,
        )

    def test_cross_origin_and_untrusted_hosts_rejected(self):
        for headers in (
            {
                "Host": "untrusted.example",
            },
            {
                "Origin": "https://untrusted.example",
            },
            {
                "Sec-Fetch-Site": "cross-site",
            },
        ):
            with self.subTest(headers=headers):
                status, _, _ = self.request(
                    "/api/catalog",
                    headers=headers,
                )

                self.assertEqual(
                    status,
                    403,
                )

    def test_dashboard_methods_are_read_only(self):
        for method in (
            "POST",
            "PUT",
            "DELETE",
            "PATCH",
            "OPTIONS",
        ):
            with self.subTest(method=method):
                status, _, _ = self.request(
                    "/api/catalog",
                    method=method,
                )

                self.assertEqual(
                    status,
                    405,
                )

    def test_server_requires_valid_history_anchors(self):
        with self.assertRaises(DashboardError):
            create_dashboard_server(
                self.view,
                self.histories,
                expected_history_fingerprints={
                    **self.anchors,
                    "D01": "0" * 64,
                },
                port=0,
            )

    def test_static_spa_bundle_serving_preserves_security_and_blocks_traversal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            assets.mkdir()
            (root / "index.html").write_text(
                "<!doctype html><div id='root'>SPA</div>",
                encoding="utf-8",
            )
            (assets / "app.js").write_text("console.log('ok');", encoding="utf-8")

            with create_dashboard_server(
                self.view,
                self.histories,
                expected_history_fingerprints=self.anchors,
                port=0,
                static_dir=root,
            ) as spa_server:
                thread = Thread(target=spa_server.serve_forever, daemon=True)
                thread.start()
                try:

                    def fetch(path: str, method: str = "GET"):
                        conn = HTTPConnection("127.0.0.1", spa_server.server_port, timeout=10)
                        try:
                            conn.request(method, path)
                            resp = conn.getresponse()
                            return resp.status, dict(resp.getheaders()), resp.read()
                        finally:
                            conn.close()

                    status, headers, body = fetch("/")
                    self.assertEqual(status, 200)
                    self.assertIn(b"SPA", body)
                    self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])

                    self.assertEqual(fetch("/strategy")[0], 200)
                    self.assertEqual(fetch("/assets/app.js")[0], 200)
                    self.assertEqual(fetch("/api/catalog")[0], 200)
                    self.assertEqual(fetch("/unknown")[0], 404)
                    self.assertEqual(fetch("/../secret.txt")[0], 404)
                    self.assertEqual(fetch("/", method="POST")[0], 405)
                finally:
                    spa_server.shutdown()
                    thread.join(timeout=5)

    def test_operational_health_and_access_controls(self):
        status, headers, body = self.request("/api/health")

        self.assertEqual(status, 200)

        self.assertEqual(
            headers["Cache-Control"],
            "no-store",
        )

        payload = json.loads(body)

        self.assertEqual(
            payload["status"],
            "ok",
        )

        self.assertTrue(payload["read_only"])

        self.assertFalse(payload["deployment_authorized"])

        self.assertFalse(payload["historical_readiness_checked"])

        self.assertIn(
            "request_counts",
            payload,
        )

        self.assertEqual(
            self.request(
                "/api/health",
                headers={"Host": "untrusted.example"},
            )[0],
            403,
        )

        self.assertEqual(
            self.request("/api/health?unexpected=1")[0],
            400,
        )

        self.assertEqual(
            self.request(
                "/api/health",
                method="POST",
            )[0],
            405,
        )

    def test_request_correlation_identifiers_are_unique(self):
        first = self.request("/api/catalog")

        second = self.request("/api/health")

        first_id = first[1]["X-Request-ID"]

        second_id = second[1]["X-Request-ID"]

        self.assertRegex(
            first_id,
            r"^[0-9a-f]{32}$",
        )

        self.assertRegex(
            second_id,
            r"^[0-9a-f]{32}$",
        )

        self.assertNotEqual(
            first_id,
            second_id,
        )

    def test_unexpected_backend_failure_is_sanitized_and_recovers(self):
        with patch.object(
            self.server.historical_library,
            "session_payload",
            side_effect=ValueError("Private backend implementation details"),
        ):
            status, headers, body = self.request("/api/historical/session?digest=private-reference")

        self.assertEqual(
            status,
            500,
        )

        self.assertIn(
            "X-Request-ID",
            headers,
        )

        self.assertEqual(
            json.loads(body),
            {"error": "Internal dashboard error."},
        )

        self.assertNotIn(
            b"Private backend",
            body,
        )

        self.assertEqual(
            self.request("/api/catalog")[0],
            200,
        )
