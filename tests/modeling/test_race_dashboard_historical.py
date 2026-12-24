"""Acceptance tests for Phase 10 real historical Formula 1 dashboard integration."""

from __future__ import annotations

import http.client
import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from f1_rsai.dashboard.dashboard_contract import DashboardError
from f1_rsai.dashboard.dashboard_demo import build_demo_history
from f1_rsai.dashboard.dashboard_historical import HistoricalRaceLibrary
from f1_rsai.dashboard.dashboard_server import create_dashboard_server
from f1_rsai.data.canonical_race import RaceIdentity, SessionIdentity, SessionType
from f1_rsai.data.canonical_race_store import (
    canonical_race_fingerprint,
    decode_canonical_race,
    encode_canonical_race,
)


class RaceDashboardHistoricalTests(unittest.TestCase):
    """Verify real canonical F1 archive loading, causal replay, counterfactuals, and security."""

    def _require_japanese_archive(
        self,
        library: HistoricalRaceLibrary,
    ) -> str:
        for session in library.catalog_payload()["sessions"]:
            if (
                session["season"] == 2024
                and session["round_number"] == 4
                and session["session_type"] == "race"
            ):
                return str(session["digest"])

        self.skipTest("Optional 2024 Japanese GP canonical reference archive is unavailable.")
        raise AssertionError("Unreachable after skipTest.")

    def test_discovers_validated_2024_japanese_gp(self) -> None:
        lib = HistoricalRaceLibrary()
        catalog = lib.catalog_payload()

        self.assertFalse(catalog["deployment_authorized"])
        self.assertEqual(catalog["source_mode"], "historical_replay")
        self._require_japanese_archive(lib)
        self.assertIn(2024, catalog["seasons"])
        self.assertGreaterEqual(len(catalog["sessions"]), 1)

        jp = next(
            (s for s in catalog["sessions"] if s["season"] == 2024 and s["round_number"] == 4),
            None,
        )
        self.assertIsNotNone(jp)
        assert jp is not None
        self.assertEqual(jp["event_name"], "Japanese Grand Prix")
        self.assertEqual(jp["session_type"], "race")
        self.assertEqual(jp["cache_status"], "validated_canonical_v3")
        self.assertEqual(jp["counts"]["drivers"], 20)
        self.assertGreater(jp["counts"]["laps"], 800)
        self.assertFalse(jp["capabilities"]["car_telemetry"])
        self.assertFalse(jp["capabilities"]["circuit_geometry"])
        self.assertTrue(jp["capabilities"]["historical_replay"])
        self.assertTrue(jp["capabilities"]["counterfactual_research"])

    def test_multi_season_catalog_dynamically_lists_and_loads_distinct_races(self) -> None:
        """Prove season, Grand Prix, and driver selection are dynamic across seasons."""
        real_lib = HistoricalRaceLibrary()
        real_digest = self._require_japanese_archive(real_lib)
        real_bytes = (real_lib.canonical_dir / f"{real_digest}.json").read_bytes()
        real_ds = decode_canonical_race(real_bytes)

        session_2023 = SessionIdentity(
            race=RaceIdentity(season=2023, round_number=10),
            session_type=SessionType.RACE,
        )
        # Re-key a subset of drivers/laps/results into a valid schema-v3 2023 British GP artifact
        keep_ids = {"hamilton", "norris"}
        ds_2023 = real_ds.model_copy(
            update={
                "metadata": real_ds.metadata.model_copy(
                    update={
                        "session": session_2023,
                        "event_name": "British Grand Prix",
                        "circuit_id": "silverstone",
                        "circuit_name": "Silverstone Circuit",
                        "country": "United Kingdom",
                    }
                ),
                "drivers": tuple(
                    d.model_copy(update={"session": session_2023})
                    for d in real_ds.drivers
                    if d.driver_id in keep_ids
                ),
                "laps": tuple(
                    lap.model_copy(update={"session": session_2023})
                    for lap in real_ds.laps
                    if lap.driver_id in keep_ids and lap.lap_number <= 5
                ),
                "tyre_stints": (),
                "pit_stops": (),
                "weather": (),
                "race_control_events": (),
                "results": tuple(
                    r.model_copy(update={"session": session_2023})
                    for r in real_ds.results
                    if r.driver_id in keep_ids
                ),
            }
        )

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / f"{real_digest}.json").write_bytes(real_bytes)
            digest_2023 = canonical_race_fingerprint(ds_2023)
            (tmp_dir / f"{digest_2023}.json").write_bytes(encode_canonical_race(ds_2023))

            multi_lib = HistoricalRaceLibrary(canonical_dir=tmp_dir)
            cat = multi_lib.catalog_payload()
            self.assertEqual(cat["seasons"], [2024, 2023])
            self.assertEqual(len(cat["sessions"]), 2)
            self.assertEqual(cat["sessions"][0]["event_name"], "Japanese Grand Prix")
            self.assertEqual(cat["sessions"][1]["event_name"], "British Grand Prix")

            s2023 = multi_lib.session_payload(digest_2023)
            self.assertEqual(s2023["metadata"]["season"], 2023)
            self.assertEqual(s2023["metadata"]["circuit_name"], "Silverstone Circuit")
            self.assertEqual({d["driver_id"] for d in s2023["drivers"]}, keep_ids)

    def test_rejects_corrupted_cache_file_in_isolated_directory(self) -> None:
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "deadbeef.json"
            bad.write_text('{"schema_version": 99, "corrupt": true}', encoding="utf-8")
            lib = HistoricalRaceLibrary(canonical_dir=Path(tmp))
            catalog = lib.catalog_payload()

            self.assertEqual(catalog["sessions"], [])
            self.assertEqual(len(catalog["rejected_artifacts"]), 1)
            self.assertEqual(catalog["rejected_artifacts"][0]["file"], "deadbeef.json")
            with self.assertRaises(DashboardError):
                lib.session_payload("deadbeef")

    def test_session_payload_and_causal_replay_prevent_future_leakage(self) -> None:
        lib = HistoricalRaceLibrary()
        digest = self._require_japanese_archive(lib)

        session = lib.session_payload(digest)
        self.assertFalse(session["deployment_authorized"])
        self.assertFalse(session["metadata"]["car_telemetry_available"])
        self.assertFalse(session["metadata"]["circuit_geometry_available"])
        self.assertEqual(len(session["drivers"]), 20)
        self.assertEqual(len(session["results"]), 20)
        self.assertGreater(len(session["tyre_stints"]), 20)
        self.assertGreater(len(session["pit_stops"]), 10)
        self.assertGreater(len(session["race_control"]), 10)

        # Replay at Lap 5 must never expose completed_laps > 5 or later race-control events
        replay5 = lib.replay_frame_payload(digest, 5)
        replay20 = lib.replay_frame_payload(digest, 20)
        self.assertFalse(replay5["deployment_authorized"])
        self.assertFalse(replay5["historical_availability_measured"])
        self.assertEqual(replay5["lap"], 5)
        self.assertLess(replay5["cutoff_ms"], replay20["cutoff_ms"])

        for drv in replay5["drivers"]:
            if drv["completed_laps"] is not None:
                self.assertLessEqual(drv["completed_laps"], 5)

        for rc in replay5["recent_race_control"]:
            if rc["lap_number"] is not None:
                self.assertLessEqual(rc["lap_number"], 6)

        with self.assertRaises(DashboardError):
            lib.replay_frame_payload(digest, 0)
        with self.assertRaises(DashboardError):
            lib.replay_frame_payload(digest, 999)

    def test_counterfactual_separates_actual_result_and_rejects_invalid_cutoffs(self) -> None:
        lib = HistoricalRaceLibrary()
        digest = self._require_japanese_archive(lib)

        # Lap 1 is too early -> cleanly marked ineligible rather than crashing
        ineligible = lib.counterfactual_payload(digest, "norris", 1)
        self.assertFalse(ineligible["eligible"])
        self.assertFalse(ineligible["deployment_authorized"])

        # Unknown driver -> rejected
        with self.assertRaises(DashboardError):
            lib.counterfactual_payload(digest, "nonexistent_driver", 15)

        # Valid mid-race cutoff on real 2024 Japanese GP
        cf = lib.counterfactual_payload(digest, "norris", 15)
        self.assertTrue(cf["eligible"])
        self.assertFalse(cf["deployment_authorized"])
        self.assertFalse(cf["historically_calibrated"])
        self.assertEqual(cf["driver_id"], "norris")
        self.assertEqual(cf["cutoff_lap"], 15)

        self.assertGreaterEqual(
            cf["historical_input_cutoff_ms"],
            lib.replay_frame_payload(digest, 15)["cutoff_ms"],
        )
        self.assertLessEqual(len(cf["simulated_field_drivers"]), 4)
        self.assertIn("norris", cf["simulated_field_drivers"])

        # Actual historical result is strictly separated from simulated report
        self.assertEqual(cf["actual_historical_result"]["finishing_position"], 5)
        self.assertGreaterEqual(len(cf["actual_historical_result"]["actual_stints"]), 2)
        self.assertIn("report", cf)
        self.assertFalse(cf["report"]["deployment_authorized"])
        self.assertGreaterEqual(len(cf["report"]["explanation"]["alternatives"]), 2)
        self.assertIsNotNone(cf["report"]["sensitivity"])

    def test_http_historical_endpoints_enforce_security_and_validation(self) -> None:
        digest = self._require_japanese_archive(HistoricalRaceLibrary())
        view, histories = build_demo_history()
        anchors = {history.driver_id: history.fingerprint() for history in histories}
        with TemporaryDirectory() as tmp:
            dist = Path(tmp)
            (dist / "index.html").write_text(
                "<!doctype html><html><body>F1-RSAI Studio</body></html>",
                encoding="utf-8",
            )
            server = create_dashboard_server(
                view,
                histories,
                expected_history_fingerprints=anchors,
                port=0,
                static_dir=dist,
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = int(server.server_address[1])
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)

                # /historical SPA route is allowlisted
                conn.request("GET", "/historical")
                spa_resp = conn.getresponse()
                spa_body = spa_resp.read()
                self.assertEqual(spa_resp.status, 200)
                self.assertIn(b"F1-RSAI Studio", spa_body)

                # GET /api/historical/catalog succeeds
                conn.request("GET", "/api/historical/catalog")
                cat_resp = conn.getresponse()
                cat_data = json.loads(cat_resp.read().decode("utf-8"))
                self.assertEqual(cat_resp.status, 200)
                self.assertEqual(cat_resp.getheader("X-Content-Type-Options"), "nosniff")
                self.assertGreaterEqual(len(cat_data["sessions"]), 1)
                self.assertIn(digest, [session["digest"] for session in cat_data["sessions"]])

                # GET /api/historical/replay validates lap query
                conn.request("GET", f"/api/historical/replay?digest={digest}&lap=10")
                rep_resp = conn.getresponse()
                rep_data = json.loads(rep_resp.read().decode("utf-8"))
                self.assertEqual(rep_resp.status, 200)
                self.assertEqual(rep_data["lap"], 10)

                # Invalid lap query returns 400
                conn.request("GET", f"/api/historical/replay?digest={digest}&lap=abc")
                bad_resp = conn.getresponse()
                bad_resp.read()
                self.assertEqual(bad_resp.status, 400)

                # Non-GET method returns 405
                conn.request("POST", "/api/historical/catalog")
                post_resp = conn.getresponse()
                post_resp.read()
                self.assertEqual(post_resp.status, 405)

                # Cross-origin request returns 403
                conn.request(
                    "GET",
                    "/api/historical/catalog",
                    headers={"Origin": "https://evil.example"},
                )
                origin_resp = conn.getresponse()
                origin_resp.read()
                self.assertEqual(origin_resp.status, 403)
                conn.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
