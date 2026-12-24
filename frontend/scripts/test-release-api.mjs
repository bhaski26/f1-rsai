import assert from "node:assert/strict";
import test from "node:test";

import { createHandler } from "../server/research.mjs";

function request(operation, query = "", options = {}) {
  return createHandler(operation)(
    new Request(
      "https://f1-rsai.example/api/test" + query,
      options,
    ),
  );
}

test("release health and verified catalog", async () => {
  const response = request("health");
  assert.equal(response.status, 200);

  const health = await response.json();

  assert.equal(health.release_version, "1.0.0");
  assert.equal(health.deployment_authorized, false);
  assert.equal(health.source_mode, "synthetic");

  const catalog = await request("catalog").json();

  assert.ok(catalog.drivers.length > 0);
  assert.equal(
    catalog.dataset_fingerprint,
    health.dataset_fingerprint,
  );
});

test("every driver and decision remains selectable", async () => {
  const catalog = await request("catalog").json();

  for (const driver of catalog.drivers) {
    for (let index = 0; index < driver.decisions.length; index += 1) {
      const decision = driver.decisions[index];

      const query = new URLSearchParams({
        driver_id: driver.driver_id,
        cutoff_ms: String(decision.cutoff_ms),
      });

      const response = request("frame", "?" + query);

      assert.equal(response.status, 200);

      const frame = await response.json();

      assert.equal(frame.driver_id, driver.driver_id);
      assert.equal(frame.decision_cutoff_ms, decision.cutoff_ms);
      assert.equal(frame.decision_age_ms, 0);
      assert.equal(frame.deployment_authorized, false);
      assert.equal(
        frame.dataset_fingerprint,
        catalog.dataset_fingerprint,
      );
      assert.equal(
        frame.record.report_fingerprint,
        decision.report_fingerprint,
      );

      const boundary = index + 1 < driver.decisions.length
        ? driver.decisions[index + 1].cutoff_ms - 1
        : catalog.latest_view_cutoff_ms;

      query.set("cutoff_ms", String(boundary));

      const later = await request("frame", "?" + query).json();

      assert.equal(later.record_fingerprint, frame.record_fingerprint);
      assert.equal(later.decision_cutoff_ms, decision.cutoff_ms);
      assert.equal(later.requested_cutoff_ms, boundary);
      assert.equal(
        later.decision_age_ms,
        boundary - decision.cutoff_ms,
      );
    }

    const latest = request(
      "frame",
      "?driver_id=" + encodeURIComponent(driver.driver_id),
    );

    assert.equal(latest.status, 200);
  }
});

test("invalid requests are rejected", async () => {
  const catalog = await request("catalog").json();

  const driver = encodeURIComponent(
    catalog.drivers[0].driver_id,
  );

  for (const value of ["-1", "abc", "1.5", "9999999999999999"]) {
    const response = request(
      "frame",
      "?driver_id=" + driver + "&cutoff_ms=" + value,
    );
    assert.equal(response.status, 400);
  }

  assert.equal(
    request(
      "frame",
      "?driver_id=" + driver + "&driver_id=" + driver,
    ).status,
    400,
  );

  assert.equal(
    request("frame", "?driver_id=unknown").status,
    404,
  );

  assert.equal(
    request("catalog", "", { method: "POST" }).status,
    405,
  );

  assert.equal(
    request("catalog", "", {
      headers: { Origin: "https://unrelated.example" },
    }).status,
    403,
  );
});

test("historical archive remains explicitly unpublished", async () => {
  const archive = await request("historical_catalog").json();

  assert.deepEqual(archive.seasons, []);
  assert.deepEqual(archive.sessions, []);
  assert.equal(archive.availability, "not_published");
  assert.equal(archive.deployment_authorized, false);

  assert.equal(request("historical_session").status, 404);
  assert.equal(request("historical_replay").status, 404);
  assert.equal(request("historical_counterfactual").status, 503);
});
