import assert from "node:assert/strict";

const input = process.argv[2];

if (!input) {
  throw new Error(
    "Usage: node scripts/check-deployment.mjs https://your-app.vercel.app",
  );
}

const base = new URL(input);

if (base.protocol !== "https:") {
  throw new Error("The deployed application must use HTTPS.");
}

async function getJson(route) {
  const response = await fetch(new URL(route, base), {
    headers: { Accept: "application/json" },
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(
      route + " returned HTTP " + response.status,
    );
  }

  assert.ok(
    response.headers.get("content-type")?.includes("application/json"),
  );

  return response.json();
}

for (const route of ["/", "/historical", "/strategy"]) {
  const response = await fetch(new URL(route, base));

  assert.equal(response.status, 200);
  assert.ok(
    response.headers.get("content-type")?.includes("text/html"),
  );

  console.log("PASS: " + route);
}

const health = await getJson("/api/health");
assert.equal(health.release_version, "1.0.0");
assert.equal(health.deployment_authorized, false);
assert.equal(health.source_mode, "synthetic");

const catalog = await getJson("/api/catalog");
assert.ok(catalog.drivers.length > 0);
assert.equal(catalog.dataset_fingerprint, health.dataset_fingerprint);

let checked = 0;

for (const driver of catalog.drivers) {
  for (const point of driver.decisions) {
    const query = new URLSearchParams({
      driver_id: driver.driver_id,
      cutoff_ms: String(point.cutoff_ms),
    });

    const frame = await getJson("/api/frame?" + query);

    assert.equal(frame.driver_id, driver.driver_id);
    assert.equal(frame.decision_cutoff_ms, point.cutoff_ms);
    assert.equal(frame.dataset_fingerprint, catalog.dataset_fingerprint);
    assert.equal(frame.deployment_authorized, false);

    checked += 1;
  }
}

const historical = await getJson("/api/historical/catalog");

assert.deepEqual(historical.sessions, []);
assert.deepEqual(historical.seasons, []);

const forbidden = await fetch(new URL("/api/catalog", base), {
  method: "POST",
});

assert.equal(forbidden.status, 405);

console.log(JSON.stringify({
  status: "passed",
  release_version: health.release_version,
  application_url: base.origin,
  drivers_verified: catalog.drivers.length,
  decisions_verified: checked,
  snapshot_sha256: health.snapshot_sha256,
  historical_archive_available: false,
  deployment_authorized: false,
}, null, 2));
