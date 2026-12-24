import assert from "node:assert/strict";

const base = (
  process.argv[2] ??
  "https://f1-rsai.vercel.app"
).replace(/\/$/, "");

async function get(endpoint) {
  const response = await fetch(base + endpoint, {
    headers: {
      Accept: "application/json",
      "Cache-Control": "no-cache",
    },
    signal: AbortSignal.timeout(30000),
  });

  assert.equal(
    response.status,
    200,
    endpoint + " failed",
  );

  return response.json();
}

const catalog = await get("/api/historical/catalog");

assert.equal(catalog.deployment_authorized, false);
assert.ok(Array.isArray(catalog.sessions));
assert.ok(catalog.sessions.length >= 1000);

const seasons = [
  ...new Set(catalog.sessions.map((s) => s.season)),
].sort((a, b) => a - b);

assert.equal(seasons[0], 1950);
assert.ok(seasons.at(-1) >= 2024);

for (let i = 1; i < seasons.length; i++) {
  assert.equal(seasons[i], seasons[i - 1] + 1);
}

const digests = new Set();

for (const row of catalog.sessions) {
  assert.equal(row.source, "jolpica");
  assert.match(row.digest, /^[a-f0-9]{64}$/);
  assert.ok(!digests.has(row.digest));
  digests.add(row.digest);

  assert.equal(
    row.capabilities.historical_replay,
    false,
  );

  assert.equal(
    row.capabilities.counterfactual_research,
    false,
  );
}

const japan = catalog.sessions.find(
  (row) =>
    row.season === 2024 &&
    row.round_number === 4,
);

assert.ok(japan, "2024 Japanese Grand Prix missing");

assert.match(japan.event_name, /Japanese/i);
assert.equal(japan.counts.results, 20);
assert.ok(japan.counts.laps > 0);

const samples = [
  catalog.sessions.find((s) => s.season === 1950),
  japan,
  catalog.sessions.find(
    (s) => s.season === seasons.at(-1),
  ),
];

for (const row of samples) {
  const data = await get(
    "/api/historical/session?digest=" +
    encodeURIComponent(row.digest),
  );

  assert.equal(data.digest, row.digest);

  assert.equal(
    data.metadata.season,
    row.season,
  );

  assert.equal(
    data.metadata.event_name,
    row.event_name,
  );

  assert.equal(
    data.deployment_authorized,
    false,
  );

  for (const key of [
    "drivers",
    "results",
    "laps",
    "pit_stops",
    "tyre_stints",
    "weather",
    "race_control",
  ]) {
    assert.equal(
      data[key].length,
      row.counts[key],
      key + " count mismatch",
    );
  }

  assert.equal(data.tyre_stints.length, 0);
  assert.equal(data.weather.length, 0);
  assert.equal(data.race_control.length, 0);

  assert.equal(
    data.metadata.car_telemetry_available,
    false,
  );

  console.log(
    "PASS:",
    row.season,
    row.event_name,
  );
}

const synthetic = await get("/api/catalog");

assert.equal(
  synthetic.deployment_authorized,
  false,
);

assert.ok(synthetic.drivers.length > 0);

const totals = [
  "results",
  "laps",
  "pit_stops",
].reduce((out, key) => {
  out[key] = catalog.sessions.reduce(
    (sum, row) => sum + row.counts[key],
    0,
  );

  return out;
}, {});

console.log(
  JSON.stringify({
    status: "passed",
    application_url: base,
    historical_source: "jolpica",
    oldest_season: seasons[0],
    newest_season: seasons.at(-1),
    seasons_available: seasons.length,
    races_available: catalog.sessions.length,
    ...totals,
    japanese_gp_2024_verified: true,
    synthetic_engine_preserved: true,
    deployment_authorized: false,
  }, null, 2),
);
