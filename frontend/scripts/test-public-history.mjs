import test from "node:test";
import assert from "node:assert/strict";

import {
  createPublicHistoricalHandler,
} from "../server/publicHistorical.mjs";

const HASH = "a".repeat(64);

const env = {
  SUPABASE_URL: "https://example.supabase.co",
  SUPABASE_PUBLISHABLE_KEY: "sb_publishable_test",
};

function request(operation, query = "", options = {}) {
  return new Request(
    "https://f1-rsai.example/api/historical/" +
      operation + query,
    options,
  );
}

test("unconfigured archive remains explicitly empty", async () => {
  const handler = createPublicHistoricalHandler(
    "catalog",
    { env: {} },
  );

  const response = await handler(request("catalog"));

  assert.equal(response.status, 200);

  const data = await response.json();

  assert.deepEqual(data.sessions, []);
  assert.equal(data.availability, "not_configured");
  assert.equal(data.deployment_authorized, false);
});

test("active historical catalog is returned with attribution", async () => {
  const handler = createPublicHistoricalHandler(
    "catalog",
    {
      env,
      fetcher: async (url, options) => {
        assert.equal(
          url.searchParams.get("active"),
          "eq.true",
        );

        assert.equal(
          options.headers.apikey,
          env.SUPABASE_PUBLISHABLE_KEY,
        );

        return Response.json([{
          import_sha256: HASH,
          source: "jolpica",
          source_license: "CC BY-NC-SA 4.0",
          upstream_uploaded_at: "2026-12-01T00:00:00Z",
          expected_races: 1,
          catalog: [{
            digest: HASH,
            source: "jolpica",
            season: 2024,
            round_number: 4,
            event_name: "Japanese Grand Prix",
            capabilities: {
              historical_replay: false,
              counterfactual_research: false,
              car_telemetry: false,
            },
          }],
        }]);
      },
    },
  );

  const response = await handler(request("catalog"));

  assert.equal(response.status, 200);

  const data = await response.json();

  assert.deepEqual(data.seasons, [2024]);

  assert.equal(
    data.sessions[0].event_name,
    "Japanese Grand Prix",
  );

  assert.equal(data.attribution.provider, "Jolpica-F1");
  assert.equal(data.deployment_authorized, false);
});

test("session requests select a specific race", async () => {
  const handler = createPublicHistoricalHandler(
    "session",
    {
      env,
      fetcher: async (url) => {
        assert.equal(
          url.searchParams.get("dataset_digest"),
          "eq." + HASH,
        );

        return Response.json([{
          session: {
            digest: HASH,
            deployment_authorized: false,
            metadata: { source: "jolpica" },
            drivers: [],
            results: [],
            laps: [],
          },
        }]);
      },
    },
  );

  const response = await handler(
    request("session", "?digest=" + HASH),
  );

  assert.equal(response.status, 200);
  assert.equal((await response.json()).digest, HASH);
});

test("invalid requests never contact the database", async () => {
  let calls = 0;

  const handler = createPublicHistoricalHandler(
    "session",
    {
      env,
      fetcher: async () => {
        calls += 1;
        throw new Error("Unexpected database request");
      },
    },
  );

  assert.equal(
    (await handler(request("session", "?digest=invalid"))).status,
    400,
  );

  assert.equal(
    (await handler(
      request("session", "?digest=" + HASH, { method: "POST" }),
    )).status,
    405,
  );

  assert.equal(
    (await handler(
      request("session", "?digest=" + HASH, {
        headers: { Origin: "https://unrelated.example" },
      }),
    )).status,
    403,
  );

  assert.equal(calls, 0);
});

test("secret keys are rejected from hosted read configuration", async () => {
  const handler = createPublicHistoricalHandler(
    "catalog",
    {
      env: {
        SUPABASE_URL: env.SUPABASE_URL,
        SUPABASE_PUBLISHABLE_KEY: "sb_secret_invalid",
      },
    },
  );

  const response = await handler(request("catalog"));

  assert.equal(response.status, 503);

  assert.ok(
    !(await response.text()).includes("sb_secret_invalid"),
  );
});

test("database failures do not expose internal configuration", async () => {
  const handler = createPublicHistoricalHandler(
    "catalog",
    {
      env,
      fetcher: async () => {
        throw new Error("Internal database failure");
      },
    },
  );

  const response = await handler(request("catalog"));

  assert.equal(response.status, 503);

  const body = await response.json();

  assert.equal(
    body.error,
    "Historical database temporarily unavailable.",
  );
});
