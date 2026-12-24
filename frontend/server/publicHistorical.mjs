const MAX_RESPONSE_BYTES = 4_000_000;

const DIGEST = /^[a-f0-9]{64}$/;

const ATTRIBUTION = {
  provider: "Jolpica-F1",
  source_url: "https://github.com/jolpica/jolpica-f1",
  license: "CC BY-NC-SA 4.0",
  license_url:
    "https://creativecommons.org/licenses/by-nc-sa/4.0/",
};

function json(value, status = 200, extra = {}) {
  const body = JSON.stringify(value);

  if (Buffer.byteLength(body) > MAX_RESPONSE_BYTES) {
    return new Response(
      JSON.stringify({
        error: "Historical response exceeds size budget.",
      }),
      {
        status: 503,
        headers: {
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
        },
      },
    );
  }

  return new Response(body, {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      ...extra,
    },
  });
}

function emptyCatalog(availability) {
  return {
    schema_version: "1.0.0",
    deployment_authorized: false,
    source_mode: "historical_replay",
    canonical_schema_version: 0,
    canonical_dir: "jolpica",
    seasons: [],
    sessions: [],
    rejected_artifacts: [],
    availability,
    attribution: ATTRIBUTION,
  };
}

function validateRequest(request) {
  if (request.method !== "GET") {
    return json(
      { error: "Only read-only GET requests are supported." },
      405,
      { Allow: "GET" },
    );
  }

  const url = new URL(request.url);

  if (url.pathname.length + url.search.length > 2048) {
    return json({ error: "Request URL is too long." }, 414);
  }

  const origin = request.headers.get("origin");

  if (
    request.headers.get("sec-fetch-site") === "cross-site" ||
    (origin !== null && origin !== url.origin)
  ) {
    return json({ error: "Cross-origin request denied." }, 403);
  }

  return null;
}

function databaseConfig(env) {
  const url = env.SUPABASE_URL;
  const key = env.SUPABASE_PUBLISHABLE_KEY;

  if (!url && !key) {
    return null;
  }

  if (
    !url ||
    !key ||
    !key.startsWith("sb_publishable_")
  ) {
    throw new Error("Historical database configuration is incomplete.");
  }

  const parsed = new URL(url);

  if (
    parsed.protocol !== "https:" ||
    !/^[a-z0-9-]+\.supabase\.co$/.test(parsed.hostname) ||
    parsed.username ||
    parsed.password ||
    parsed.search ||
    parsed.hash ||
    parsed.pathname !== "/"
  ) {
    throw new Error("Invalid Supabase project URL.");
  }

  return { url: parsed.origin, key };
}

async function readBoundedJson(response) {
  if (!response.ok || !response.body) {
    throw new Error("Historical database request failed.");
  }

  const reader = response.body.getReader();
  const chunks = [];
  let size = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();

      if (done) {
        break;
      }

      size += value.byteLength;

      if (size > MAX_RESPONSE_BYTES) {
        await reader.cancel();
        throw new Error("Historical database response too large.");
      }

      chunks.push(Buffer.from(value));
    }
  } finally {
    reader.releaseLock();
  }

  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

async function readRows(
  config,
  fetcher,
  table,
  parameters,
  signal,
) {
  const url = new URL("/rest/v1/" + table, config.url);

  for (const [key, value] of Object.entries(parameters)) {
    url.searchParams.set(key, value);
  }

  const response = await fetcher(url, {
    method: "GET",
    headers: {
      apikey: config.key,
      Accept: "application/json",
    },
    signal: AbortSignal.any([
      signal,
      AbortSignal.timeout(12000),
    ]),
    cache: "no-store",
  });

  const rows = await readBoundedJson(response);

  if (!Array.isArray(rows) || rows.length > 1) {
    throw new Error("Ambiguous historical database response.");
  }

  return rows;
}

function catalogIsValid(row) {
  if (
    !DIGEST.test(row.import_sha256) ||
    row.source !== "jolpica" ||
    !Array.isArray(row.catalog) ||
    row.catalog.length !== row.expected_races
  ) {
    return false;
  }

  const identities = new Set();

  for (const race of row.catalog) {
    if (
      !race ||
      !DIGEST.test(race.digest) ||
      race.source !== "jolpica" ||
      !Number.isInteger(race.season) ||
      race.season < 1950 ||
      !Number.isInteger(race.round_number) ||
      race.round_number < 1 ||
      typeof race.event_name !== "string" ||
      race.capabilities?.historical_replay !== false ||
      race.capabilities?.counterfactual_research !== false ||
      race.capabilities?.car_telemetry !== false ||
      identities.has(race.digest)
    ) {
      return false;
    }

    identities.add(race.digest);
  }

  return true;
}

export function createPublicHistoricalHandler(
  operation,
  {
    env = process.env,
    fetcher = fetch,
  } = {},
) {
  return async function handle(request) {
    const rejected = validateRequest(request);

    if (rejected) {
      return rejected;
    }

    const url = new URL(request.url);

    if (operation === "catalog" && url.searchParams.size !== 0) {
      return json({ error: "Unexpected catalog parameters." }, 400);
    }

    let digest = null;

    if (operation === "session") {
      digest = url.searchParams.get("digest");

      if (
        url.searchParams.size !== 1 ||
        !digest ||
        !DIGEST.test(digest)
      ) {
        return json({ error: "Invalid historical race digest." }, 400);
      }
    }

    try {
      const config = databaseConfig(env);

      if (!config) {
        return operation === "catalog"
          ? json(emptyCatalog("not_configured"))
          : json({ error: "Historical archive unavailable." }, 404);
      }

      if (operation === "catalog") {
        const rows = await readRows(
          config,
          fetcher,
          "f1rsai_history_imports",
          {
            select:
              "import_sha256,source,source_license,upstream_uploaded_at,expected_races,catalog",
            active: "eq.true",
            limit: "2",
          },
          request.signal,
        );

        if (rows.length === 0) {
          return json(emptyCatalog("awaiting_ingestion"));
        }

        const row = rows[0];

        if (!catalogIsValid(row)) {
          throw new Error("Historical catalog failed validation.");
        }

        return json({
          ...emptyCatalog("available"),
          sessions: row.catalog,
          seasons: [
            ...new Set(row.catalog.map((race) => race.season)),
          ].sort((left, right) => right - left),
          source_snapshot_sha256: row.import_sha256,
          source_uploaded_at: row.upstream_uploaded_at,
        });
      }

      if (operation === "session") {
        const rows = await readRows(
          config,
          fetcher,
          "f1rsai_historical_races",
          {
            select: "session",
            dataset_digest: "eq." + digest,
            limit: "2",
          },
          request.signal,
        );

        if (rows.length === 0) {
          return json({ error: "Historical race not found." }, 404);
        }

        const session = rows[0].session;

        if (
          !session ||
          session.digest !== digest ||
          session.deployment_authorized !== false ||
          session.metadata?.source !== "jolpica" ||
          !Array.isArray(session.drivers) ||
          !Array.isArray(session.results) ||
          !Array.isArray(session.laps)
        ) {
          throw new Error("Historical session failed validation.");
        }

        return json({
          ...session,
          attribution: ATTRIBUTION,
        });
      }

      return json({ error: "Unknown historical operation." }, 404);
    } catch {
      return json(
        {
          error: "Historical database temporarily unavailable.",
          deployment_authorized: false,
        },
        503,
      );
    }
  };
}
