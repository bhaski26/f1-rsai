import { createHash } from "node:crypto";

import {
  snapshotSha256,
  snapshotText,
} from "./researchSnapshot.generated.js";

const actualDigest = createHash("sha256")
  .update(snapshotText, "utf8")
  .digest("hex");

if (actualDigest !== snapshotSha256) {
  throw new Error("Research snapshot integrity verification failed.");
}

const snapshot = JSON.parse(snapshotText);
const catalog = snapshot.catalog;

if (
  snapshot.release_version !== "1.0.0" ||
  snapshot.source_mode !== "synthetic" ||
  snapshot.publication_mode !== "precomputed_synthetic_research" ||
  snapshot.deployment_authorized !== false ||
  catalog.deployment_authorized !== false ||
  !catalog.circuit_id.startsWith("synthetic") ||
  !Array.isArray(catalog.drivers) ||
  catalog.drivers.length === 0
) {
  throw new Error("Invalid hosted research snapshot.");
}

const MAX_RESPONSE_BYTES = 4_000_000;

const historicalCatalog = {
  schema_version: "1.0.0",
  deployment_authorized: false,
  source_mode: "historical_replay",
  canonical_schema_version: 3,
  canonical_dir: "canonical",
  seasons: [],
  sessions: [],
  rejected_artifacts: [],
  availability: "not_published",
  message: "The historical archive will be connected in a subsequent update.",
};

const health = {
  status: "ok",
  release_version: "1.0.0",
  publication_mode: "precomputed_synthetic_research",
  source_mode: "synthetic",
  snapshot_sha256: snapshotSha256,
  dataset_fingerprint: catalog.dataset_fingerprint,
  deployment_authorized: false,
  read_only: true,
  historical_archive_available: false,
};

function rawJson(body, status = 200, extraHeaders = {}) {
  if (Buffer.byteLength(body, "utf8") > MAX_RESPONSE_BYTES) {
    return json(
      { error: "Response exceeds the hosted size budget." },
      503,
    );
  }

  return new Response(body, {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      ...extraHeaders,
    },
  });
}

function json(body, status = 200, extraHeaders = {}) {
  return rawJson(
    JSON.stringify(body),
    status,
    extraHeaders,
  );
}

function error(message, status = 400) {
  return json(
    {
      error: message,
      deployment_authorized: false,
    },
    status,
  );
}

function validParameters(params, allowed) {
  const seen = new Set();

  for (const key of params.keys()) {
    if (!allowed.includes(key) || seen.has(key)) {
      return false;
    }
    seen.add(key);
  }

  return true;
}

function frameResponse(params) {
  if (!validParameters(params, ["driver_id", "cutoff_ms"])) {
    return error("Unknown or duplicate request parameter.");
  }

  const driverId = params.get("driver_id");

  if (
    !driverId ||
    !Object.hasOwn(snapshot.frames, driverId)
  ) {
    return error("Unknown dashboard driver.", 404);
  }

  let cutoff = catalog.latest_view_cutoff_ms;

  if (params.has("cutoff_ms")) {
    const value = params.get("cutoff_ms");

    if (!value || !/^[0-9]{1,16}$/.test(value)) {
      return error("Invalid dashboard cutoff.");
    }

    cutoff = Number(value);
  }

  if (
    !Number.isSafeInteger(cutoff) ||
    cutoff < 0 ||
    cutoff > catalog.latest_view_cutoff_ms
  ) {
    return error("Dashboard cutoff is outside the available interval.");
  }

  const rows = snapshot.frames[driverId];

  let selected;

  for (let index = rows.length - 1; index >= 0; index -= 1) {
    if (rows[index].cutoff_ms <= cutoff) {
      selected = rows[index];
      break;
    }
  }

  if (!selected) {
    return error("No verified decision is available at this cutoff.");
  }

  const decisionAge = cutoff - selected.cutoff_ms;

  // Preserve the exact exported research record rather than
  // reserializing its numerical evidence in JavaScript.

  const body =
    selected.payload.slice(0, -1) +
    ',"requested_cutoff_ms":' + String(cutoff) +
    ',"decision_age_ms":' + String(decisionAge) +
    "}";

  return rawJson(body);
}

export function createHandler(operation) {
  return function handle(request) {
    if (request.method !== "GET") {
      return json(
        {
          error: "Only read-only GET requests are supported.",
          deployment_authorized: false,
        },
        405,
        { Allow: "GET" },
      );
    }

    const url = new URL(request.url);

    if (url.pathname.length + url.search.length > 2048) {
      return error("Request URL exceeds the permitted length.", 414);
    }

    const origin = request.headers.get("origin");

    if (
      request.headers.get("sec-fetch-site") === "cross-site" ||
      (origin !== null && origin !== url.origin)
    ) {
      return error("Cross-origin requests are not supported.", 403);
    }

    const params = url.searchParams;

    switch (operation) {
      case "catalog":
        if (params.size !== 0) {
          return error("Unexpected catalog parameters.");
        }
        return json(catalog);

      case "frame":
        return frameResponse(params);

      case "health":
        return json(health);

      case "metrics":
        return json({
          ...health,
          published_drivers: catalog.drivers.length,
          published_decisions: catalog.drivers.reduce(
            (total, driver) => total + driver.decisions.length,
            0,
          ),
        });

      case "historical_catalog":
        if (params.size !== 0) {
          return error("Unexpected historical catalog parameters.");
        }
        return json(historicalCatalog);

      case "historical_session":
      case "historical_replay":
        return error(
          "No historical race archive has been published.",
          404,
        );

      case "historical_counterfactual":
        return error(
          "Hosted historical counterfactual computation is not yet available.",
          503,
        );

      default:
        return error("Unknown API endpoint.", 404);
    }
  };
}
