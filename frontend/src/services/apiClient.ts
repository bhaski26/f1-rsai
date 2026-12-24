import type { DashboardCatalog, DashboardFrame } from "../types/dashboard";
import { validateCatalog, validateFrame } from "./validators";

export class DashboardApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "DashboardApiError";
    this.status = status;
  }
}

async function fetchJson(path: string, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch(path, {
    method: "GET",
    cache: "no-store",
    headers: { Accept: "application/json" },
    signal,
  });

  let body: unknown;
  try {
    body = await response.json();
  } catch {
    throw new DashboardApiError(
      `Non-JSON response from dashboard server (HTTP ${response.status}).`,
      response.status,
    );
  }

  if (!response.ok) {
    const errMsg =
      typeof body === "object" &&
      body !== null &&
      "error" in body &&
      typeof (body as { error: unknown }).error === "string"
        ? (body as { error: string }).error
        : `Dashboard request failed (HTTP ${response.status}).`;
    throw new DashboardApiError(errMsg, response.status);
  }

  return body;
}

export async function fetchCatalog(signal?: AbortSignal): Promise<DashboardCatalog> {
  const raw = await fetchJson("/api/catalog", signal);
  return validateCatalog(raw);
}

export async function fetchFrame(params: {
  driverId: string;
  cutoffMs?: number;
  expectedDatasetFingerprint?: string;
  signal?: AbortSignal;
}): Promise<DashboardFrame> {
  const search = new URLSearchParams({ driver_id: params.driverId });
  if (params.cutoffMs !== undefined) {
    search.set("cutoff_ms", String(params.cutoffMs));
  }
  const raw = await fetchJson(`/api/frame?${search.toString()}`, params.signal);
  return validateFrame(raw, params.expectedDatasetFingerprint);
}
