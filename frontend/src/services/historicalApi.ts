import { useQuery } from "@tanstack/react-query";
import type {
  HistoricalCatalog,
  HistoricalCounterfactualResponse,
  HistoricalReplayFrame,
  HistoricalSessionData,
} from "../types/historical";
import { DashboardApiError } from "./apiClient";

async function getHistoricalJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, {
    method: "GET",
    cache: "no-store",
    headers: { Accept: "application/json" },
    signal,
  });
  const body = (await response.json()) as { error?: string };
  if (!response.ok) {
    throw new DashboardApiError(
      body.error ?? `Historical API request failed (HTTP ${response.status}).`,
      response.status,
    );
  }
  return body as unknown as T;
}

export function useHistoricalCatalog() {
  return useQuery<HistoricalCatalog, Error>({
    queryKey: ["historical", "catalog"],
    queryFn: ({ signal }) => getHistoricalJson<HistoricalCatalog>("/api/historical/catalog", signal),
    staleTime: 5 * 60_000,
    retry: 1,
  });
}

export function useHistoricalSession(digest: string | null) {
  return useQuery<HistoricalSessionData, Error>({
    queryKey: ["historical", "session", digest],
    queryFn: ({ signal }) =>
      getHistoricalJson<HistoricalSessionData>(
        `/api/historical/session?digest=${encodeURIComponent(digest!)}`,
        signal,
      ),
    enabled: Boolean(digest),
    staleTime: 10 * 60_000,
    retry: 1,
  });
}

export function useHistoricalReplayFrame(digest: string | null, lap: number | null) {
  return useQuery<HistoricalReplayFrame, Error>({
    queryKey: ["historical", "replay", digest, lap],
    queryFn: ({ signal }) =>
      getHistoricalJson<HistoricalReplayFrame>(
        `/api/historical/replay?digest=${encodeURIComponent(digest!)}&lap=${lap}`,
        signal,
      ),
    enabled: Boolean(digest && lap !== null && lap >= 1),
    staleTime: 10 * 60_000,
    placeholderData: (prev) => prev,
    retry: 1,
  });
}

export function useHistoricalCounterfactual(params: {
  digest: string | null;
  driverId: string | null;
  lap: number | null;
  enabled: boolean;
}) {
  return useQuery<HistoricalCounterfactualResponse, Error>({
    queryKey: ["historical", "counterfactual", params.digest, params.driverId, params.lap],
    queryFn: ({ signal }) => {
      const qs = new URLSearchParams({
        digest: params.digest!,
        driver_id: params.driverId!,
        lap: String(params.lap!),
      });
      return getHistoricalJson<HistoricalCounterfactualResponse>(
        `/api/historical/counterfactual?${qs.toString()}`,
        signal,
      );
    },
    enabled: params.enabled && Boolean(params.digest && params.driverId && params.lap),
    staleTime: 10 * 60_000,
    retry: 0,
  });
}
