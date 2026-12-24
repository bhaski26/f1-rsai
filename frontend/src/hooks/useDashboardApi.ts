import { useQueries, useQuery } from "@tanstack/react-query";
import { fetchCatalog, fetchFrame } from "../services/apiClient";
import type { DashboardCatalog, DashboardFrame } from "../types/dashboard";

export function useCatalogQuery() {
  return useQuery<DashboardCatalog, Error>({
    queryKey: ["dashboard", "catalog"],
    queryFn: ({ signal }) => fetchCatalog(signal),
    staleTime: 60_000,
    retry: 1,
  });
}

export function useFrameQuery(params: {
  driverId: string | null;
  cutoffMs: number | null;
  datasetFingerprint?: string;
}) {
  return useQuery<DashboardFrame, Error>({
    queryKey: ["dashboard", "frame", params.driverId, params.cutoffMs],
    queryFn: ({ signal }) =>
      fetchFrame({
        driverId: params.driverId!,
        cutoffMs: params.cutoffMs ?? undefined,
        expectedDatasetFingerprint: params.datasetFingerprint,
        signal,
      }),
    enabled: Boolean(params.driverId && params.cutoffMs !== null),
    staleTime: 5 * 60_000,
    placeholderData: (prev) => prev,
    retry: 1,
  });
}

export function useDriverHistoryFrames(params: {
  driverId: string | null;
  cutoffs: number[];
  datasetFingerprint?: string;
  enabled: boolean;
}) {
  return useQueries({
    queries: params.cutoffs.map((cutoffMs) => ({
      queryKey: ["dashboard", "frame", params.driverId, cutoffMs],
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        fetchFrame({
          driverId: params.driverId!,
          cutoffMs,
          expectedDatasetFingerprint: params.datasetFingerprint,
          signal,
        }),
      enabled: params.enabled && Boolean(params.driverId),
      staleTime: 5 * 60_000,
      retry: 1,
    })),
  });
}
