import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { useCatalogQuery, useFrameQuery } from "../hooks/useDashboardApi";
import { useKeyboardShortcuts } from "../hooks/useKeyboardShortcuts";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore } from "../stores/useSettingsStore";
import type {
  DashboardCatalog,
  DashboardDecisionPoint,
  DashboardDriverIndex,
  DashboardFrame,
  ExplainedAlternative,
} from "../types/dashboard";

export interface StrategyContextValue {
  catalog: DashboardCatalog | undefined;
  catalogLoading: boolean;
  catalogError: Error | null;
  refetchCatalog: () => void;
  frame: DashboardFrame | undefined;
  frameLoading: boolean;
  frameFetching: boolean;
  frameError: Error | null;
  refetchFrame: () => void;
  selectedDriverId: string | null;
  currentDriverIndex: DashboardDriverIndex | undefined;
  decisions: DashboardDecisionPoint[];
  decisionIndex: number;
  selectedCutoffMs: number | null;
  selectedAlternativeId: string | null;
  selectedAlternative: ExplainedAlternative | undefined;
  isPlaying: boolean;
  selectDriver: (driverId: string) => void;
  selectDecisionIndex: (index: number) => void;
  selectAlternative: (alternativeId: string) => void;
  stepPrev: () => void;
  stepNext: () => void;
  jumpStart: () => void;
  jumpLatest: () => void;
  togglePlay: () => void;
  stopPlayback: () => void;
}

const StrategyContext = createContext<StrategyContextValue | null>(null);

export function StrategyProvider({ children }: { children: ReactNode }) {
  const playbackSpeedMs = useSettingsStore((s) => s.settings.playbackSpeedMs);
  const defaultDecisionMode = useSettingsStore((s) => s.settings.defaultDecisionMode);
  const syncSystemTheme = useSettingsStore((s) => s.syncSystemTheme);
  const notify = useNotificationStore((s) => s.notify);

  const catalogQuery = useCatalogQuery();
  const catalog = catalogQuery.data;

  const [selectedDriverId, setSelectedDriverId] = useState<string | null>(null);
  const [decisionIndex, setDecisionIndex] = useState<number>(0);
  const [selectedAlternativeId, setSelectedAlternativeId] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);

  const prevCatalogErrRef = useRef<boolean>(false);
  const prevRecRef = useRef<string | null>(null);

  // Listen for OS color-scheme changes when System theme is active
  useEffect(() => {
    if (!window.matchMedia) return;
    const mq = window.matchMedia("(prefers-color-scheme: light)");
    const listener = () => syncSystemTheme();
    mq.addEventListener("change", listener);
    return () => mq.removeEventListener("change", listener);
  }, [syncSystemTheme]);

  // Genuine backend connection / restoration notifications
  useEffect(() => {
    if (catalogQuery.error) {
      if (!prevCatalogErrRef.current) {
        prevCatalogErrRef.current = true;
        notify({
          severity: "error",
          title: "Backend connection failed",
          detail: catalogQuery.error.message,
          essential: true,
        });
      }
    } else if (catalog && prevCatalogErrRef.current) {
      prevCatalogErrRef.current = false;
      notify({
        severity: "success",
        title: "Backend connection restored",
        detail: `Loaded ${catalog.drivers.length} verified driver histories.`,
        essential: true,
      });
    }
  }, [catalogQuery.error, catalog, notify]);

  // Initialize focus driver to first driver showing Ref vs Robust divergence
  useEffect(() => {
    if (!catalog || selectedDriverId !== null) return;
    const interesting = catalog.drivers.find((d) => {
      const last = d.decisions[d.decisions.length - 1];
      return (
        last &&
        last.robust_recommendation_id !== null &&
        last.robust_recommendation_id !== last.reference_recommendation_id
      );
    });
    const chosen = interesting ?? catalog.drivers[0];
    if (chosen) {
      setSelectedDriverId(chosen.driver_id);
      setDecisionIndex(
        defaultDecisionMode === "first" ? 0 : Math.max(0, chosen.decisions.length - 1),
      );
    }
  }, [catalog, selectedDriverId, defaultDecisionMode]);

  const currentDriverIndex = useMemo(
    () => catalog?.drivers.find((d) => d.driver_id === selectedDriverId),
    [catalog, selectedDriverId],
  );

  const decisions = useMemo(
    () => currentDriverIndex?.decisions ?? [],
    [currentDriverIndex],
  );

  const clampedIndex = Math.min(Math.max(0, decisionIndex), Math.max(0, decisions.length - 1));
  const selectedDecision = decisions[clampedIndex];
  const selectedCutoffMs = selectedDecision?.cutoff_ms ?? null;

  const frameQuery = useFrameQuery({
    driverId: selectedDriverId,
    cutoffMs: selectedCutoffMs,
    datasetFingerprint: catalog?.dataset_fingerprint,
  });

  const frame = frameQuery.data;

  // Notify on genuine recommendation shift during replay
  useEffect(() => {
    if (!frame) return;
    const rec = `${frame.driver_id}:${frame.record.report.explanation.recommended_alternative_id}`;
    if (
      isPlaying &&
      prevRecRef.current !== null &&
      prevRecRef.current.startsWith(`${frame.driver_id}:`) &&
      prevRecRef.current !== rec
    ) {
      notify({
        severity: "warning",
        title: `Recommendation changed (${frame.driver_id})`,
        detail: `Cutoff #${frame.record.sequence} switched to ${frame.record.report.explanation.recommended_alternative_id}.`,
      });
    }
    prevRecRef.current = rec;
  }, [frame, isPlaying, notify]);

  useEffect(() => {
    if (!frame) return;
    const alts = frame.record.report.explanation.alternatives;
    const stillValid = alts.some((a) => a.alternative_id === selectedAlternativeId);
    if (!stillValid) {
      setSelectedAlternativeId(frame.record.report.explanation.recommended_alternative_id);
    }
  }, [frame, selectedAlternativeId]);

  const selectedAlternative = useMemo(() => {
    if (!frame) return undefined;
    const alts = frame.record.report.explanation.alternatives;
    return (
      alts.find((a) => a.alternative_id === selectedAlternativeId) ??
      alts.find((a) => a.alternative_id === frame.record.report.explanation.recommended_alternative_id) ??
      alts[0]
    );
  }, [frame, selectedAlternativeId]);

  const stopPlayback = useCallback(() => setIsPlaying(false), []);

  const selectDriver = useCallback(
    (driverId: string) => {
      if (!catalog) return;
      const target = catalog.drivers.find((d) => d.driver_id === driverId);
      if (!target) return;
      setIsPlaying(false);
      setSelectedDriverId(driverId);
      setDecisionIndex(Math.max(0, target.decisions.length - 1));
      setSelectedAlternativeId(null);
    },
    [catalog],
  );

  const selectDecisionIndex = useCallback(
    (index: number) => {
      if (!decisions.length) return;
      setIsPlaying(false);
      setDecisionIndex(Math.min(Math.max(0, index), decisions.length - 1));
    },
    [decisions.length],
  );

  const stepPrev = useCallback(() => {
    setIsPlaying(false);
    setDecisionIndex((prev) => Math.max(0, prev - 1));
  }, []);

  const stepNext = useCallback(() => {
    setIsPlaying(false);
    setDecisionIndex((prev) => Math.min(Math.max(0, decisions.length - 1), prev + 1));
  }, [decisions.length]);

  const jumpStart = useCallback(() => {
    setIsPlaying(false);
    setDecisionIndex(0);
  }, []);

  const jumpLatest = useCallback(() => {
    setIsPlaying(false);
    setDecisionIndex(Math.max(0, decisions.length - 1));
  }, [decisions.length]);

  const togglePlay = useCallback(() => {
    if (decisions.length < 2) return;
    setIsPlaying((prev) => {
      if (prev) return false;
      if (clampedIndex >= decisions.length - 1) {
        setDecisionIndex(0);
      }
      return true;
    });
  }, [decisions.length, clampedIndex]);

  useEffect(() => {
    if (!isPlaying || decisions.length < 2) return;
    const id = window.setInterval(() => {
      setDecisionIndex((prev) => {
        if (prev >= decisions.length - 1) {
          setIsPlaying(false);
          notify({
            severity: "info",
            title: "Historical replay completed",
            detail: `Reached latest verified cutoff (#${decisions.length}) for ${selectedDriverId ?? "driver"}.`,
          });
          return prev;
        }
        return prev + 1;
      });
    }, playbackSpeedMs);

    return () => window.clearInterval(id);
  }, [isPlaying, decisions.length, playbackSpeedMs, notify, selectedDriverId]);

  useKeyboardShortcuts({
    onPrev: stepPrev,
    onNext: stepNext,
    onTogglePlay: togglePlay,
    onLatest: jumpLatest,
  });

  const value: StrategyContextValue = {
    catalog,
    catalogLoading: catalogQuery.isLoading,
    catalogError: catalogQuery.error,
    refetchCatalog: () => void catalogQuery.refetch(),
    frame,
    frameLoading: frameQuery.isLoading,
    frameFetching: frameQuery.isFetching,
    frameError: frameQuery.error,
    refetchFrame: () => void frameQuery.refetch(),
    selectedDriverId,
    currentDriverIndex,
    decisions,
    decisionIndex: clampedIndex,
    selectedCutoffMs,
    selectedAlternativeId: selectedAlternative?.alternative_id ?? selectedAlternativeId,
    selectedAlternative,
    isPlaying,
    selectDriver,
    selectDecisionIndex,
    selectAlternative: setSelectedAlternativeId,
    stepPrev,
    stepNext,
    jumpStart,
    jumpLatest,
    togglePlay,
    stopPlayback,
  };

  return <StrategyContext.Provider value={value}>{children}</StrategyContext.Provider>;
}

export function useStrategy(): StrategyContextValue {
  const ctx = useContext(StrategyContext);
  if (!ctx) {
    throw new Error("useStrategy must be used within StrategyProvider.");
  }
  return ctx;
}
