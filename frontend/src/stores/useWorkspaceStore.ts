import { create } from "zustand";
import {
  WorkspaceStoreSchema,
  type WorkspaceRecord,
} from "../schemas/dashboardSchemas";
import type { LayoutPreset } from "./useSettingsStore";

const STORAGE_KEY = "f1_rsai_studio_workspaces_v1";

interface PersistedWorkspaces {
  version: 1;
  activeWorkspaceId: string | null;
  onboardingCompleted: boolean;
  workspaces: WorkspaceRecord[];
}

function loadState(): PersistedWorkspaces {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return {
        version: 1,
        activeWorkspaceId: null,
        onboardingCompleted: false,
        workspaces: [],
      };
    }
    const parsed = WorkspaceStoreSchema.safeParse(JSON.parse(raw));
    if (parsed.success) return parsed.data;
  } catch {
    // Fallback to clean state
  }
  return {
    version: 1,
    activeWorkspaceId: null,
    onboardingCompleted: false,
    workspaces: [],
  };
}

function persistState(state: PersistedWorkspaces) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // Ignore quota errors
  }
}

function makeId(): string {
  return `ws_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

interface WorkspaceStore extends PersistedWorkspaces {
  createWorkspace: (params: {
    name: string;
    sessionKey?: string | null;
    circuitId?: string | null;
    datasetFingerprint?: string | null;
    selectedDriverId?: string | null;
    layoutPreset?: LayoutPreset;
  }) => WorkspaceRecord;
  openWorkspace: (id: string) => void;
  closeWorkspace: () => void;
  renameWorkspace: (id: string, name: string) => void;
  duplicateWorkspace: (id: string) => WorkspaceRecord | null;
  deleteWorkspace: (id: string) => void;
  toggleDecisionBookmark: (item: {
    driverId: string;
    sequence: number;
    cutoffMs: number;
    recommendationId: string;
  }) => boolean;
  toggleStrategyBookmark: (alternativeId: string) => boolean;
  setOnboardingCompleted: (done: boolean) => void;
  clearAllWorkspaces: () => void;
}

const initial = loadState();

export const useWorkspaceStore = create<WorkspaceStore>((set, get) => {
  const commit = (partial: Partial<PersistedWorkspaces>) => {
    const next: PersistedWorkspaces = {
      version: 1,
      activeWorkspaceId:
        partial.activeWorkspaceId !== undefined
          ? partial.activeWorkspaceId
          : get().activeWorkspaceId,
      onboardingCompleted:
        partial.onboardingCompleted !== undefined
          ? partial.onboardingCompleted
          : get().onboardingCompleted,
      workspaces: partial.workspaces ?? get().workspaces,
    };
    persistState(next);
    set(next);
  };

  const ensureActive = (): WorkspaceRecord => {
    const cur = get();
    const found = cur.workspaces.find((w) => w.id === cur.activeWorkspaceId);
    if (found) return found;
    return get().createWorkspace({ name: "Active Research Session" });
  };

  return {
    ...initial,

    createWorkspace: (params) => {
      const now = new Date().toISOString();
      const record: WorkspaceRecord = {
        id: makeId(),
        name: params.name.trim() || "Untitled Workspace",
        createdAt: now,
        updatedAt: now,
        sessionKey: params.sessionKey ?? null,
        circuitId: params.circuitId ?? null,
        datasetFingerprint: params.datasetFingerprint ?? null,
        selectedDriverId: params.selectedDriverId ?? null,
        layoutPreset: params.layoutPreset ?? "race_strategist",
        bookmarkedDecisions: [],
        bookmarkedStrategies: [],
        comparisonStrategies: [],
      };
      commit({
        activeWorkspaceId: record.id,
        workspaces: [record, ...get().workspaces],
      });
      return record;
    },

    openWorkspace: (id) => {
      const exists = get().workspaces.some((w) => w.id === id);
      if (!exists) return;
      const now = new Date().toISOString();
      const updated = get().workspaces.map((w) =>
        w.id === id ? { ...w, updatedAt: now } : w,
      );
      commit({ activeWorkspaceId: id, workspaces: updated });
    },

    closeWorkspace: () => commit({ activeWorkspaceId: null }),

    renameWorkspace: (id, name) => {
      const clean = name.trim();
      if (!clean) return;
      const now = new Date().toISOString();
      commit({
        workspaces: get().workspaces.map((w) =>
          w.id === id ? { ...w, name: clean, updatedAt: now } : w,
        ),
      });
    },

    duplicateWorkspace: (id) => {
      const orig = get().workspaces.find((w) => w.id === id);
      if (!orig) return null;
      const now = new Date().toISOString();
      const copy: WorkspaceRecord = {
        ...orig,
        id: makeId(),
        name: `${orig.name} (Copy)`,
        createdAt: now,
        updatedAt: now,
      };
      commit({
        activeWorkspaceId: copy.id,
        workspaces: [copy, ...get().workspaces],
      });
      return copy;
    },

    deleteWorkspace: (id) => {
      const remaining = get().workspaces.filter((w) => w.id !== id);
      const nextActive =
        get().activeWorkspaceId === id ? (remaining[0]?.id ?? null) : get().activeWorkspaceId;
      commit({ activeWorkspaceId: nextActive, workspaces: remaining });
    },

    toggleDecisionBookmark: (item) => {
      const active = ensureActive();
      const exists = active.bookmarkedDecisions.some(
        (b) => b.driverId === item.driverId && b.cutoffMs === item.cutoffMs,
      );
      const nextList = exists
        ? active.bookmarkedDecisions.filter(
            (b) => !(b.driverId === item.driverId && b.cutoffMs === item.cutoffMs),
          )
        : [item, ...active.bookmarkedDecisions];
      const now = new Date().toISOString();
      commit({
        workspaces: get().workspaces.map((w) =>
          w.id === active.id
            ? { ...w, bookmarkedDecisions: nextList, updatedAt: now }
            : w,
        ),
      });
      return !exists;
    },

    toggleStrategyBookmark: (alternativeId) => {
      const active = ensureActive();
      const exists = active.bookmarkedStrategies.includes(alternativeId);
      const nextList = exists
        ? active.bookmarkedStrategies.filter((s) => s !== alternativeId)
        : [alternativeId, ...active.bookmarkedStrategies];
      const now = new Date().toISOString();
      commit({
        workspaces: get().workspaces.map((w) =>
          w.id === active.id
            ? { ...w, bookmarkedStrategies: nextList, updatedAt: now }
            : w,
        ),
      });
      return !exists;
    },

    setOnboardingCompleted: (done) => commit({ onboardingCompleted: done }),

    clearAllWorkspaces: () =>
      commit({ activeWorkspaceId: null, workspaces: [] }),
  };
});
