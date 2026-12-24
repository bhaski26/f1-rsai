import { create } from "zustand";
import {
  SettingsStateSchema,
  type SettingsData,
} from "../schemas/dashboardSchemas";
import { resolveTheme, type ResolvedTheme } from "../themes/themes";

const STORAGE_KEY = "f1_rsai_studio_settings_v1";

export type LayoutPreset = SettingsData["layoutPreset"];

export const LAYOUT_PRESET_PANELS: Record<
  LayoutPreset,
  SettingsData["visiblePanels"]
> = {
  race_strategist: {
    timingTower: true,
    strategyComparison: true,
    positionChart: true,
    pitTimeline: true,
    alternativesTable: true,
    decisionIntelligence: true,
  },
  simulation_engineer: {
    timingTower: false,
    strategyComparison: true,
    positionChart: true,
    pitTimeline: false,
    alternativesTable: true,
    decisionIntelligence: true,
  },
  telemetry_analyst: {
    timingTower: true,
    strategyComparison: false,
    positionChart: false,
    pitTimeline: true,
    alternativesTable: true,
    decisionIntelligence: true,
  },
  tyre_analyst: {
    timingTower: true,
    strategyComparison: true,
    positionChart: false,
    pitTimeline: true,
    alternativesTable: true,
    decisionIntelligence: false,
  },
  compact_view: {
    timingTower: true,
    strategyComparison: true,
    positionChart: true,
    pitTimeline: false,
    alternativesTable: false,
    decisionIntelligence: true,
  },
};

export const DEFAULT_SETTINGS: SettingsData = {
  version: 1,
  defaultRoute: "/command",
  numericPrecision: 2,
  timeFormat: "mmss",
  theme: "motorsport",
  accent: "default",
  density: "comfortable",
  tableDensity: "standard",
  fontSize: "md",
  layoutPreset: "race_strategist",
  sidebarCollapsed: false,
  visiblePanels: { ...LAYOUT_PRESET_PANELS.race_strategist },
  playbackSpeedMs: 1800,
  defaultDecisionMode: "latest",
  chartPalette: "motorsport",
  showChartGrid: true,
  animateCharts: true,
  showZeroClockFactors: false,
  reducedMotion: false,
  enhancedContrast: false,
  nonEssentialNotifications: true,
};

function loadSettings(): SettingsData {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    const parsed = SettingsStateSchema.safeParse(JSON.parse(raw));
    return parsed.success ? parsed.data : DEFAULT_SETTINGS;
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function applySettingsToDom(s: SettingsData): ResolvedTheme {
  const resolved = resolveTheme(s.theme);
  const root = document.documentElement;
  root.setAttribute("data-theme", resolved);
  if (s.accent === "default") root.removeAttribute("data-accent");
  else root.setAttribute("data-accent", s.accent);
  root.setAttribute("data-density", s.density);
  root.setAttribute("data-table-density", s.tableDensity);
  root.setAttribute("data-font-size", s.fontSize);
  root.setAttribute("data-reduced-motion", String(s.reducedMotion));
  root.setAttribute("data-contrast", s.enhancedContrast ? "high" : "normal");
  return resolved;
}

function saveSettings(s: SettingsData) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(s));
  } catch {
    // Ignore storage quota errors
  }
}

interface SettingsStore {
  settings: SettingsData;
  resolvedTheme: ResolvedTheme;
  update: <K extends keyof SettingsData>(key: K, value: SettingsData[K]) => void;
  setLayoutPreset: (preset: LayoutPreset) => void;
  togglePanel: (panel: keyof SettingsData["visiblePanels"]) => void;
  resetDefaults: () => void;
  resetLayout: () => void;
  syncSystemTheme: () => void;
  importSettingsJson: (jsonText: string) => { ok: boolean; error?: string };
}

const initial = loadSettings();
const initialResolved = typeof document !== "undefined" ? applySettingsToDom(initial) : "motorsport";

export const useSettingsStore = create<SettingsStore>((set, get) => ({
  settings: initial,
  resolvedTheme: initialResolved,

  update: (key, value) => {
    const next: SettingsData = { ...get().settings, [key]: value };
    const resolvedTheme = applySettingsToDom(next);
    saveSettings(next);
    set({ settings: next, resolvedTheme });
  },

  setLayoutPreset: (preset) => {
    const next: SettingsData = {
      ...get().settings,
      layoutPreset: preset,
      visiblePanels: { ...LAYOUT_PRESET_PANELS[preset] },
    };
    saveSettings(next);
    set({ settings: next });
  },

  togglePanel: (panel) => {
    const cur = get().settings;
    const next: SettingsData = {
      ...cur,
      visiblePanels: { ...cur.visiblePanels, [panel]: !cur.visiblePanels[panel] },
    };
    saveSettings(next);
    set({ settings: next });
  },

  resetDefaults: () => {
    const next: SettingsData = {
      ...DEFAULT_SETTINGS,
      visiblePanels: { ...LAYOUT_PRESET_PANELS.race_strategist },
    };
    const resolvedTheme = applySettingsToDom(next);
    saveSettings(next);
    set({ settings: next, resolvedTheme });
  },

  resetLayout: () => {
    const cur = get().settings;
    const next: SettingsData = {
      ...cur,
      layoutPreset: "race_strategist",
      sidebarCollapsed: false,
      visiblePanels: { ...LAYOUT_PRESET_PANELS.race_strategist },
    };
    saveSettings(next);
    set({ settings: next });
  },

  syncSystemTheme: () => {
    const cur = get().settings;
    if (cur.theme === "system") {
      const resolvedTheme = applySettingsToDom(cur);
      set({ resolvedTheme });
    }
  },

  importSettingsJson: (jsonText) => {
    try {
      const parsed = SettingsStateSchema.safeParse(JSON.parse(jsonText));
      if (!parsed.success) {
        return { ok: false, error: "Invalid settings schema format." };
      }
      const resolvedTheme = applySettingsToDom(parsed.data);
      saveSettings(parsed.data);
      set({ settings: parsed.data, resolvedTheme });
      return { ok: true };
    } catch {
      return { ok: false, error: "Malformed JSON payload." };
    }
  },
}));
