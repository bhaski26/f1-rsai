export type ThemePreset =
  | "motorsport"
  | "dark"
  | "light"
  | "system"
  | "midnight"
  | "graphite";

export type ResolvedTheme = Exclude<ThemePreset, "system">;

export type AccentPreset =
  | "default"
  | "red"
  | "cyan"
  | "blue"
  | "emerald"
  | "violet"
  | "amber";

export type ChartPaletteId =
  | "motorsport"
  | "scientific"
  | "high_contrast"
  | "colorblind_safe";

export interface ThemeMeta {
  id: ThemePreset;
  name: string;
  description: string;
  previewBg: string;
  previewSurface: string;
  previewAccent: string;
}

export const THEME_LIST: ThemeMeta[] = [
  {
    id: "motorsport",
    name: "Motorsport",
    description: "Carbon graphite surfaces with restrained motorsport-red precision accents",
    previewBg: "#0a0b10",
    previewSurface: "#141620",
    previewAccent: "#e10600",
  },
  {
    id: "dark",
    name: "Dark",
    description: "Balanced neutral dark surface built for extended race-strategy sessions",
    previewBg: "#0d1117",
    previewSurface: "#161b22",
    previewAccent: "#2f81f7",
  },
  {
    id: "light",
    name: "Light",
    description: "Crisp daylight studio with pure white surfaces and high-contrast ink",
    previewBg: "#f4f6f9",
    previewSurface: "#ffffff",
    previewAccent: "#c8102e",
  },
  {
    id: "midnight",
    name: "Midnight",
    description: "Deep midnight-navy telemetry cockpit with cyan and electric-blue highlights",
    previewBg: "#070d19",
    previewSurface: "#0f1a2e",
    previewAccent: "#06b6d4",
  },
  {
    id: "graphite",
    name: "Graphite",
    description: "Neutral industrial steel-graphite surfaces with minimal monochrome contrast",
    previewBg: "#121316",
    previewSurface: "#1c1e22",
    previewAccent: "#14b8a6",
  },
  {
    id: "system",
    name: "System",
    description: "Automatically synchronizes with your operating-system appearance mode",
    previewBg: "#1a202c",
    previewSurface: "#e2e8f0",
    previewAccent: "#38bdf8",
  },
];

export interface ChartThemeTokens {
  isLight: boolean;
  textPrimary: string;
  textMuted: string;
  axisLine: string;
  gridLine: string;
  tooltipBg: string;
  tooltipBorder: string;
  tooltipText: string;
  barBg: string;
  refColor: string;
  robColor: string;
  goodColor: string;
  badColor: string;
  warnColor: string;
  neutralColor: string;
}

const CHART_PALETTES: Record<
  ChartPaletteId,
  {
    refColor: string;
    robColor: string;
    goodColor: string;
    badColor: string;
    warnColor: string;
    neutralColor: string;
  }
> = {
  motorsport: {
    refColor: "#e10600",
    robColor: "#b370ff",
    goodColor: "#16df78",
    badColor: "#ff4f5a",
    warnColor: "#f7c927",
    neutralColor: "#6c7a93",
  },
  scientific: {
    refColor: "#2563eb",
    robColor: "#9333ea",
    goodColor: "#10b981",
    badColor: "#ef4444",
    warnColor: "#f59e0b",
    neutralColor: "#64748b",
  },
  high_contrast: {
    refColor: "#ff2a2a",
    robColor: "#00e5ff",
    goodColor: "#00ff7f",
    badColor: "#ff3366",
    warnColor: "#ffe600",
    neutralColor: "#94a3b8",
  },
  colorblind_safe: {
    refColor: "#0072b2",
    robColor: "#cc79a7",
    goodColor: "#009e73",
    badColor: "#d55e00",
    warnColor: "#e69f00",
    neutralColor: "#7f8da6",
  },
};

export function resolveSystemTheme(): ResolvedTheme {
  if (typeof window === "undefined" || !window.matchMedia) return "dark";
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

export function resolveTheme(preset: ThemePreset): ResolvedTheme {
  return preset === "system" ? resolveSystemTheme() : preset;
}

export function getChartThemeTokens(
  resolved: ResolvedTheme,
  paletteId: ChartPaletteId,
): ChartThemeTokens {
  const palette = CHART_PALETTES[paletteId] ?? CHART_PALETTES.motorsport;
  if (resolved === "light") {
    return {
      isLight: true,
      textPrimary: "#0f172a",
      textMuted: "#475569",
      axisLine: "#cbd5e1",
      gridLine: "#e2e8f0",
      tooltipBg: "#ffffff",
      tooltipBorder: "#cbd5e1",
      tooltipText: "#0f172a",
      barBg: "#e2e8f0",
      ...palette,
      goodColor: paletteId === "motorsport" ? "#059669" : palette.goodColor,
      warnColor: paletteId === "motorsport" ? "#d97706" : palette.warnColor,
    };
  }
  const darkMap: Record<
    Exclude<ResolvedTheme, "light">,
    { axis: string; grid: string; tipBg: string; tipBd: string; barBg: string }
  > = {
    motorsport: {
      axis: "#2b344a",
      grid: "#1f2636",
      tipBg: "#131722",
      tipBd: "#3d4a66",
      barBg: "#181e2c",
    },
    dark: {
      axis: "#30363d",
      grid: "#21262d",
      tipBg: "#161b22",
      tipBd: "#3b434b",
      barBg: "#1f242c",
    },
    midnight: {
      axis: "#1e3a5f",
      grid: "#132642",
      tipBg: "#0d1829",
      tipBd: "#274c77",
      barBg: "#12223a",
    },
    graphite: {
      axis: "#34373e",
      grid: "#25282e",
      tipBg: "#1a1c20",
      tipBd: "#464a54",
      barBg: "#23262c",
    },
  };
  const d = darkMap[resolved];
  return {
    isLight: false,
    textPrimary: "#f4f7fb",
    textMuted: "#8f9eb8",
    axisLine: d.axis,
    gridLine: d.grid,
    tooltipBg: d.tipBg,
    tooltipBorder: d.tipBd,
    tooltipText: "#f4f7fb",
    barBg: d.barBg,
    ...palette,
  };
}
