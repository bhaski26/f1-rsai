import { z } from "zod";

export const ThemePresetSchema = z.enum([
  "motorsport",
  "dark",
  "light",
  "system",
  "midnight",
  "graphite",
]);

export const AccentPresetSchema = z.enum([
  "default",
  "red",
  "cyan",
  "blue",
  "emerald",
  "violet",
  "amber",
]);

export const ChartPaletteSchema = z.enum([
  "motorsport",
  "scientific",
  "high_contrast",
  "colorblind_safe",
]);

export const LayoutPresetSchema = z.enum([
  "race_strategist",
  "simulation_engineer",
  "telemetry_analyst",
  "tyre_analyst",
  "compact_view",
]);

export const SettingsStateSchema = z.object({
  version: z.literal(1),
  // General
  defaultRoute: z.enum(["/", "/historical", "/command", "/strategy", "/simulation"]),
  numericPrecision: z.union([z.literal(1), z.literal(2), z.literal(3)]),
  timeFormat: z.enum(["mmss", "ms"]),
  // Appearance
  theme: ThemePresetSchema,
  accent: AccentPresetSchema,
  density: z.enum(["comfortable", "compact", "workstation"]),
  tableDensity: z.enum(["compact", "standard", "spacious"]),
  fontSize: z.enum(["sm", "md", "lg"]),
  // Workstation
  layoutPreset: LayoutPresetSchema,
  sidebarCollapsed: z.boolean(),
  visiblePanels: z.object({
    timingTower: z.boolean(),
    strategyComparison: z.boolean(),
    positionChart: z.boolean(),
    pitTimeline: z.boolean(),
    alternativesTable: z.boolean(),
    decisionIntelligence: z.boolean(),
  }),
  // Replay
  playbackSpeedMs: z.number().int().min(500).max(5000),
  defaultDecisionMode: z.enum(["latest", "first"]),
  // Charts
  chartPalette: ChartPaletteSchema,
  showChartGrid: z.boolean(),
  animateCharts: z.boolean(),
  showZeroClockFactors: z.boolean(),
  // Accessibility
  reducedMotion: z.boolean(),
  enhancedContrast: z.boolean(),
  // Notifications
  nonEssentialNotifications: z.boolean(),
});

export type SettingsData = z.infer<typeof SettingsStateSchema>;

export const WorkspaceRecordSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1).max(80),
  createdAt: z.string(),
  updatedAt: z.string(),
  sessionKey: z.string().nullable(),
  circuitId: z.string().nullable(),
  datasetFingerprint: z.string().nullable(),
  selectedDriverId: z.string().nullable(),
  layoutPreset: LayoutPresetSchema,
  bookmarkedDecisions: z.array(
    z.object({
      driverId: z.string(),
      sequence: z.number().int().positive(),
      cutoffMs: z.number().int().nonnegative(),
      recommendationId: z.string(),
      note: z.string().optional(),
    }),
  ),
  bookmarkedStrategies: z.array(z.string()),
  comparisonStrategies: z.array(z.string()),
});

export type WorkspaceRecord = z.infer<typeof WorkspaceRecordSchema>;

export const WorkspaceStoreSchema = z.object({
  version: z.literal(1),
  activeWorkspaceId: z.string().nullable(),
  onboardingCompleted: z.boolean(),
  workspaces: z.array(WorkspaceRecordSchema),
});
