import { motion } from "framer-motion";
import { RotateCcw, Trash2 } from "lucide-react";
import { useState } from "react";
import { useStrategy } from "../app/StrategyContext";
import { Panel } from "../components/Panel";
import { StatusPill } from "../components/StatusPill";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore, type LayoutPreset } from "../stores/useSettingsStore";
import { useWorkspaceStore } from "../stores/useWorkspaceStore";
import {
  THEME_LIST,
  type AccentPreset,
  type ChartPaletteId,
} from "../themes/themes";

type SettingsSection =
  | "appearance"
  | "general"
  | "workstation"
  | "replay"
  | "charts"
  | "accessibility"
  | "notifications"
  | "data"
  | "about";

const SECTIONS: Array<{ id: SettingsSection; label: string }> = [
  { id: "appearance", label: "Appearance & Density" },
  { id: "general", label: "General" },
  { id: "workstation", label: "Workspace & Panels" },
  { id: "replay", label: "Replay" },
  { id: "charts", label: "Charts" },
  { id: "accessibility", label: "Accessibility" },
  { id: "notifications", label: "Notifications" },
  { id: "data", label: "Data & Privacy" },
  { id: "about", label: "Advanced & About" },
];

const DENSITY_MODES = [
  {
    id: "comfortable" as const,
    name: "Comfortable",
    badge: "Default",
    desc: "Relaxed spacing, larger readable typography, comfortable table rows, and progressive disclosure of technical details.",
  },
  {
    id: "compact" as const,
    name: "Compact",
    badge: "Balanced",
    desc: "Reduced panel padding and tighter table rows for viewing more analytical data per screen.",
  },
  {
    id: "workstation" as const,
    name: "Engineering Workstation",
    badge: "High Density",
    desc: "High-information-density layout with all analytical panels, pit timelines, and policy gates expanded simultaneously.",
  },
];

const ACCENTS: AccentPreset[] = ["default", "red", "cyan", "blue", "emerald", "violet", "amber"];

const PALETTES: Array<{ id: ChartPaletteId; label: string }> = [
  { id: "motorsport", label: "Motorsport" },
  { id: "scientific", label: "Scientific" },
  { id: "high_contrast", label: "High Contrast" },
  { id: "colorblind_safe", label: "Colorblind Safe (Okabe-Ito)" },
];

const PRESETS: Array<{ id: LayoutPreset; label: string }> = [
  { id: "race_strategist", label: "Race Strategist" },
  { id: "simulation_engineer", label: "Simulation Engineer" },
  { id: "telemetry_analyst", label: "Telemetry Analyst" },
  { id: "tyre_analyst", label: "Tyre Analyst" },
  { id: "compact_view", label: "Compact View" },
];

export function SettingsPage() {
  const { catalog } = useStrategy();
  const {
    settings,
    resolvedTheme,
    update,
    setLayoutPreset,
    togglePanel,
    resetDefaults,
    resetLayout,
  } = useSettingsStore();
  const clearAllWorkspaces = useWorkspaceStore((s) => s.clearAllWorkspaces);
  const notify = useNotificationStore((s) => s.notify);
  const [section, setSection] = useState<SettingsSection>("appearance");

  return (
    <motion.div
      initial={settings.reducedMotion ? false : { opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.22 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Settings</h1>
          <p className="page-desc">
            Configure themes, interface density, workstation panels, chart behavior, and local
            storage preferences.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            resetDefaults();
            notify({
              severity: "success",
              title: "Settings restored",
              detail: "Reset all Studio preferences to factory defaults.",
            });
          }}
        >
          <RotateCcw size={14} /> Reset Defaults
        </button>
      </div>

      {/* Spacious Two-Column Settings Layout (replaces crowded 9-tab horizontal row) */}
      <div className="settings-shell">
        <nav className="settings-nav" aria-label="Settings categories">
          {SECTIONS.map((s) => (
            <button
              key={s.id}
              type="button"
              aria-current={section === s.id ? "page" : undefined}
              className={`settings-nav-btn ${section === s.id ? "active" : ""}`}
              onClick={() => setSection(s.id)}
            >
              {s.label}
            </button>
          ))}
        </nav>

        <div className="stack">
          {section === "appearance" && (
            <>
              <Panel
                title="Interface Density Mode"
                subtitle="Applies consistently across navigation, panels, tables, charts, and progressive disclosure"
              >
                <div className="metric-grid-3">
                  {DENSITY_MODES.map((mode) => {
                    const active = settings.density === mode.id;
                    return (
                      <button
                        key={mode.id}
                        type="button"
                        onClick={() => {
                          update("density", mode.id);
                          notify({
                            severity: "info",
                            title: "Density mode updated",
                            detail: `Switched interface to ${mode.name} mode.`,
                          });
                        }}
                        style={{
                          flexDirection: "column",
                          alignItems: "flex-start",
                          textAlign: "left",
                          padding: "16px",
                          gap: 8,
                          borderColor: active
                            ? "var(--accent-primary, var(--accent-red))"
                            : undefined,
                          background: active
                            ? "var(--accent-primary-soft, var(--accent-red-soft))"
                            : undefined,
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            width: "100%",
                            alignItems: "center",
                            gap: 8,
                          }}
                        >
                          <strong style={{ fontSize: "14px" }}>{mode.name}</strong>
                          <StatusPill variant={active ? "red" : "default"}>
                            {mode.badge}
                          </StatusPill>
                        </div>
                        <span
                          className="text-muted"
                          style={{ fontSize: "12px", fontWeight: 400, lineHeight: 1.5 }}
                        >
                          {mode.desc}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </Panel>

              <Panel
                title="Theme Presets"
                subtitle={`Active: ${settings.theme} (resolved: ${resolvedTheme}) · Synchronizes surfaces, tables, tooltips, and ECharts`}
              >
                <div className="metric-grid-3">
                  {THEME_LIST.map((t) => {
                    const active = settings.theme === t.id;
                    return (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => {
                          update("theme", t.id);
                          notify({
                            severity: "info",
                            title: "Theme applied",
                            detail: `Switched to ${t.name} theme.`,
                          });
                        }}
                        style={{
                          flexDirection: "column",
                          alignItems: "flex-start",
                          textAlign: "left",
                          padding: "14px",
                          gap: 6,
                          borderColor: active
                            ? "var(--accent-primary, var(--accent-red))"
                            : undefined,
                          background: active
                            ? "var(--accent-primary-soft, var(--accent-red-soft))"
                            : undefined,
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            width: "100%",
                            alignItems: "center",
                          }}
                        >
                          <strong>{t.name}</strong>
                          <span style={{ display: "inline-flex", gap: 4 }}>
                            <span
                              style={{
                                width: 14,
                                height: 14,
                                borderRadius: 3,
                                background: t.previewBg,
                                border: "1px solid var(--border-strong)",
                              }}
                            />
                            <span
                              style={{
                                width: 14,
                                height: 14,
                                borderRadius: 3,
                                background: t.previewSurface,
                                border: "1px solid var(--border-strong)",
                              }}
                            />
                            <span
                              style={{
                                width: 14,
                                height: 14,
                                borderRadius: 3,
                                background: t.previewAccent,
                              }}
                            />
                          </span>
                        </div>
                        <span
                          className="text-muted"
                          style={{ fontSize: "12px", fontWeight: 400, lineHeight: 1.45 }}
                        >
                          {t.description}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </Panel>

              <Panel title="Accent & Typography">
                <div className="kv-list">
                  <div className="kv-row">
                    <span>Accent Color Override</span>
                    <select
                      aria-label="Accent color override"
                      value={settings.accent}
                      onChange={(e) => update("accent", e.target.value as AccentPreset)}
                    >
                      {ACCENTS.map((acc) => (
                        <option key={acc} value={acc}>
                          {acc.charAt(0).toUpperCase() + acc.slice(1)}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="kv-row">
                    <span>Table Row Density</span>
                    <div className="tab-group">
                      {(["compact", "standard", "spacious"] as const).map((td) => (
                        <button
                          key={td}
                          type="button"
                          className={`tab-pill ${settings.tableDensity === td ? "active" : ""}`}
                          onClick={() => update("tableDensity", td)}
                        >
                          {td.charAt(0).toUpperCase() + td.slice(1)}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="kv-row">
                    <span>Font Size Scale</span>
                    <div className="tab-group">
                      {(["sm", "md", "lg"] as const).map((fs) => (
                        <button
                          key={fs}
                          type="button"
                          className={`tab-pill ${settings.fontSize === fs ? "active" : ""}`}
                          onClick={() => update("fontSize", fs)}
                        >
                          {fs.toUpperCase()}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </Panel>
            </>
          )}

          {section === "general" && (
            <Panel title="General Preferences">
              <div className="kv-list">
                <div className="kv-row">
                  <span>Numeric Precision</span>
                  <div className="tab-group">
                    {([1, 2, 3] as const).map((p) => (
                      <button
                        key={p}
                        type="button"
                        className={`tab-pill ${settings.numericPrecision === p ? "active" : ""}`}
                        onClick={() => update("numericPrecision", p)}
                      >
                        {p} decimals
                      </button>
                    ))}
                  </div>
                </div>
                <div className="kv-row">
                  <span>Cutoff Timestamp Format</span>
                  <div className="tab-group">
                    {(
                      [
                        ["mmss", "MM:SS.t"],
                        ["ms", "Milliseconds"],
                      ] as const
                    ).map(([fmt, lbl]) => (
                      <button
                        key={fmt}
                        type="button"
                        className={`tab-pill ${settings.timeFormat === fmt ? "active" : ""}`}
                        onClick={() => update("timeFormat", fmt)}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="kv-row">
                  <span>Default Startup Destination</span>
                  <select
                    aria-label="Default startup route"
                    value={settings.defaultRoute}
                    onChange={(e) =>
                      update("defaultRoute", e.target.value as typeof settings.defaultRoute)
                    }
                  >
                    <option value="/">Home &amp; Workspaces</option>
                    <option value="/historical">Historical Race Explorer</option>
                    <option value="/command">Race Command Centre</option>
                    <option value="/strategy">Strategy Intelligence</option>
                    <option value="/simulation">Race Simulation</option>
                  </select>
                </div>
              </div>
            </Panel>
          )}

          {section === "workstation" && (
            <Panel
              title="Workspace & Panel Visibility"
              actions={
                <button type="button" onClick={resetLayout}>
                  <RotateCcw size={13} /> Reset Layout
                </button>
              }
            >
              <div className="kv-list">
                <div className="kv-row">
                  <span>Role Layout Preset</span>
                  <select
                    aria-label="Active role layout preset"
                    value={settings.layoutPreset}
                    onChange={(e) => setLayoutPreset(e.target.value as LayoutPreset)}
                  >
                    {PRESETS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="kv-row">
                  <span>Navigation Sidebar</span>
                  <button
                    type="button"
                    onClick={() => update("sidebarCollapsed", !settings.sidebarCollapsed)}
                  >
                    {settings.sidebarCollapsed ? "Collapsed" : "Expanded"}
                  </button>
                </div>
                {(
                  [
                    ["timingTower", "Timing Tower Panel"],
                    ["strategyComparison", "Reference vs. Robust Cards"],
                    ["positionChart", "Finishing-Position Range Chart"],
                    ["pitTimeline", "Pit-Stop Strategy Timelines"],
                    ["alternativesTable", "Strategy Alternatives Table"],
                    ["decisionIntelligence", "Decision Summary Sidebar"],
                  ] as const
                ).map(([key, label]) => (
                  <div key={key} className="kv-row">
                    <span>{label}</span>
                    <button type="button" onClick={() => togglePanel(key)}>
                      {settings.visiblePanels[key] ? "Visible" : "Hidden"}
                    </button>
                  </div>
                ))}
              </div>
            </Panel>
          )}

          {section === "replay" && (
            <Panel title="Decision History Replay">
              <div className="kv-list">
                <div className="kv-row">
                  <span>Default Playback Speed</span>
                  <select
                    aria-label="Replay speed"
                    value={settings.playbackSpeedMs}
                    onChange={(e) => update("playbackSpeedMs", Number(e.target.value))}
                  >
                    <option value={3200}>0.5× (3.2s / frame)</option>
                    <option value={1800}>1.0× (1.8s / frame)</option>
                    <option value={900}>2.0× (0.9s / frame)</option>
                  </select>
                </div>
                <div className="kv-row">
                  <span>Initial Decision Selection</span>
                  <div className="tab-group">
                    {(["latest", "first"] as const).map((m) => (
                      <button
                        key={m}
                        type="button"
                        className={`tab-pill ${settings.defaultDecisionMode === m ? "active" : ""}`}
                        onClick={() => update("defaultDecisionMode", m)}
                      >
                        {m.charAt(0).toUpperCase() + m.slice(1)}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </Panel>
          )}

          {section === "charts" && (
            <Panel title="Visualization Preferences">
              <div className="kv-list">
                <div className="kv-row">
                  <span>Chart Color Palette</span>
                  <select
                    aria-label="Chart color palette"
                    value={settings.chartPalette}
                    onChange={(e) => update("chartPalette", e.target.value as ChartPaletteId)}
                  >
                    {PALETTES.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="kv-row">
                  <span>Chart Gridlines</span>
                  <button
                    type="button"
                    onClick={() => update("showChartGrid", !settings.showChartGrid)}
                  >
                    {settings.showChartGrid ? "Visible" : "Hidden"}
                  </button>
                </div>
                <div className="kv-row">
                  <span>Chart Transitions</span>
                  <button
                    type="button"
                    onClick={() => update("animateCharts", !settings.animateCharts)}
                  >
                    {settings.animateCharts ? "Enabled" : "Disabled"}
                  </button>
                </div>
                <div className="kv-row">
                  <span>Clock Attribution Zero-Factors</span>
                  <button
                    type="button"
                    onClick={() =>
                      update("showZeroClockFactors", !settings.showZeroClockFactors)
                    }
                  >
                    {settings.showZeroClockFactors ? "Show All 13" : "Non-Zero Only"}
                  </button>
                </div>
              </div>
            </Panel>
          )}

          {section === "accessibility" && (
            <Panel title="Accessibility & Motion">
              <div className="kv-list">
                <div className="kv-row">
                  <span>Reduced Motion</span>
                  <button
                    type="button"
                    onClick={() => update("reducedMotion", !settings.reducedMotion)}
                  >
                    {settings.reducedMotion ? "Enabled" : "Disabled"}
                  </button>
                </div>
                <div className="kv-row">
                  <span>Enhanced Border Contrast</span>
                  <button
                    type="button"
                    onClick={() => update("enhancedContrast", !settings.enhancedContrast)}
                  >
                    {settings.enhancedContrast ? "Enabled" : "Standard"}
                  </button>
                </div>
                <div className="kv-row">
                  <span>Keyboard Navigation &amp; Shortcuts</span>
                  <StatusPill variant="green">Always Active</StatusPill>
                </div>
              </div>
            </Panel>
          )}

          {section === "notifications" && (
            <Panel title="Notification Preferences">
              <div className="kv-list">
                <div className="kv-row">
                  <span>Activity Toasts (Theme, Replay, Bookmarks)</span>
                  <button
                    type="button"
                    onClick={() =>
                      update("nonEssentialNotifications", !settings.nonEssentialNotifications)
                    }
                  >
                    {settings.nonEssentialNotifications ? "Enabled" : "Errors Only"}
                  </button>
                </div>
              </div>
            </Panel>
          )}

          {section === "data" && (
            <Panel title="Local Storage & Privacy">
              <p className="text-muted" style={{ marginBottom: 14 }}>
                F1-RSAI Studio operates strictly on loopback (127.0.0.1) with zero external
                telemetry, zero cloud sync, and zero account tracking. Only UI preferences and
                workspace bookmarks are stored in browser localStorage.
              </p>
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                <button
                  type="button"
                  onClick={() => {
                    resetDefaults();
                    notify({
                      severity: "info",
                      title: "Local preferences cleared",
                      detail: "Restored defaults.",
                    });
                  }}
                >
                  <RotateCcw size={14} /> Clear UI Preferences
                </button>
                <button
                  type="button"
                  onClick={() => {
                    clearAllWorkspaces();
                    notify({
                      severity: "warning",
                      title: "Local workspaces cleared",
                      detail: "Removed all saved UI workspaces.",
                    });
                  }}
                >
                  <Trash2 size={14} className="text-bad" /> Clear Saved Workspaces
                </button>
              </div>
            </Panel>
          )}

          {section === "about" && (
            <Panel title="About F1-RSAI Studio & Backend Diagnostics">
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-key">Application</span>
                  <span className="kv-val">F1-RSAI Studio v1.0.0 (Phase 10.4)</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Repository</span>
                  <span className="kv-val">https://github.com/bhaski26/f1-rsai</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Backend API Endpoints</span>
                  <span className="kv-val">/api/catalog · /api/frame · /api/historical/*</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Connected Driver Histories</span>
                  <span className="kv-val">
                    {catalog ? catalog.drivers.map((d) => d.driver_id).join(", ") : "Disconnected"}
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Deployment Authorization</span>
                  <span className="kv-val text-bad">False (Research Decision Support Only)</span>
                </div>
              </div>
            </Panel>
          )}
        </div>
      </div>
    </motion.div>
  );
}
