import {
  Command,
  CornerDownLeft,
  Palette,
  Play,
  RotateCcw,
  Search,
  Sidebar,
  SkipForward,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useStrategy } from "../app/StrategyContext";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore, type LayoutPreset } from "../stores/useSettingsStore";
import { useWorkspaceStore } from "../stores/useWorkspaceStore";
import { THEME_LIST } from "../themes/themes";
import { fmtClockMs } from "../utils/format";

interface PaletteAction {
  id: string;
  category: string;
  label: string;
  hint?: string;
  run: () => void;
}

const ROUTES: Array<{ path: string; label: string }> = [
  { path: "/", label: "Home & Workspaces" },
  { path: "/historical", label: "Historical Formula 1 Race Explorer" },
  { path: "/command", label: "Race Command Centre" },
  { path: "/strategy", label: "Strategy Intelligence" },
  { path: "/explanations", label: "Decision Explanations & Clock Attribution" },
  { path: "/simulation", label: "Race Simulation" },
  { path: "/telemetry", label: "Telemetry Analytics" },
  { path: "/tyres", label: "Tyre Intelligence" },
  { path: "/scenarios", label: "Scenario Analysis" },
  { path: "/history", label: "Decision History" },
  { path: "/experiments", label: "Experiments & Exports" },
  { path: "/data", label: "Data Management" },
  { path: "/integrity", label: "Model & Data Integrity" },
  { path: "/settings", label: "Settings" },
  { path: "/help", label: "Help & Documentation" },
];

export function CommandPalette({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const navigate = useNavigate();
  const {
    catalog,
    frame,
    decisions,
    selectDriver,
    selectAlternative,
    selectDecisionIndex,
    togglePlay,
    jumpLatest,
    isPlaying,
  } = useStrategy();
  const settings = useSettingsStore((s) => s.settings);
  const updateSetting = useSettingsStore((s) => s.update);
  const setLayoutPreset = useSettingsStore((s) => s.setLayoutPreset);
  const resetLayout = useSettingsStore((s) => s.resetLayout);
  const workspaces = useWorkspaceStore((s) => s.workspaces);
  const activeWsId = useWorkspaceStore((s) => s.activeWorkspaceId);
  const notify = useNotificationStore((s) => s.notify);

  const [query, setQuery] = useState("");
  const [highlightIdx, setHighlightIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery("");
      setHighlightIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const actions = useMemo<PaletteAction[]>(() => {
    const list: PaletteAction[] = [];

    for (const r of ROUTES) {
      list.push({
        id: `nav-${r.path}`,
        category: "Navigate",
        label: r.label,
        hint: r.path,
        run: () => navigate(r.path),
      });
    }

    if (catalog) {
      for (const drv of catalog.drivers) {
        list.push({
          id: `drv-${drv.driver_id}`,
          category: "Driver",
          label: `Switch Focus Car → ${drv.driver_id}`,
          hint: `${drv.decisions.length} decisions`,
          run: () => selectDriver(drv.driver_id),
        });
      }
    }

    if (frame) {
      for (const alt of frame.record.report.explanation.alternatives) {
        list.push({
          id: `alt-${alt.alternative_id}`,
          category: "Strategy",
          label: `Inspect Strategy ${alt.alternative_id}`,
          hint: `Rank #${alt.rank} · ${alt.eligible ? "Eligible" : "Rejected"}`,
          run: () => {
            selectAlternative(alt.alternative_id);
            navigate("/strategy");
          },
        });
      }

      const sens = frame.record.report.sensitivity;
      if (sens) {
        for (const sc of sens.scenarios) {
          list.push({
            id: `scen-${sc.case_id}`,
            category: "Scenario",
            label: `Scenario: ${sc.case_id}`,
            hint: `Rec: ${sc.recommendation_id}`,
            run: () => navigate("/scenarios"),
          });
        }
      }
    }

    decisions.forEach((pt, idx) => {
      list.push({
        id: `dec-${pt.sequence}`,
        category: "Decision",
        label: `Jump to Decision #${pt.sequence} (${fmtClockMs(pt.cutoff_ms)})`,
        hint: pt.reference_recommendation_id,
        run: () => selectDecisionIndex(idx),
      });
    });

    const activeWs = workspaces.find((w) => w.id === activeWsId);
    if (activeWs) {
      for (const bm of activeWs.bookmarkedDecisions) {
        list.push({
          id: `bm-${bm.driverId}-${bm.cutoffMs}`,
          category: "Bookmark",
          label: `Bookmarked: ${bm.driverId} #${bm.sequence} (${bm.recommendationId})`,
          hint: fmtClockMs(bm.cutoffMs),
          run: () => {
            selectDriver(bm.driverId);
            navigate("/history");
          },
        });
      }
    }

    for (const t of THEME_LIST) {
      list.push({
        id: `theme-${t.id}`,
        category: "Theme",
        label: `Switch Theme → ${t.name}`,
        hint: t.id,
        run: () => {
          updateSetting("theme", t.id);
          notify({ severity: "info", title: "Theme updated", detail: `Switched to ${t.name} theme.` });
        },
      });
    }

    const presets: Array<{ id: LayoutPreset; name: string }> = [
      { id: "race_strategist", name: "Race Strategist" },
      { id: "simulation_engineer", name: "Simulation Engineer" },
      { id: "telemetry_analyst", name: "Telemetry Analyst" },
      { id: "tyre_analyst", name: "Tyre Analyst" },
      { id: "compact_view", name: "Compact View" },
    ];
    for (const p of presets) {
      list.push({
        id: `preset-${p.id}`,
        category: "Layout",
        label: `Apply Preset → ${p.name}`,
        run: () => {
          setLayoutPreset(p.id);
          navigate("/command");
        },
      });
    }

    list.push(
      {
        id: "cmd-play",
        category: "Command",
        label: isPlaying ? "Pause Decision Replay" : "Play Decision Replay",
        hint: "Space",
        run: () => togglePlay(),
      },
      {
        id: "cmd-latest",
        category: "Command",
        label: "Jump to Latest Decision",
        hint: "End",
        run: () => jumpLatest(),
      },
      {
        id: "cmd-sidebar",
        category: "Command",
        label: settings.sidebarCollapsed ? "Expand Navigation Sidebar" : "Collapse Navigation Sidebar",
        run: () => updateSetting("sidebarCollapsed", !settings.sidebarCollapsed),
      },
      {
        id: "cmd-density-comfortable",
        category: "Density",
        label: "Switch Density → Comfortable (Default)",
        run: () => {
          updateSetting("density", "comfortable");
          notify({ severity: "info", title: "Density updated", detail: "Switched to Comfortable spacing." });
        },
      },
      {
        id: "cmd-density-compact",
        category: "Density",
        label: "Switch Density → Compact",
        run: () => {
          updateSetting("density", "compact");
          notify({ severity: "info", title: "Density updated", detail: "Switched to Compact density." });
        },
      },
      {
        id: "cmd-density-workstation",
        category: "Density",
        label: "Switch Density → Engineering Workstation",
        run: () => {
          updateSetting("density", "workstation");
          notify({
            severity: "info",
            title: "Density updated",
            detail: "Switched to high-density Engineering Workstation mode.",
          });
        },
      },
      {
        id: "cmd-reset-layout",
        category: "Command",
        label: "Reset Workstation Layout",
        run: () => {
          resetLayout();
          notify({ severity: "success", title: "Layout reset", detail: "Restored default Race Strategist layout." });
        },
      },
    );

    return list;
  }, [
    catalog,
    frame,
    decisions,
    workspaces,
    activeWsId,
    isPlaying,
    settings.sidebarCollapsed,
    navigate,
    selectDriver,
    selectAlternative,
    selectDecisionIndex,
    togglePlay,
    jumpLatest,
    updateSetting,
    setLayoutPreset,
    resetLayout,
    notify,
  ]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions.slice(0, 14);
    return actions
      .filter(
        (a) =>
          a.label.toLowerCase().includes(q) ||
          a.category.toLowerCase().includes(q) ||
          (a.hint?.toLowerCase().includes(q) ?? false),
      )
      .slice(0, 18);
  }, [actions, query]);

  if (!open) return null;

  const clampedHighlight = Math.min(highlightIdx, Math.max(0, filtered.length - 1));

  const execute = (action: PaletteAction | undefined) => {
    if (!action) return;
    action.run();
    onClose();
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Global Command Palette"
      onClick={onClose}
    >
      <div className="palette-card" onClick={(e) => e.stopPropagation()}>
        <div className="palette-input-row">
          <Search size={16} className="text-muted" />
          <input
            ref={inputRef}
            type="search"
            className="palette-input"
            placeholder="Search views, drivers, strategies, scenarios, themes, or commands..."
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setHighlightIdx(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                onClose();
              } else if (e.key === "ArrowDown") {
                e.preventDefault();
                setHighlightIdx((i) => Math.min(filtered.length - 1, i + 1));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setHighlightIdx((i) => Math.max(0, i - 1));
              } else if (e.key === "Enter") {
                e.preventDefault();
                execute(filtered[clampedHighlight]);
              }
            }}
          />
          <span className="kbd-chip">ESC</span>
        </div>

        <div className="palette-list" role="listbox" aria-label="Search results">
          {filtered.length === 0 ? (
            <div style={{ padding: 18, textAlign: "center" }} className="text-muted">
              No matching pages, strategies, scenarios, or commands found.
            </div>
          ) : (
            filtered.map((item, idx) => (
              <button
                key={item.id}
                type="button"
                role="option"
                aria-selected={idx === clampedHighlight}
                className={`palette-item ${idx === clampedHighlight ? "highlighted" : ""}`}
                onMouseEnter={() => setHighlightIdx(idx)}
                onClick={() => execute(item)}
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                  <span className="pill" style={{ fontSize: "9px", padding: "1px 5px" }}>
                    {item.category}
                  </span>
                  <span>{item.label}</span>
                </span>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  {item.hint && <span className="mono text-muted">{item.hint}</span>}
                  {idx === clampedHighlight && <CornerDownLeft size={12} className="text-muted" />}
                </span>
              </button>
            ))
          )}
        </div>

        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            padding: "8px 14px",
            borderTop: "1px solid var(--border-subtle)",
            fontSize: "11px",
          }}
          className="text-muted"
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 10 }}>
            <span>
              <Command size={11} /> Ctrl+K
            </span>
            <span>
              <Palette size={11} /> Themes
            </span>
            <span>
              <Play size={11} /> Replay
            </span>
            <span>
              <SkipForward size={11} /> Latest
            </span>
            <span>
              <Sidebar size={11} /> Layout
            </span>
            <span>
              <RotateCcw size={11} /> Reset
            </span>
          </span>
          <span>↑↓ Navigate · Enter Execute</span>
        </div>
      </div>
    </div>
  );
}
