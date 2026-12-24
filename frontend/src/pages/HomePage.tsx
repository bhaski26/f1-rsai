import { motion } from "framer-motion";
import {
  ArrowRight,
  Copy,
  Edit3,
  Flag,
  FolderOpen,
  FolderPlus,
  Radio,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useStrategy } from "../app/StrategyContext";
import { Disclosure } from "../components/Disclosure";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { ErrorStateBanner } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useHistoricalCatalog } from "../services/historicalApi";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore } from "../stores/useSettingsStore";
import { useWorkspaceStore } from "../stores/useWorkspaceStore";
import { fmtPretty } from "../utils/format";

const GUIDE_ITEMS = [
  {
    title: "Historical Formula 1 Explorer",
    desc: "Inspect real cached Grand Prix classifications, multi-driver lap pace, full-field tyre stint timelines, causal replay, and bounded counterfactuals.",
    to: "/historical",
  },
  {
    title: "Race Command Centre",
    desc: "Compare reference and robust strategies alongside live timing, uncertainty distributions, and progressively disclosed policy gates.",
    to: "/command",
  },
  {
    title: "Appearance & Density Modes",
    desc: "Choose from 6 complete themes and switch between Comfortable, Compact, and Engineering Workstation density modes.",
    to: "/settings",
  },
];

export function HomePage() {
  const navigate = useNavigate();
  const { catalog, catalogError, refetchCatalog, selectedDriverId, selectDriver } = useStrategy();
  const { data: historicalCatalog } = useHistoricalCatalog();
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);
  const layoutPreset = useSettingsStore((s) => s.settings.layoutPreset);
  const {
    workspaces,
    activeWorkspaceId,
    onboardingCompleted,
    createWorkspace,
    openWorkspace,
    renameWorkspace,
    duplicateWorkspace,
    deleteWorkspace,
    closeWorkspace,
    setOnboardingCompleted,
  } = useWorkspaceStore();
  const notify = useNotificationStore((s) => s.notify);

  const [newName, setNewName] = useState("");
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const handleCreate = () => {
    const name = newName.trim() || `Research Session ${workspaces.length + 1}`;
    const ws = createWorkspace({
      name,
      sessionKey: catalog
        ? `${catalog.session.race.season}_R${catalog.session.race.round_number}`
        : null,
      circuitId: catalog?.circuit_id ?? null,
      datasetFingerprint: catalog?.dataset_fingerprint ?? null,
      selectedDriverId,
      layoutPreset,
    });
    setNewName("");
    notify({
      severity: "success",
      title: "Workspace created",
      detail: `Created local workspace "${ws.name}".`,
    });
  };

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.22 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Welcome to F1-RSAI Studio</h1>
          <p className="page-desc">
            Formula 1 race strategy intelligence, historical Grand Prix analysis, and probabilistic
            simulation workstation.
          </p>
        </div>
        <div className="filter-bar">
          <button
            type="button"
            className="tab-pill active"
            onClick={() => navigate("/historical")}
          >
            <Flag size={14} /> Explore Historical F1
          </button>
          <button type="button" onClick={() => navigate("/command")}>
            <Radio size={14} /> Race Command Centre
          </button>
        </div>
      </div>

      {catalogError && (
        <ErrorStateBanner
          title="Backend connection error"
          message={catalogError.message}
          onRetry={refetchCatalog}
        />
      )}

      {/* Primary Focal Entry Cards: Historical F1 Archives vs Synthetic Strategy Engine */}
      <div className="grid-2col">
        <Panel
          title={
            <>
              <Flag size={15} className="text-red" /> Historical Formula 1 Archives
            </>
          }
          subtitle="Validated historical Grand Prix datasets"
          actions={
            <StatusPill variant="cyan">
              {historicalCatalog?.sessions.length ?? 0} Verified
            </StatusPill>
          }
          accent="red"
        >
          {historicalCatalog && historicalCatalog.sessions.length > 0 ? (
            <div className="stack" style={{ gap: 14 }}>
              {historicalCatalog.sessions.slice(0, 6).map((s) => (
                <div
                  key={s.digest}
                  className="metric-tile"
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 12,
                    flexWrap: "wrap",
                  }}
                >
                  <div>
                    <div style={{ fontWeight: 600, fontSize: "14.5px" }}>
                      {s.season} {s.event_name}
                    </div>
                    <div className="text-muted mono" style={{ fontSize: "12px", marginTop: 3 }}>
                      Round {s.round_number} · {s.counts.drivers} drivers · {s.counts.laps} laps ·{" "}
                      {s.counts.tyre_stints} stints · {s.source}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="tab-pill active"
                    onClick={() =>
                      navigate(
                        "/historical?race=" +
                        encodeURIComponent(s.digest),
                      )
                    }
                  >
                    Analyze Race <ArrowRight size={13} />
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-muted">
              Explore available historical races and their verified evidence.
            </p>
          )}
        </Panel>

        <Panel
          title={
            <>
              <Radio size={15} className="text-cyan" /> Strategy Simulation Session
            </>
          }
          subtitle={
            catalog
              ? `${catalog.session.race.season} R${String(catalog.session.race.round_number).padStart(2, "0")} · ${fmtPretty(catalog.circuit_id)}`
              : "Connecting to research API"
          }
          actions={<StatusPill variant="amber">Synthetic</StatusPill>}
        >
          {catalog ? (
            <div className="stack" style={{ gap: 14 }}>
              <div className="metric-grid-2">
                <MetricTile
                  label="Loaded Histories"
                  value={`${catalog.drivers.length} Cars`}
                  sub={`${catalog.drivers.reduce((acc, d) => acc + d.decisions.length, 0)} verified cutoffs`}
                />
                <MetricTile
                  label="Backend Status"
                  value="Connected"
                  sub="Verified read-only API"
                  tone="good"
                />
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                {catalog.drivers.map((d) => (
                  <button
                    key={d.driver_id}
                    type="button"
                    onClick={() => {
                      selectDriver(d.driver_id);
                      navigate("/command");
                    }}
                  >
                    Inspect {d.driver_id} <ArrowRight size={12} />
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <p className="text-muted">Connecting to F1-RSAI research API...</p>
          )}
        </Panel>
      </div>

      {/* Local Research Workspaces */}
      <Panel
        title="Local Research Workspaces"
        subtitle="Save bookmarks, layout presets, and driver selections locally without altering immutable backend histories"
        actions={<StatusPill>{workspaces.length} Saved</StatusPill>}
      >
        <div style={{ display: "flex", gap: 10, marginBottom: 16, flexWrap: "wrap" }}>
          <input
            type="text"
            placeholder="New workspace name (e.g., Suzuka Strategy Review)"
            aria-label="New workspace name"
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            style={{ flex: 1, minWidth: 0, maxWidth: "100%" }}
          />
          <button type="button" onClick={handleCreate}>
            <FolderPlus size={14} /> Create Workspace
          </button>
          {activeWorkspaceId && (
            <button type="button" onClick={closeWorkspace}>
              Close Active
            </button>
          )}
        </div>

        {workspaces.length === 0 ? (
          <p className="text-muted">
            No saved local workspaces yet. Create one above to organize bookmarks and layout
            preferences.
          </p>
        ) : (
          <div className="stack" style={{ gap: 10 }}>
            {workspaces.map((ws) => {
              const isActive = ws.id === activeWorkspaceId;
              return (
                <div
                  key={ws.id}
                  className="metric-tile"
                  style={{
                    borderColor: isActive ? "var(--accent-cyan-border)" : undefined,
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 12,
                    flexWrap: "wrap",
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    {renamingId === ws.id ? (
                      <div style={{ display: "flex", gap: 8 }}>
                        <input
                          type="text"
                          value={renameText}
                          onChange={(e) => setRenameText(e.target.value)}
                          aria-label="Rename workspace"
                        />
                        <button
                          type="button"
                          onClick={() => {
                            renameWorkspace(ws.id, renameText);
                            setRenamingId(null);
                          }}
                        >
                          Save
                        </button>
                      </div>
                    ) : (
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <strong>{ws.name}</strong>
                        {isActive && <StatusPill variant="cyan">Active</StatusPill>}
                      </div>
                    )}
                    <div className="text-muted mono" style={{ fontSize: "11.5px", marginTop: 4 }}>
                      {ws.bookmarkedDecisions.length} bookmarked decisions ·{" "}
                      {ws.bookmarkedStrategies.length} strategies · Updated{" "}
                      {new Date(ws.updatedAt).toLocaleDateString()}
                    </div>
                  </div>

                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    <button
                      type="button"
                      onClick={() => {
                        openWorkspace(ws.id);
                        if (ws.selectedDriverId) selectDriver(ws.selectedDriverId);
                        navigate("/command");
                      }}
                    >
                      <FolderOpen size={13} /> {isActive ? "Resume" : "Open"}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setRenamingId(ws.id);
                        setRenameText(ws.name);
                      }}
                      title="Rename workspace"
                    >
                      <Edit3 size={13} />
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        duplicateWorkspace(ws.id);
                        notify({
                          severity: "info",
                          title: "Workspace duplicated",
                          detail: `Created copy of "${ws.name}".`,
                        });
                      }}
                      title="Duplicate workspace"
                    >
                      <Copy size={13} />
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteId(ws.id)}
                      title="Delete workspace"
                    >
                      <Trash2 size={13} className="text-bad" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Panel>

      {/* Progressively Disclosed Guided Tour */}
      {!onboardingCompleted && (
        <Disclosure
          title={
            <>
              <Sparkles size={15} className="text-cyan" /> Quick Start Guide
            </>
          }
          summary="Optional walkthrough of Historical F1 Archives, Strategy Command Centre, and Density Modes"
          badge={
            <span
              role="button"
              tabIndex={0}
              className="pill"
              onClick={(ev) => {
                ev.stopPropagation();
                setOnboardingCompleted(true);
              }}
              onKeyDown={(ev) => {
                if (ev.key === "Enter" || ev.key === " ") {
                  ev.stopPropagation();
                  setOnboardingCompleted(true);
                }
              }}
            >
              Dismiss
            </span>
          }
          defaultOpen={false}
        >
          <div className="metric-grid-3">
            {GUIDE_ITEMS.map((step) => (
              <div
                key={step.title}
                className="metric-tile"
                style={{
                  display: "flex",
                  flexDirection: "column",
                  justifyContent: "space-between",
                  gap: 10,
                }}
              >
                <div>
                  <strong style={{ display: "block", marginBottom: 4 }}>{step.title}</strong>
                  <p className="text-muted" style={{ fontSize: "12.5px", lineHeight: 1.5 }}>
                    {step.desc}
                  </p>
                </div>
                <div>
                  <button type="button" onClick={() => navigate(step.to)}>
                    Open <ArrowRight size={12} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </Disclosure>
      )}

      {confirmDeleteId && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Confirm delete workspace"
          onClick={() => setConfirmDeleteId(null)}
        >
          <div
            className="panel"
            style={{ width: 420, maxWidth: "92vw" }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="panel-header">
              <div className="panel-title">Delete Local Workspace?</div>
            </div>
            <p className="text-muted" style={{ marginBottom: 16 }}>
              This removes the local UI workspace configuration and bookmarks. Verified backend
              research histories are unaffected.
            </p>
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button type="button" onClick={() => setConfirmDeleteId(null)}>
                Cancel
              </button>
              <button
                type="button"
                className="tab-pill active"
                onClick={() => {
                  deleteWorkspace(confirmDeleteId);
                  setConfirmDeleteId(null);
                  notify({
                    severity: "warning",
                    title: "Workspace deleted",
                    detail: "Removed local workspace configuration.",
                  });
                }}
              >
                Delete Workspace
              </button>
            </div>
          </div>
        </div>
      )}
    </motion.div>
  );
}
