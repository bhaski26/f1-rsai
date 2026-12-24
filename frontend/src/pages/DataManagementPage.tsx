import { motion } from "framer-motion";
import { Download, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { useStrategy } from "../app/StrategyContext";
import { CopyHashButton } from "../components/CopyHashButton";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore } from "../stores/useSettingsStore";
import { downloadTextFile } from "../utils/export";
import { fmtClockMs, fmtPretty, fmtShortHash } from "../utils/format";

export function DataManagementPage() {
  const { catalog, frame, frameLoading, frameError, refetchFrame } = useStrategy();
  const settings = useSettingsStore((s) => s.settings);
  const importSettingsJson = useSettingsStore((s) => s.importSettingsJson);
  const notify = useNotificationStore((s) => s.notify);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [importError, setImportError] = useState<string | null>(null);

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load data management metadata"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if ((frameLoading && !frame) || !frame || !catalog) {
    return <WorkstationSkeleton />;
  }

  const obs = frame.observations;
  const totalDecisions = catalog.drivers.reduce((s, d) => s + d.decisions.length, 0);
  const currentTiming = obs.drivers.filter((d) => d.timing_status === "current").length;
  const currentTyre = obs.drivers.filter((d) => d.tyre_status === "current").length;

  const handleImportSettings = async (file: File) => {
    setImportError(null);
    if (!file.name.endsWith(".json")) {
      setImportError("Only .json UI preference files are accepted.");
      return;
    }
    if (file.size > 64 * 1024) {
      setImportError("Preference file exceeds 64 KB safety limit.");
      return;
    }
    const text = await file.text();
    const res = importSettingsJson(text);
    if (!res.ok) {
      setImportError(res.error ?? "Validation failed.");
      notify({
        severity: "error",
        title: "Settings import rejected",
        detail: res.error ?? "Invalid schema.",
        essential: true,
      });
    } else {
      notify({
        severity: "success",
        title: "UI preferences imported",
        detail: "Validated and applied local Studio settings.",
      });
    }
  };

  return (
    <motion.div
      initial={settings.reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Data Management &amp; Evidence Coverage</h1>
          <p className="page-desc">
            Read-only inspection of backend-verified telemetry sources, session coverage, and
            causal availability intervals. Research artifacts are anchored by the Python backend and
            cannot be mutated by the UI.
          </p>
        </div>
        <StatusPill variant="amber">
          MODE: {obs.evidence_source_modes.map(fmtPretty).join(", ").toUpperCase()}
        </StatusPill>
      </div>

      <div className="metric-grid-4">
        <MetricTile
          label="Session Identity"
          value={`${catalog.session.race.season} R${String(catalog.session.race.round_number).padStart(2, "0")}`}
          sub={`${catalog.session.session_type.toUpperCase()} · ${fmtPretty(catalog.circuit_id)}`}
        />
        <MetricTile
          label="Anchored Driver Histories"
          value={`${catalog.drivers.length} Drivers`}
          sub={`${totalDecisions} immutable decision records`}
          tone="cyan"
        />
        <MetricTile
          label="Sensor Coverage (Cutoff)"
          value={`${currentTiming}/${obs.drivers.length} Timing`}
          sub={`${currentTyre}/${obs.drivers.length} Tyre sensors current`}
          tone="good"
        />
        <MetricTile
          label="Latest View Cutoff"
          value={fmtClockMs(catalog.latest_view_cutoff_ms)}
          sub={`${catalog.latest_view_cutoff_ms} ms`}
        />
      </div>

      <Panel
        title="Anchored Driver History Catalog"
        subtitle="Verified SHA-256 history anchors enforced by build_dashboard_dataset()"
        accent="cyan"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Driver ID</th>
                <th>Decision Count</th>
                <th>First Cutoff</th>
                <th>Latest Cutoff</th>
                <th>Trusted History Fingerprint</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {catalog.drivers.map((d) => (
                <tr key={d.driver_id}>
                  <td>
                    <strong>{d.driver_id}</strong>
                  </td>
                  <td>{d.decisions.length}</td>
                  <td>{fmtClockMs(d.decisions[0]?.cutoff_ms)}</td>
                  <td>{fmtClockMs(d.decisions[d.decisions.length - 1]?.cutoff_ms)}</td>
                  <td>{fmtShortHash(d.history_fingerprint, 22)}</td>
                  <td>
                    <CopyHashButton value={d.history_fingerprint} label={`${d.driver_id} history`} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <Panel
        title="Local UI Preference Portability (Zod-Validated)"
        subtitle="Export or import local F1-RSAI Studio appearance & layout settings only (backend datasets remain read-only)"
      >
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <button
            type="button"
            onClick={() => {
              downloadTextFile(
                "f1-rsai-studio-settings.json",
                JSON.stringify(settings, null, 2),
                "application/json",
              );
              notify({
                severity: "success",
                title: "Preferences exported",
                detail: "Saved validated local UI settings JSON.",
              });
            }}
          >
            <Download size={13} /> Export Local UI Settings
          </button>

          <input
            ref={fileRef}
            type="file"
            accept=".json,application/json"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleImportSettings(f);
              e.target.value = "";
            }}
          />
          <button type="button" onClick={() => fileRef.current?.click()}>
            <Upload size={13} /> Import Validated UI Settings
          </button>
        </div>
        {importError && (
          <p className="text-bad" style={{ marginTop: 8, fontSize: "12px" }}>
            {importError}
          </p>
        )}
      </Panel>
    </motion.div>
  );
}
