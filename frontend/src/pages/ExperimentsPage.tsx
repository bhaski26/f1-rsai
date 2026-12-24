import { motion } from "framer-motion";
import { Bookmark, Download, FileJson, FileSpreadsheet, FileText, Printer } from "lucide-react";
import { useStrategy } from "../app/StrategyContext";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore } from "../stores/useSettingsStore";
import { useWorkspaceStore } from "../stores/useWorkspaceStore";
import {
  downloadTextFile,
  exportDecisionJson,
  exportExplanationMarkdown,
  exportSensitivityCsv,
  exportStrategiesCsv,
  exportTimingCsv,
} from "../utils/export";
import { fmtClockMs, fmtShortHash } from "../utils/format";

export function ExperimentsPage() {
  const { frame, frameLoading, frameError, refetchFrame, selectDriver } = useStrategy();
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);
  const { workspaces, activeWorkspaceId } = useWorkspaceStore();
  const notify = useNotificationStore((s) => s.notify);

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load experiment artifacts"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if ((frameLoading && !frame) || !frame) {
    return <WorkstationSkeleton />;
  }

  const e = frame.record.report.explanation;
  const activeWs = workspaces.find((w) => w.id === activeWorkspaceId);

  const runExport = (label: string, filename: string, content: string, mime: string) => {
    downloadTextFile(filename, content, mime);
    notify({
      severity: "success",
      title: "Export completed",
      detail: `Downloaded ${label} (${filename}). Presentation summary only.`,
    });
  };

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Research Artifacts, Bookmarks &amp; Reporting Exports</h1>
          <p className="page-desc">
            Inspect genuine loaded simulation provenance and export presentation-oriented CSV, JSON,
            Markdown, and printable research summaries without modifying canonical backend artifacts.
          </p>
        </div>
        <StatusPill variant="amber">PRESENTATION EXPORTS · NON-CANONICAL</StatusPill>
      </div>

      <div className="metric-grid-4">
        <MetricTile
          label="Engine Fingerprint"
          value={fmtShortHash(e.engine_fingerprint, 12)}
          sub="TimedRaceEngine"
        />
        <MetricTile
          label="Model Fingerprint"
          value={fmtShortHash(e.model_fingerprint, 12)}
          sub="Degradation & vehicle model"
        />
        <MetricTile
          label="Monte Carlo Bundle"
          value={`${e.trial_count} Paired Trials`}
          sub={fmtShortHash(e.monte_carlo_fingerprint, 12)}
          tone="cyan"
        />
        <MetricTile
          label="Policy Fingerprint"
          value={fmtShortHash(e.policy_fingerprint, 12)}
          sub={`Penalty λ=${e.deterioration_penalty}`}
        />
      </div>

      <Panel
        title="Analytical Report & Data Export Center"
        subtitle={`Active focus: Car ${frame.driver_id} · Cutoff ${fmtClockMs(frame.decision_cutoff_ms)} · All exports preserve source mode and provenance hashes`}
        accent="cyan"
      >
        <div className="metric-grid-3">
          <div className="metric-tile" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <strong>Strategy Comparison CSV</strong>
            <p className="text-muted" style={{ fontSize: "11px" }}>
              All evaluated candidates, empirical quantiles, risk-adjusted gains, and policy status.
            </p>
            <button
              type="button"
              onClick={() =>
                runExport(
                  "Strategy CSV",
                  `f1rsai_${frame.driver_id}_${frame.decision_cutoff_ms}_strategies.csv`,
                  exportStrategiesCsv(frame),
                  "text/csv;charset=utf-8",
                )
              }
            >
              <FileSpreadsheet size={13} /> Export Strategies CSV
            </button>
          </div>

          <div className="metric-tile" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <strong>Observed Timing CSV</strong>
            <p className="text-muted" style={{ fontSize: "11px" }}>
              Exact cutoff timing tower observations, tyre compounds, ages, and freshness flags.
            </p>
            <button
              type="button"
              onClick={() =>
                runExport(
                  "Timing CSV",
                  `f1rsai_${frame.driver_id}_${frame.decision_cutoff_ms}_timing.csv`,
                  exportTimingCsv(frame),
                  "text/csv;charset=utf-8",
                )
              }
            >
              <FileSpreadsheet size={13} /> Export Timing CSV
            </button>
          </div>

          <div className="metric-tile" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <strong>Sensitivity &amp; Policy CSV</strong>
            <p className="text-muted" style={{ fontSize: "11px" }}>
              Evaluated stress scenarios, parameter deltas, flips, and policy what-if results.
            </p>
            <button
              type="button"
              onClick={() =>
                runExport(
                  "Sensitivity CSV",
                  `f1rsai_${frame.driver_id}_${frame.decision_cutoff_ms}_sensitivity.csv`,
                  exportSensitivityCsv(frame),
                  "text/csv;charset=utf-8",
                )
              }
            >
              <Download size={13} /> Export Sensitivity CSV
            </button>
          </div>

          <div className="metric-tile" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <strong>Structured Decision JSON</strong>
            <p className="text-muted" style={{ fontSize: "11px" }}>
              Complete validated frame JSON wrapped with explicit non-canonical presentation notice.
            </p>
            <button
              type="button"
              onClick={() =>
                runExport(
                  "Decision JSON",
                  `f1rsai_${frame.driver_id}_${frame.decision_cutoff_ms}_decision.json`,
                  exportDecisionJson(frame),
                  "application/json;charset=utf-8",
                )
              }
            >
              <FileJson size={13} /> Export Decision JSON
            </button>
          </div>

          <div className="metric-tile" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <strong>Strategy Explanation Markdown</strong>
            <p className="text-muted" style={{ fontSize: "11px" }}>
              Portable research summary including rankings, assumptions, and SHA-256 provenance.
            </p>
            <button
              type="button"
              onClick={() =>
                runExport(
                  "Markdown Report",
                  `f1rsai_${frame.driver_id}_${frame.decision_cutoff_ms}_report.md`,
                  exportExplanationMarkdown(frame),
                  "text/markdown;charset=utf-8",
                )
              }
            >
              <FileText size={13} /> Export Markdown Report
            </button>
          </div>

          <div className="metric-tile" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <strong>Printable Research Report</strong>
            <p className="text-muted" style={{ fontSize: "11px" }}>
              Clean print stylesheet hiding shell navigation for PDF / paper briefing output.
            </p>
            <button type="button" onClick={() => window.print()}>
              <Printer size={13} /> Print Report
            </button>
          </div>
        </div>
      </Panel>

      <Panel
        title={
          <>
            <Bookmark size={14} /> Bookmarked Decisions &amp; Strategies
          </>
        }
        subtitle={
          activeWs
            ? `Stored in local workspace "${activeWs.name}"`
            : "Bookmark decisions in the Command Centre or Decision History to collect them here"
        }
      >
        {activeWs &&
        (activeWs.bookmarkedDecisions.length > 0 || activeWs.bookmarkedStrategies.length > 0) ? (
          <div className="grid-2col">
            <div>
              <strong style={{ display: "block", marginBottom: 6 }}>Bookmarked Decisions</strong>
              {activeWs.bookmarkedDecisions.length === 0 ? (
                <p className="text-muted">None yet.</p>
              ) : (
                <div className="stack" style={{ gap: 6 }}>
                  {activeWs.bookmarkedDecisions.map((b) => (
                    <div key={`${b.driverId}-${b.cutoffMs}`} className="kv-row">
                      <span>
                        <strong>{b.driverId}</strong> · #{b.sequence} ({fmtClockMs(b.cutoffMs)}) →{" "}
                        {b.recommendationId}
                      </span>
                      <button type="button" onClick={() => selectDriver(b.driverId)}>
                        Focus
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
            <div>
              <strong style={{ display: "block", marginBottom: 6 }}>Bookmarked Strategies</strong>
              {activeWs.bookmarkedStrategies.length === 0 ? (
                <p className="text-muted">None yet.</p>
              ) : (
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {activeWs.bookmarkedStrategies.map((st) => (
                    <StatusPill key={st} variant="cyan">
                      {st}
                    </StatusPill>
                  ))}
                </div>
              )}
            </div>
          </div>
        ) : (
          <p className="text-muted">
            No bookmarks saved yet. Use &ldquo;Bookmark Cutoff&rdquo; in the Race Command Centre or
            Decision History to save key moments for review.
          </p>
        )}
      </Panel>
    </motion.div>
  );
}
