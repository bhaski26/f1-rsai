import { motion } from "framer-motion";
import { ShieldAlert, ShieldCheck } from "lucide-react";
import { useStrategy } from "../app/StrategyContext";
import { CopyHashButton } from "../components/CopyHashButton";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useSettingsStore } from "../stores/useSettingsStore";
import { fmtBool, fmtPretty } from "../utils/format";

export function ModelIntegrityPage() {
  const { catalog, frame, frameLoading, frameError, refetchFrame } = useStrategy();
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load integrity metadata"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if ((frameLoading && !frame) || !frame || !catalog) {
    return <WorkstationSkeleton />;
  }

  const e = frame.record.report.explanation;
  const s = frame.record.report.sensitivity;

  const digests: Array<{ label: string; value: string; scope: string }> = [
    { label: "Dataset Fingerprint", value: frame.dataset_fingerprint, scope: "DashboardDataset" },
    {
      label: "Telemetry View Fingerprint",
      value: frame.observations.view_fingerprint,
      scope: "Observed cutoff prefix",
    },
    { label: "History Fingerprint", value: frame.history_fingerprint, scope: "Anchored driver history" },
    { label: "Record Fingerprint", value: frame.record_fingerprint, scope: `Sequence #${frame.record.sequence}` },
    {
      label: "Report Fingerprint",
      value: frame.record.report_fingerprint,
      scope: "Canonical StrategyReport",
    },
    {
      label: "Report Markdown SHA-256",
      value: frame.record.markdown_sha256,
      scope: "Deterministic Markdown export",
    },
    { label: "Decision Fingerprint", value: e.decision_fingerprint, scope: "LiveStrategyDecision" },
    { label: "Engine Fingerprint", value: e.engine_fingerprint, scope: "TimedRaceEngine" },
    { label: "Model Fingerprint", value: e.model_fingerprint, scope: "Vehicle / degradation adapter" },
    { label: "Policy Fingerprint", value: e.policy_fingerprint, scope: "LiveStrategyPolicy" },
    { label: "Monte Carlo Fingerprint", value: e.monte_carlo_fingerprint, scope: "Seeded trial bundle" },
    { label: "Checkpoint Fingerprint", value: e.checkpoint_fingerprint, scope: "MidRaceCheckpoint" },
  ];

  if (s) {
    digests.push({
      label: "Sensitivity Fingerprint",
      value: s.sensitivity_fingerprint,
      scope: "Stress & policy evaluation",
    });
  }

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Model Provenance &amp; Data Integrity</h1>
          <p className="page-desc">
            SHA-256 content digests, assumption declarations, and research governance controls.
            SHA-256 fingerprints verify deterministic artifact integrity and are not cryptographic
            digital signatures or authentication.
          </p>
        </div>
        <StatusPill variant="amber">
          <ShieldAlert size={12} /> RESEARCH ONLY · NOT DEPLOYED
        </StatusPill>
      </div>

      <div className="metric-grid-4">
        <MetricTile
          label="Data Source Mode"
          value={frame.observations.evidence_source_modes.map(fmtPretty).join(", ") || "Unknown"}
          sub="Explicit telemetry provenance"
          tone="warn"
        />
        <MetricTile
          label="Assumption Source"
          value={e.assumption_source}
          sub="Supplied checkpoint context"
        />
        <MetricTile
          label="Historical Calibration"
          value={e.historically_calibrated ? "Established" : "Not Established"}
          sub="Empirical model outputs only"
          tone="warn"
        />
        <MetricTile
          label="Deployment Authorization"
          value={frame.deployment_authorized ? "Authorized" : "Disabled (False)"}
          sub="Read-only research contract"
          tone="bad"
        />
      </div>

      <Panel
        title={
          <>
            <ShieldCheck size={14} /> Verified Artifact SHA-256 Digests
          </>
        }
        subtitle="Content-addressed reproducibility hashes · Not digital authentication"
        accent="cyan"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Artifact</th>
                <th>Scope</th>
                <th>SHA-256 Digest</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {digests.map((d) => (
                <tr key={d.label}>
                  <td>
                    <strong>{d.label}</strong>
                  </td>
                  <td className="text-muted">{d.scope}</td>
                  <td style={{ wordBreak: "break-all" }}>{d.value}</td>
                  <td>
                    <CopyHashButton value={d.value} label={d.label} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <div className="grid-2col">
        <Panel
          title="Declared Simulation & Feature Assumptions"
          subtitle={`Assumption source: ${e.assumption_source}`}
          accent="red"
        >
          <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-secondary)" }}>
            {e.assumptions.map((a) => (
              <li key={a} style={{ marginBottom: 6 }}>
                {fmtPretty(a)}
              </li>
            ))}
          </ul>
        </Panel>

        <Panel
          title="Research Boundaries & Search Budgets"
          subtitle="Hard safeguards enforced by F1-RSAI contracts"
        >
          <div className="kv-list">
            <div className="kv-row">
              <span className="kv-key">Schema Version</span>
              <span className="kv-val">{frame.schema_version}</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Candidate Search Truncated</span>
              <span className="kv-val">{fmtBool(e.candidate_search_truncated)}</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Rejected Candidates Count</span>
              <span className="kv-val">{e.rejected_candidate_count}</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Decision Cutoff / Latest View</span>
              <span className="kv-val">
                {frame.decision_cutoff_ms} ms / {frame.latest_view_cutoff_ms} ms
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Clock Accounting Scope</span>
              <span className="kv-val">completed_crossing_clock_accounting (non-causal)</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Server Mode</span>
              <span className="kv-val">Loopback-only · Read-only · Same-origin</span>
            </div>
          </div>
        </Panel>
      </div>
    </motion.div>
  );
}
