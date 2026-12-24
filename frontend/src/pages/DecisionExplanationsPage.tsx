import { motion } from "framer-motion";
import { useStrategy } from "../app/StrategyContext";
import { ClockAttributionChart } from "../charts/ClockAttributionChart";
import { GateCard } from "../components/GateCard";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useSettingsStore } from "../stores/useSettingsStore";
import { fmtBool, fmtNumber, fmtPercent, fmtPretty, fmtSigned } from "../utils/format";

export function DecisionExplanationsPage() {
  const { frame, frameLoading, frameError, refetchFrame, selectedAlternative, selectAlternative } =
    useStrategy();
  const settings = useSettingsStore((s) => s.settings);

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load decision explanations"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if ((frameLoading && !frame) || !frame || !selectedAlternative) {
    return <WorkstationSkeleton />;
  }

  const e = frame.record.report.explanation;
  const s = frame.record.report.sensitivity;
  const clock = selectedAlternative.time_attribution;
  const paired = selectedAlternative.paired_positions;

  return (
    <motion.div
      initial={settings.reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Explainable AI &amp; Race-Clock Attribution</h1>
          <p className="page-desc">
            Deterministic policy-gate evidence, paired finishing outcomes, and completed-distance
            clock accounting (Baseline − Alternative; positive = faster). Accounting does not imply
            independent causal effects.
          </p>
        </div>
        <div className="filter-bar">
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span className="text-muted" style={{ fontSize: "11px" }}>
              Inspected Candidate:
            </span>
            <select
              aria-label="Inspected strategy candidate"
              value={selectedAlternative.alternative_id}
              onChange={(ev) => selectAlternative(ev.target.value)}
            >
              {e.alternatives.map((a) => (
                <option key={a.alternative_id} value={a.alternative_id}>
                  #{a.rank} · {a.alternative_id} ({a.eligible ? "Eligible" : "Rejected"})
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      <div className="metric-grid-4">
        <MetricTile
          label="Original Reference Call"
          value={e.recommended_alternative_id}
          sub={fmtPretty(e.selection_reason)}
          tone="cyan"
        />
        <MetricTile
          label="Robust Call"
          value={s ? s.robust_recommendation_id : "Not evaluated"}
          sub={s ? `Across ${s.scenarios.length} stress cases` : "Attach sensitivity"}
          tone="purple"
        />
        <MetricTile
          label="Inspected Candidate Status"
          value={selectedAlternative.eligible ? "ELIGIBLE" : "REJECTED"}
          sub={`Rank #${selectedAlternative.rank} · Risk-Adj ${fmtSigned(selectedAlternative.risk_adjusted_gain)}`}
          tone={selectedAlternative.eligible ? "good" : "bad"}
        />
        <MetricTile
          label="Search Space Completeness"
          value={fmtBool(!e.candidate_search_truncated, "COMPLETE", "TRUNCATED")}
          sub={`Rejected candidates: ${e.rejected_candidate_count}`}
        />
      </div>

      <div className="grid-2col">
        <Panel
          title={`Exact Policy Eligibility Gates (${selectedAlternative.alternative_id})`}
          subtitle="Reproduces Phase 8 decision thresholds directly from backend evidence"
          accent="red"
        >
          {selectedAlternative.policy_gates.length > 0 ? (
            <div className="metric-grid-2">
              {selectedAlternative.policy_gates.map((g) => (
                <GateCard key={g.code} gate={g} />
              ))}
            </div>
          ) : (
            <p className="text-muted">
              Baseline reference strategy; eligibility gates apply to non-baseline alternatives.
            </p>
          )}

          {paired && (
            <div style={{ marginTop: 14 }}>
              <div
                className="text-muted"
                style={{ fontSize: "10px", fontWeight: 800, textTransform: "uppercase", marginBottom: 6 }}
              >
                Paired Finishing-Position Evidence vs. Baseline ({paired.position_gain.sample_count} Trials)
              </div>
              <div className="metric-grid-3">
                <MetricTile
                  label="Improved"
                  value={`${paired.improved_count} (${fmtPercent(paired.improvement_probability, 0)})`}
                  tone="good"
                />
                <MetricTile
                  label="Unchanged"
                  value={`${paired.unchanged_count} (${fmtPercent(paired.unchanged_probability, 0)})`}
                />
                <MetricTile
                  label="Deteriorated"
                  value={`${paired.deteriorated_count} (${fmtPercent(paired.deterioration_probability, 0)})`}
                  tone={paired.deteriorated_count > 0 ? "bad" : "default"}
                />
              </div>
            </div>
          )}
        </Panel>

        <Panel
          title="Completed-Distance Race-Clock Accounting"
          subtitle="Baseline clock duration minus alternative clock duration (+ = faster alternative; non-causal)"
          actions={
            clock ? (
              <StatusPill variant={(clock.mean_time_gain_seconds ?? 0) >= 0 ? "green" : "danger"}>
                {fmtSigned(clock.mean_time_gain_seconds, 3)} s
              </StatusPill>
            ) : (
              <StatusPill>BASELINE</StatusPill>
            )
          }
          accent="cyan"
        >
          {clock ? (
            <div className="stack">
              <div className="metric-grid-3">
                <MetricTile
                  label="Comparable Pairs"
                  value={`${clock.comparable_trial_indices.length} / ${clock.trial_count}`}
                />
                <MetricTile
                  label="Excluded Nonfinish"
                  value={String(clock.excluded_nonfinish_count)}
                />
                <MetricTile
                  label="Excluded Distance"
                  value={String(clock.excluded_distance_count)}
                />
              </div>
              <ClockAttributionChart
                factors={clock.mean_factor_gains}
                showZeroFactors={settings.showZeroClockFactors}
                height={230}
              />
            </div>
          ) : (
            <p className="text-muted">
              Select a non-baseline strategy alternative to inspect signed race-clock factor
              contributions.
            </p>
          )}
        </Panel>
      </div>

      {clock && (
        <Panel title="Full Clock Factor Decomposition Table" subtitle={`Scope: ${clock.scope}`}>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Clock Component</th>
                  <th>Baseline − Alternative (s)</th>
                  <th>Direction</th>
                </tr>
              </thead>
              <tbody>
                {[...clock.mean_factor_gains]
                  .sort((a, b) => Math.abs(b.seconds) - Math.abs(a.seconds))
                  .map((f) => (
                    <tr key={f.factor}>
                      <td>{fmtPretty(f.factor)}</td>
                      <td className={f.seconds > 1e-4 ? "text-good" : f.seconds < -1e-4 ? "text-bad" : ""}>
                        {fmtSigned(f.seconds, 5)} s
                      </td>
                      <td className="text-muted">
                        {f.seconds > 1e-4
                          ? "Alternative faster"
                          : f.seconds < -1e-4
                            ? "Alternative slower"
                            : "Neutral"}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      <Panel title="Model Assumptions & Research Scope" subtitle={`Source: ${e.assumption_source}`}>
        <div className="grid-2col">
          <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-secondary)" }}>
            {e.assumptions.map((a) => (
              <li key={a} style={{ marginBottom: 5 }}>
                {fmtPretty(a)}
              </li>
            ))}
          </ul>
          <div className="kv-list">
            <div className="kv-row">
              <span className="kv-key">Deterioration Penalty (λ)</span>
              <span className="kv-val">{fmtNumber(e.deterioration_penalty, 2)}</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Causal Attribution Claimed</span>
              <span className="kv-val">False (Accounting only)</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Historically Calibrated</span>
              <span className="kv-val">False</span>
            </div>
          </div>
        </div>
      </Panel>
    </motion.div>
  );
}
