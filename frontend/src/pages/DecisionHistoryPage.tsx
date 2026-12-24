import { motion } from "framer-motion";
import { useMemo, useState } from "react";
import { useStrategy } from "../app/StrategyContext";
import { HistoryTrajectoryChart } from "../charts/HistoryTrajectoryChart";
import { CompoundBadge } from "../components/CompoundBadge";
import { CopyHashButton } from "../components/CopyHashButton";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useDriverHistoryFrames } from "../hooks/useDashboardApi";
import { useSettingsStore } from "../stores/useSettingsStore";
import type { DashboardFrame } from "../types/dashboard";
import {
  fmtClockMs,
  fmtNumber,
  fmtPretty,
  fmtShortHash,
  fmtSigned,
  fmtTrackCondition,
} from "../utils/format";

export function DecisionHistoryPage() {
  const {
    catalog,
    frame,
    frameLoading,
    frameError,
    refetchFrame,
    selectedDriverId,
    decisions,
    decisionIndex,
    selectDecisionIndex,
  } = useStrategy();
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);

  const [compareIdx, setCompareIdx] = useState<number>(0);

  const cutoffs = useMemo(() => decisions.map((d) => d.cutoff_ms), [decisions]);
  const historyQueries = useDriverHistoryFrames({
    driverId: selectedDriverId,
    cutoffs,
    datasetFingerprint: catalog?.dataset_fingerprint,
    enabled: Boolean(catalog && selectedDriverId && cutoffs.length > 0),
  });

  const loadedFrames = useMemo(
    () =>
      historyQueries
        .map((q) => q.data)
        .filter((item): item is DashboardFrame => item !== undefined),
    [historyQueries],
  );

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load decision history"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if ((frameLoading && !frame) || !frame || !catalog) {
    return <WorkstationSkeleton />;
  }

  const compareFrame =
    loadedFrames[Math.min(compareIdx, Math.max(0, loadedFrames.length - 1))] ?? frame;

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Immutable Decision History Explorer</h1>
          <p className="page-desc">
            Hash-linked chronological strategy record for car {frame.driver_id}. Each frame is
            strictly bound to its original verified telemetry cutoff without future leakage.
          </p>
        </div>
        <div className="filter-bar">
          <StatusPill variant="cyan">{decisions.length} VERIFIED RECORDS</StatusPill>
          <StatusPill>HISTORY {fmtShortHash(frame.history_fingerprint, 12)}</StatusPill>
        </div>
      </div>

      {loadedFrames.length > 0 && (
        <Panel
          title="Strategy Evolution Trajectory Across Verified Cutoffs"
          subtitle="Click any cutoff point to load that exact historical frame into the workstation"
          accent="cyan"
        >
          <HistoryTrajectoryChart
            frames={loadedFrames}
            activeCutoffMs={frame.decision_cutoff_ms}
            onSelectCutoff={selectDecisionIndex}
          />
        </Panel>
      )}

      <Panel
        title="Chronological Hash-Linked Decision Log"
        subtitle="Tracks reference & robust recommendation transitions, weather/control states, and record digests"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Seq</th>
                <th>Cutoff</th>
                <th>Reference Call</th>
                <th>Robust Call</th>
                <th>Track / Surface</th>
                <th>Car State</th>
                <th>Sources</th>
                <th>Record Fingerprint</th>
                <th>Compare</th>
              </tr>
            </thead>
            <tbody>
              {decisions.map((pt, idx) => {
                const loaded = loadedFrames.find((f) => f.decision_cutoff_ms === pt.cutoff_ms);
                const prev = idx > 0 ? decisions[idx - 1] : undefined;
                const refChanged = Boolean(
                  prev && prev.reference_recommendation_id !== pt.reference_recommendation_id,
                );
                const robChanged = Boolean(
                  prev && prev.robust_recommendation_id !== pt.robust_recommendation_id,
                );
                const drvObs = loaded?.observations.drivers.find(
                  (d) => d.driver_id === frame.driver_id,
                );
                const cond = loaded?.observations.conditions;
                const isActive = idx === decisionIndex;

                return (
                  <tr
                    key={pt.sequence}
                    className={`clickable ${isActive ? "row-selected" : ""}`}
                    onClick={() => selectDecisionIndex(idx)}
                  >
                    <td>#{pt.sequence}</td>
                    <td>{fmtClockMs(pt.cutoff_ms)}</td>
                    <td>
                      <strong>{pt.reference_recommendation_id}</strong>
                      {refChanged && (
                        <span style={{ marginLeft: 5 }}>
                          <StatusPill variant="amber">CHANGED</StatusPill>
                        </span>
                      )}
                    </td>
                    <td>
                      {pt.robust_recommendation_id ?? "Not evaluated"}
                      {robChanged && (
                        <span style={{ marginLeft: 5 }}>
                          <StatusPill variant="purple">SHIFT</StatusPill>
                        </span>
                      )}
                    </td>
                    <td>
                      {cond
                        ? `${fmtPretty(cond.condition).toUpperCase()} · ${fmtPretty(cond.surface).toUpperCase()}`
                        : "Loading..."}
                    </td>
                    <td>
                      {drvObs ? (
                        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                          P{drvObs.position ?? "—"} · L{drvObs.completed_laps ?? "—"} ·{" "}
                          <CompoundBadge compound={drvObs.compound} ageLaps={drvObs.tyre_age_laps} />
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td>
                      {loaded
                        ? loaded.observations.evidence_source_modes.map(fmtPretty).join(", ")
                        : "—"}
                    </td>
                    <td>
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                        <span>{fmtShortHash(loaded?.record_fingerprint ?? pt.report_fingerprint, 12)}</span>
                        <CopyHashButton
                          value={loaded?.record_fingerprint ?? pt.report_fingerprint}
                          label={`Record #${pt.sequence}`}
                        />
                      </span>
                    </td>
                    <td>
                      <button
                        type="button"
                        onClick={(ev) => {
                          ev.stopPropagation();
                          setCompareIdx(idx);
                        }}
                      >
                        Compare
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Panel>

      <Panel
        title={`Historical Cutoff Comparison: Active #${frame.record.sequence} vs #${compareFrame.record.sequence}`}
        subtitle="Verify how observed telemetry, weather control, and strategy recommendations evolved"
        accent="purple"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Dimension</th>
                <th>
                  Active Decision #{frame.record.sequence} ({fmtClockMs(frame.decision_cutoff_ms)})
                </th>
                <th>
                  Comparison Decision #{compareFrame.record.sequence} (
                  {fmtClockMs(compareFrame.decision_cutoff_ms)})
                </th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Reference Recommendation</td>
                <td>
                  <strong>{frame.record.report.explanation.recommended_alternative_id}</strong>
                </td>
                <td>
                  <strong>
                    {compareFrame.record.report.explanation.recommended_alternative_id}
                  </strong>
                </td>
              </tr>
              <tr>
                <td>Robust Recommendation</td>
                <td>
                  {frame.record.report.sensitivity?.robust_recommendation_id ?? "Not evaluated"}
                </td>
                <td>
                  {compareFrame.record.report.sensitivity?.robust_recommendation_id ??
                    "Not evaluated"}
                </td>
              </tr>
              <tr>
                <td>Observed Track / Surface</td>
                <td>
                  {fmtTrackCondition(frame.observations.conditions.condition)} ·{" "}
                  {fmtPretty(frame.observations.conditions.surface).toUpperCase()}
                </td>
                <td>
                  {fmtTrackCondition(compareFrame.observations.conditions.condition)} ·{" "}
                  {fmtPretty(compareFrame.observations.conditions.surface).toUpperCase()}
                </td>
              </tr>
              <tr>
                <td>Recommended Mean Pos / Risk-Adj</td>
                <td>
                  {(() => {
                    const b = frame.record.report.explanation.alternatives[0];
                    return b
                      ? `P${fmtNumber(b.outcomes.position.mean)} · ${fmtSigned(b.risk_adjusted_gain)}`
                      : "—";
                  })()}
                </td>
                <td>
                  {(() => {
                    const b = compareFrame.record.report.explanation.alternatives[0];
                    return b
                      ? `P${fmtNumber(b.outcomes.position.mean)} · ${fmtSigned(b.risk_adjusted_gain)}`
                      : "—";
                  })()}
                </td>
              </tr>
              <tr>
                <td>Previous Hash Link</td>
                <td>{fmtShortHash(frame.record.previous_record_fingerprint, 20)}</td>
                <td>{fmtShortHash(compareFrame.record.previous_record_fingerprint, 20)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </Panel>
    </motion.div>
  );
}
