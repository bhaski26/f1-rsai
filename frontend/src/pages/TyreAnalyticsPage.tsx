import { motion } from "framer-motion";
import { useStrategy } from "../app/StrategyContext";
import { PitTimelineChart } from "../charts/PitTimelineChart";
import { CompoundBadge } from "../components/CompoundBadge";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useSettingsStore } from "../stores/useSettingsStore";
import type { TyreCompound } from "../types/dashboard";
import { fmtLapTime, fmtNumber, fmtPretty, fmtSigned } from "../utils/format";

const COMPOUNDS: TyreCompound[] = ["soft", "medium", "hard", "intermediate", "wet"];

export function TyreAnalyticsPage() {
  const { frame, frameLoading, frameError, refetchFrame, selectedAlternative, selectAlternative } =
    useStrategy();
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load tyre analytics"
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
  const focusedDriver = frame.observations.drivers.find((d) => d.driver_id === frame.driver_id);
  const focusedFeatures = e.features.drivers.find((d) => d.driver_id === frame.driver_id);

  // Count compounds currently mounted across observed field
  const mountedCounts = COMPOUNDS.map((c) => ({
    compound: c,
    count: frame.observations.drivers.filter((d) => d.compound === c).length,
  }));

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Tyre Analytics &amp; Stint Intelligence</h1>
          <p className="page-desc">
            Observed tyre compound age, physical set identities, planned stint transitions, and
            live degradation inference. Unavailable telemetry (such as tyre temperature or wear %)
            is never fabricated.
          </p>
        </div>
        <div className="filter-bar">
          {mountedCounts.map(({ compound, count }) => (
            <span key={compound} className="topbar-meta-chip">
              <CompoundBadge compound={compound} />
              <strong>{count}</strong>
            </span>
          ))}
        </div>
      </div>

      <div className="metric-grid-4">
        <MetricTile
          label="Observed Current Compound"
          value={fmtPretty(focusedDriver?.compound).toUpperCase()}
          sub={`Set: ${focusedDriver?.tyre_set_id ?? "Unavailable"} · Status: ${focusedDriver?.tyre_status ?? "missing"}`}
        />
        <MetricTile
          label="Observed Tyre Age"
          value={
            focusedDriver?.tyre_age_laps !== null && focusedDriver?.tyre_age_laps !== undefined
              ? `${focusedDriver.tyre_age_laps} laps`
              : "Unavailable"
          }
          sub={`Completed: ${focusedDriver?.completed_laps ?? "—"} / ${frame.observations.scheduled_laps} laps`}
        />
        <MetricTile
          label="Predicted Next-Lap Deg Δ"
          value={
            focusedFeatures?.inference_status === "predicted" &&
            focusedFeatures.next_lap_degradation_change_seconds !== null
              ? `${fmtSigned(focusedFeatures.next_lap_degradation_change_seconds, 4)} s`
              : "Not Predicted"
          }
          sub={`Inference: ${fmtPretty(focusedFeatures?.inference_status)}`}
          tone={focusedFeatures?.inference_status === "predicted" ? "cyan" : "default"}
        />
        <MetricTile
          label="Reported Lap Pace Window"
          value={`${focusedFeatures?.reported_laps.length ?? 0} laps`}
          sub={`Configured pace window: ${e.features.pace_window_laps} laps`}
        />
      </div>

      <Panel
        title="Observed Stint vs. Planned Pit-Stop Timelines"
        subtitle="Clear boundary between observed tyre history (solid) and planned initial stops (dashed)"
        actions={<StatusPill variant="cyan">CAR {frame.driver_id}</StatusPill>}
        accent="cyan"
      >
        <PitTimelineChart
          alternatives={e.alternatives}
          driver={focusedDriver}
          scheduledLaps={frame.observations.scheduled_laps}
          referenceId={e.recommended_alternative_id}
          robustId={s?.robust_recommendation_id ?? null}
          selectedId={selectedAlternative.alternative_id}
          onSelect={selectAlternative}
        />
      </Panel>

      <div className="grid-2col">
        <Panel
          title="Observed Field Tyre Allocation"
          subtitle="Observed at decision cutoff · Never interpolated from simulation"
          actions={<StatusPill>OBSERVED</StatusPill>}
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Car</th>
                  <th>Compound</th>
                  <th>Age</th>
                  <th>Physical Set ID</th>
                  <th>Tyre Status</th>
                  <th>Deg Inference</th>
                </tr>
              </thead>
              <tbody>
                {frame.observations.drivers.map((d) => {
                  const feat = e.features.drivers.find((f) => f.driver_id === d.driver_id);
                  return (
                    <tr
                      key={d.driver_id}
                      className={d.driver_id === frame.driver_id ? "row-selected" : ""}
                    >
                      <td>
                        <strong>{d.driver_id}</strong>
                      </td>
                      <td>
                        <CompoundBadge compound={d.compound} showLabel setId={d.tyre_set_id} />
                      </td>
                      <td>{d.tyre_age_laps !== null ? `${d.tyre_age_laps}L` : "—"}</td>
                      <td>{d.tyre_set_id ?? "Unavailable"}</td>
                      <td>{fmtPretty(d.tyre_status)}</td>
                      <td>
                        {feat?.inference_status === "predicted" &&
                        feat.next_lap_degradation_change_seconds !== null
                          ? `${fmtSigned(feat.next_lap_degradation_change_seconds, 4)}s`
                          : fmtPretty(feat?.inference_status)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel
          title="Reported Lap Pace & Unsupported Telemetry Boundary"
          subtitle={`Reported laps for ${frame.driver_id} at cutoff ${frame.decision_cutoff_ms} ms`}
        >
          {focusedFeatures && focusedFeatures.reported_laps.length > 0 ? (
            <div className="table-wrap" style={{ marginBottom: 12 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Lap</th>
                    <th>Reported Lap Time</th>
                    <th>Evidence Records</th>
                  </tr>
                </thead>
                <tbody>
                  {focusedFeatures.reported_laps.map((sample) => (
                    <tr key={sample.completed_lap}>
                      <td>Lap {sample.completed_lap}</td>
                      <td>{fmtLapTime(sample.lap_time_seconds)}</td>
                      <td>{sample.evidence.length}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-muted" style={{ marginBottom: 12 }}>
              No individual lap-time samples were reported in the telemetry window for car{" "}
              {frame.driver_id} at this cutoff.
            </p>
          )}

          <div className="kv-list">
            <div className="kv-row">
              <span className="kv-key">Tyre Surface / Carcass Temp</span>
              <span className="kv-val text-muted">Unavailable in telemetry contract</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Direct Wear % / Remaining Life</span>
              <span className="kv-val text-muted">Unavailable (not fabricated)</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Selected Plan Remaining Stops</span>
              <span className="kv-val">
                {selectedAlternative.initial_remaining_plan.length > 0
                  ? selectedAlternative.initial_remaining_plan
                      .map((p) => `L${p.pit_lap} ${p.compound.toUpperCase()} (${p.tyre_set_id})`)
                      .join(" → ")
                  : "None planned"}
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Simulated Adaptive First Stop</span>
              <span className="kv-val">
                {selectedAlternative.outcomes.first_future_stop_lap
                  ? `Mean Lap ${fmtNumber(selectedAlternative.outcomes.first_future_stop_lap.mean, 1)}`
                  : "None sampled"}
              </span>
            </div>
          </div>
        </Panel>
      </div>
    </motion.div>
  );
}
