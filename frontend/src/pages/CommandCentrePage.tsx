import { motion } from "framer-motion";
import { Bookmark, Eye, RotateCcw } from "lucide-react";
import { useState } from "react";
import { useStrategy } from "../app/StrategyContext";
import { PitTimelineChart } from "../charts/PitTimelineChart";
import { PositionRangeChart } from "../charts/PositionRangeChart";
import { CompoundBadge } from "../components/CompoundBadge";
import { Disclosure } from "../components/Disclosure";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { DecisionIntelligencePanel } from "../features/strategy/DecisionIntelligencePanel";
import { StrategyComparisonCard } from "../features/strategy/StrategyComparisonCard";
import { TimingTower } from "../features/timing/TimingTower";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore, type LayoutPreset } from "../stores/useSettingsStore";
import { useWorkspaceStore } from "../stores/useWorkspaceStore";
import { fmtClockMs, fmtNumber, fmtPretty, fmtSigned } from "../utils/format";

const PRESET_OPTIONS: Array<{ id: LayoutPreset; label: string }> = [
  { id: "race_strategist", label: "Race Strategist" },
  { id: "simulation_engineer", label: "Simulation Engineer" },
  { id: "telemetry_analyst", label: "Telemetry Analyst" },
  { id: "tyre_analyst", label: "Tyre Analyst" },
  { id: "compact_view", label: "Compact View" },
];

export function CommandCentrePage() {
  const {
    catalog,
    catalogLoading,
    catalogError,
    refetchCatalog,
    frame,
    frameLoading,
    frameError,
    refetchFrame,
    selectedDriverId,
    selectDriver,
    selectedAlternative,
    selectAlternative,
  } = useStrategy();

  const settings = useSettingsStore((s) => s.settings);
  const setLayoutPreset = useSettingsStore((s) => s.setLayoutPreset);
  const togglePanel = useSettingsStore((s) => s.togglePanel);
  const resetLayout = useSettingsStore((s) => s.resetLayout);
  const toggleDecisionBookmark = useWorkspaceStore((s) => s.toggleDecisionBookmark);
  const notify = useNotificationStore((s) => s.notify);

  const [panelMenuOpen, setPanelMenuOpen] = useState(false);
  const [chartView, setChartView] = useState<"distribution" | "timeline">("distribution");

  if (catalogError) {
    return (
      <ErrorStateBanner
        title="Unable to connect to F1-RSAI dashboard backend"
        message={catalogError.message}
        onRetry={refetchCatalog}
      />
    );
  }

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load verified decision frame"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if (catalogLoading || (frameLoading && !frame) || !catalog || !frame || !selectedAlternative) {
    return <WorkstationSkeleton />;
  }

  const e = frame.record.report.explanation;
  const s = frame.record.report.sensitivity;
  const isWorkstation = settings.density === "workstation";
  const availableDriverIds = new Set(catalog.drivers.map((d) => d.driver_id));
  const focusedDriverRow = frame.observations.drivers.find(
    (d) => d.driver_id === frame.driver_id,
  );
  const vp = settings.visiblePanels;

  const gridTemplate =
    vp.timingTower && vp.decisionIntelligence
      ? undefined
      : vp.timingTower
        ? "310px minmax(0, 1fr)"
        : vp.decisionIntelligence
          ? "minmax(0, 1fr) 330px"
          : "1fr";

  return (
    <motion.div
      initial={settings.reducedMotion ? false : { opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}
      className="stack"
    >
      {/* Clean Page Header with Contextual Controls */}
      <div className="page-header">
        <div>
          <h1 className="page-title">Race Command Centre</h1>
          <p className="page-desc">
            {catalog.session.race.season} Round {catalog.session.race.round_number} ·{" "}
            {fmtPretty(catalog.circuit_id)} · Focus Car{" "}
            <strong className="mono">{frame.driver_id}</strong> at cutoff{" "}
            <span className="mono">{fmtClockMs(frame.decision_cutoff_ms)}</span>
          </p>
        </div>

        <div className="filter-bar" style={{ position: "relative" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span className="sr-only">Layout preset</span>
            <select
              aria-label="Workstation layout preset"
              value={settings.layoutPreset}
              onChange={(ev) => setLayoutPreset(ev.target.value as LayoutPreset)}
            >
              {PRESET_OPTIONS.map((p) => (
                <option key={p.id} value={p.id}>
                  Preset: {p.label}
                </option>
              ))}
            </select>
          </label>

          <button
            type="button"
            onClick={() => {
              const added = toggleDecisionBookmark({
                driverId: frame.driver_id,
                sequence: frame.record.sequence,
                cutoffMs: frame.decision_cutoff_ms,
                recommendationId: e.recommended_alternative_id,
              });
              notify({
                severity: "info",
                title: added ? "Decision bookmarked" : "Bookmark removed",
                detail: `${frame.driver_id} Decision #${frame.record.sequence} (${e.recommended_alternative_id}).`,
              });
            }}
          >
            <Bookmark size={14} /> Bookmark
          </button>

          <button
            type="button"
            onClick={() => setPanelMenuOpen((v) => !v)}
            aria-expanded={panelMenuOpen}
          >
            <Eye size={14} /> Panels
          </button>

          {panelMenuOpen && (
            <div
              className="panel"
              style={{
                position: "absolute",
                right: 0,
                top: "calc(100% + 8px)",
                width: 240,
                zIndex: 50,
                boxShadow: "var(--shadow-elevated)",
              }}
            >
              <div className="stack" style={{ gap: 10 }}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    fontSize: "12px",
                    fontWeight: 600,
                  }}
                >
                  <span>Visible Panels</span>
                  <button
                    type="button"
                    onClick={resetLayout}
                    style={{ padding: "3px 7px", fontSize: "11px" }}
                  >
                    <RotateCcw size={11} /> Reset
                  </button>
                </div>
                {(
                  [
                    ["timingTower", "Timing Tower"],
                    ["strategyComparison", "Ref vs. Robust Cards"],
                    ["positionChart", "Position Distribution"],
                    ["pitTimeline", "Pit-Stop Timelines"],
                    ["alternativesTable", "Alternatives Table"],
                    ["decisionIntelligence", "Decision Summary"],
                  ] as const
                ).map(([key, label]) => (
                  <label
                    key={key}
                    style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}
                  >
                    <input
                      type="checkbox"
                      checked={vp[key]}
                      onChange={() => togglePanel(key)}
                    />
                    <span>{label}</span>
                  </label>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Balanced 3-Column Workstation Grid */}
      <div
        className="command-grid"
        style={gridTemplate ? { gridTemplateColumns: gridTemplate } : undefined}
      >
        {vp.timingTower && (
          <div className="stack">
            <TimingTower
              drivers={frame.observations.drivers}
              scheduledLaps={frame.observations.scheduled_laps}
              selectedDriverId={selectedDriverId}
              availableDriverIds={availableDriverIds}
              onSelectDriver={selectDriver}
            />

            <Disclosure
              title="Causal Cutoff & Provenance"
              summary={`Cutoff ${frame.decision_cutoff_ms} ms · ${e.trial_count} paired trials`}
              badge={<StatusPill variant="amber">Synthetic</StatusPill>}
              defaultOpen={isWorkstation}
            >
              <p className="text-muted" style={{ fontSize: "12.5px", lineHeight: 1.55 }}>
                Observations reflect telemetry strictly available at cutoff{" "}
                <span className="mono">{frame.decision_cutoff_ms} ms</span>. Future data is never
                substituted into historical replay frames. Empirical P05–P95 ranges are from{" "}
                <strong className="mono">{e.trial_count}</strong> paired trials and are not
                calibrated forecast intervals.
              </p>
            </Disclosure>
          </div>
        )}

        {/* Primary Focal Centre Column */}
        <div className="stack">
          {vp.strategyComparison && (
            <StrategyComparisonCard frame={frame} onInspect={selectAlternative} />
          )}

          {(vp.positionChart || vp.pitTimeline) && (
            <Panel
              title={
                isWorkstation || chartView === "distribution"
                  ? "Finishing-Position Uncertainty"
                  : "Pit-Stop Strategy Timelines"
              }
              subtitle={
                isWorkstation || chartView === "distribution"
                  ? `Empirical P05–P50–P95 & Mean across ${e.trial_count} paired trials · Click any candidate to inspect`
                  : `Solid = observed stint · Dashed = initial remaining pit plan (Cutoff L${focusedDriverRow?.completed_laps ?? "—"}/${frame.observations.scheduled_laps})`
              }
              actions={
                !isWorkstation && vp.positionChart && vp.pitTimeline ? (
                  <div className="tab-group" role="tablist" aria-label="Primary chart mode">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={chartView === "distribution"}
                      className={`tab-pill ${chartView === "distribution" ? "active" : ""}`}
                      onClick={() => setChartView("distribution")}
                    >
                      Position Range
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={chartView === "timeline"}
                      className={`tab-pill ${chartView === "timeline" ? "active" : ""}`}
                      onClick={() => setChartView("timeline")}
                    >
                      Pit Timeline
                    </button>
                  </div>
                ) : (
                  <StatusPill variant="cyan">{e.trial_count} Trials</StatusPill>
                )
              }
            >
              {(isWorkstation || chartView === "distribution") && vp.positionChart && (
                <PositionRangeChart
                  alternatives={e.alternatives}
                  referenceId={e.recommended_alternative_id}
                  robustId={s?.robust_recommendation_id ?? null}
                  selectedId={selectedAlternative.alternative_id}
                  fieldSize={frame.observations.drivers.length}
                  height={isWorkstation ? 220 : 280}
                  onSelect={selectAlternative}
                />
              )}

              {!isWorkstation && chartView === "timeline" && vp.pitTimeline && (
                <PitTimelineChart
                  alternatives={e.alternatives}
                  driver={focusedDriverRow}
                  scheduledLaps={frame.observations.scheduled_laps}
                  referenceId={e.recommended_alternative_id}
                  robustId={s?.robust_recommendation_id ?? null}
                  selectedId={selectedAlternative.alternative_id}
                  onSelect={selectAlternative}
                />
              )}
            </Panel>
          )}

          {isWorkstation && vp.pitTimeline && (
            <Panel
              title="Pit-Stop Strategy Timelines"
              subtitle="Solid bars = observed stint · Dashed bars = initial remaining pit plan"
              actions={
                <StatusPill>
                  L{focusedDriverRow?.completed_laps ?? "—"}/{frame.observations.scheduled_laps}
                </StatusPill>
              }
            >
              <PitTimelineChart
                alternatives={e.alternatives}
                driver={focusedDriverRow}
                scheduledLaps={frame.observations.scheduled_laps}
                referenceId={e.recommended_alternative_id}
                robustId={s?.robust_recommendation_id ?? null}
                selectedId={selectedAlternative.alternative_id}
                onSelect={selectAlternative}
              />
            </Panel>
          )}

          {vp.alternativesTable && (
            <Disclosure
              title="Evaluated Strategy Alternatives"
              summary={`${e.alternatives.length} policy-ranked options · Click any row to synchronize decision summary`}
              badge={<StatusPill>{e.alternatives.length} Candidates</StatusPill>}
              defaultOpen={isWorkstation}
            >
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Strategy</th>
                      <th>Initial Plan</th>
                      <th>Mean Pos</th>
                      <th>P05 / P50 / P95</th>
                      <th>Risk-Adj</th>
                      <th>Policy</th>
                    </tr>
                  </thead>
                  <tbody>
                    {e.alternatives.map((a) => {
                      const isSel = a.alternative_id === selectedAlternative.alternative_id;
                      const isRef = a.alternative_id === e.recommended_alternative_id;
                      const isRob = a.alternative_id === s?.robust_recommendation_id;
                      return (
                        <tr
                          key={a.alternative_id}
                          className={`clickable ${isSel ? "row-selected" : ""}`}
                          onClick={() => selectAlternative(a.alternative_id)}
                        >
                          <td>{a.rank}</td>
                          <td>
                            <span style={{ fontWeight: 600 }}>{a.alternative_id}</span>
                            {isRef && (
                              <span style={{ marginLeft: 6 }}>
                                <StatusPill variant="red">REF</StatusPill>
                              </span>
                            )}
                            {isRob && (
                              <span style={{ marginLeft: 4 }}>
                                <StatusPill variant="purple">ROB</StatusPill>
                              </span>
                            )}
                          </td>
                          <td>
                            {a.initial_remaining_plan.length > 0 ? (
                              <span style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
                                {a.initial_remaining_plan.map((st) => (
                                  <span
                                    key={st.pit_lap}
                                    style={{ display: "inline-flex", gap: 4, alignItems: "center" }}
                                  >
                                    L{st.pit_lap} <CompoundBadge compound={st.compound} />
                                  </span>
                                ))}
                              </span>
                            ) : (
                              <span className="text-muted">Stay out</span>
                            )}
                          </td>
                          <td>P{fmtNumber(a.outcomes.position.mean, settings.numericPrecision)}</td>
                          <td>
                            {fmtNumber(a.outcomes.position.p05, 1)} /{" "}
                            {fmtNumber(a.outcomes.position.p50, 1)} /{" "}
                            {fmtNumber(a.outcomes.position.p95, 1)}
                          </td>
                          <td
                            className={
                              a.risk_adjusted_gain > 0
                                ? "text-good"
                                : a.risk_adjusted_gain < 0
                                  ? "text-bad"
                                  : ""
                            }
                          >
                            {fmtSigned(a.risk_adjusted_gain, settings.numericPrecision)}
                          </td>
                          <td className={a.eligible ? "text-good" : "text-bad"}>
                            {a.eligible ? "Eligible" : "Rejected"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </Disclosure>
          )}
        </div>

        {vp.decisionIntelligence && (
          <DecisionIntelligencePanel frame={frame} inspected={selectedAlternative} />
        )}
      </div>
    </motion.div>
  );
}
