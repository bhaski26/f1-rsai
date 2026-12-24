import { motion } from "framer-motion";
import { ArrowUpDown, Bookmark } from "lucide-react";
import { useMemo, useState } from "react";
import { useStrategy } from "../app/StrategyContext";
import { ClockAttributionChart } from "../charts/ClockAttributionChart";
import { PitTimelineChart } from "../charts/PitTimelineChart";
import { CompoundBadge } from "../components/CompoundBadge";
import { GateCard } from "../components/GateCard";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore } from "../stores/useSettingsStore";
import { useWorkspaceStore } from "../stores/useWorkspaceStore";
import type { TyreCompound } from "../types/dashboard";
import { fmtNumber, fmtPercent, fmtPretty, fmtSigned } from "../utils/format";

type SortKey = "rank" | "mean" | "risk_gain" | "win" | "finish";

export function StrategyIntelligencePage() {
  const { frame, frameLoading, frameError, refetchFrame, selectedAlternative, selectAlternative } =
    useStrategy();
  const settings = useSettingsStore((s) => s.settings);
  const toggleStrategyBookmark = useWorkspaceStore((s) => s.toggleStrategyBookmark);
  const notify = useNotificationStore((s) => s.notify);

  const [eligibilityFilter, setEligibilityFilter] = useState<"all" | "eligible" | "rejected">(
    "all",
  );
  const [compoundFilter, setCompoundFilter] = useState<"all" | TyreCompound>("all");
  const [searchText, setSearchText] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("rank");
  const [sortAsc, setSortAsc] = useState(true);
  const [compareId, setCompareId] = useState<string>("");

  const e = frame?.record.report.explanation;
  const s = frame?.record.report.sensitivity;

  const filtered = useMemo(() => {
    if (!e) return [];
    const q = searchText.trim().toLowerCase();
    const base = e.alternatives.filter((a) => {
      if (eligibilityFilter === "eligible" && !a.eligible) return false;
      if (eligibilityFilter === "rejected" && a.eligible) return false;
      if (
        compoundFilter !== "all" &&
        !a.initial_remaining_plan.some((p) => p.compound === compoundFilter)
      ) {
        return false;
      }
      if (q && !a.alternative_id.toLowerCase().includes(q)) return false;
      return true;
    });
    return [...base].sort((a, b) => {
      let diff = 0;
      if (sortKey === "rank") diff = a.rank - b.rank;
      else if (sortKey === "mean") diff = a.outcomes.position.mean - b.outcomes.position.mean;
      else if (sortKey === "risk_gain") diff = b.risk_adjusted_gain - a.risk_adjusted_gain;
      else if (sortKey === "win") diff = b.outcomes.win_probability - a.outcomes.win_probability;
      else if (sortKey === "finish")
        diff = b.outcomes.finish_probability - a.outcomes.finish_probability;
      return sortAsc ? diff : -diff;
    });
  }, [e, eligibilityFilter, compoundFilter, searchText, sortKey, sortAsc]);

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load strategy intelligence"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if ((frameLoading && !frame) || !frame || !e || !selectedAlternative) {
    return <WorkstationSkeleton />;
  }

  const compareAlt =
    e.alternatives.find((a) => a.alternative_id === compareId) ??
    e.alternatives.find((a) => a.alternative_id !== selectedAlternative.alternative_id) ??
    selectedAlternative;

  const focusedDriver = frame.observations.drivers.find((d) => d.driver_id === frame.driver_id);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc((v) => !v);
    else {
      setSortKey(key);
      setSortAsc(true);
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
          <h1 className="page-title">Strategy Intelligence &amp; Comparison</h1>
          <p className="page-desc">
            Search, filter, sort, bookmark, and compare policy-ranked strategies for car{" "}
            {frame.driver_id} without losing reference recommendation context.
          </p>
        </div>
        <div className="filter-bar">
          <input
            type="search"
            placeholder="Search strategy ID..."
            aria-label="Search strategy ID"
            value={searchText}
            onChange={(ev) => setSearchText(ev.target.value)}
            style={{ width: 170 }}
          />
          <select
            aria-label="Filter by planned compound"
            value={compoundFilter}
            onChange={(ev) => setCompoundFilter(ev.target.value as "all" | TyreCompound)}
          >
            <option value="all">All Compounds</option>
            <option value="soft">Soft</option>
            <option value="medium">Medium</option>
            <option value="hard">Hard</option>
            <option value="intermediate">Intermediate</option>
            <option value="wet">Wet</option>
          </select>
          <div className="tab-group" role="tablist" aria-label="Filter by eligibility">
            {(["all", "eligible", "rejected"] as const).map((f) => (
              <button
                key={f}
                type="button"
                role="tab"
                aria-selected={eligibilityFilter === f}
                className={`tab-pill ${eligibilityFilter === f ? "active" : ""}`}
                onClick={() => setEligibilityFilter(f)}
              >
                {f.toUpperCase()}
              </button>
            ))}
          </div>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span className="text-muted" style={{ fontSize: "11px" }}>
              Compare vs:
            </span>
            <select
              aria-label="Compare strategy"
              value={compareAlt.alternative_id}
              onChange={(ev) => setCompareId(ev.target.value)}
            >
              {e.alternatives.map((a) => (
                <option key={a.alternative_id} value={a.alternative_id}>
                  #{a.rank} · {a.alternative_id}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      <Panel
        title="Ranked Strategy Alternatives Matrix"
        subtitle={`Reference call: ${e.recommended_alternative_id} (${fmtPretty(e.selection_reason)}) · Robust call: ${s?.robust_recommendation_id ?? "Not evaluated"}`}
        actions={<StatusPill variant="cyan">{filtered.length} SHOWN</StatusPill>}
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th className="sortable" onClick={() => toggleSort("rank")}>
                  Rank <ArrowUpDown size={11} />
                </th>
                <th>Strategy</th>
                <th>Initial Pit Plan &amp; Physical Set</th>
                <th className="sortable" onClick={() => toggleSort("mean")}>
                  Mean Pos <ArrowUpDown size={11} />
                </th>
                <th>P05 / P50 / P95</th>
                <th>Exp. Gain</th>
                <th className="sortable" onClick={() => toggleSort("risk_gain")}>
                  Risk-Adj <ArrowUpDown size={11} />
                </th>
                <th>Imp / Det</th>
                <th className="sortable" onClick={() => toggleSort("finish")}>
                  Finish / Class. <ArrowUpDown size={11} />
                </th>
                <th className="sortable" onClick={() => toggleSort("win")}>
                  Win / Pod <ArrowUpDown size={11} />
                </th>
                <th>Status</th>
                <th>Save</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((a) => {
                const isSel = a.alternative_id === selectedAlternative.alternative_id;
                return (
                  <tr
                    key={a.alternative_id}
                    className={`clickable ${isSel ? "row-selected" : ""}`}
                    onClick={() => selectAlternative(a.alternative_id)}
                  >
                    <td>#{a.rank}</td>
                    <td>
                      <strong>{a.alternative_id}</strong>
                      {a.alternative_id === e.recommended_alternative_id && (
                        <span style={{ marginLeft: 5 }}>
                          <StatusPill variant="red">REF</StatusPill>
                        </span>
                      )}
                      {a.alternative_id === s?.robust_recommendation_id && (
                        <span style={{ marginLeft: 4 }}>
                          <StatusPill variant="purple">ROB</StatusPill>
                        </span>
                      )}
                    </td>
                    <td>
                      {a.initial_remaining_plan.length > 0 ? (
                        a.initial_remaining_plan.map((st) => (
                          <span
                            key={st.pit_lap}
                            style={{ display: "inline-flex", gap: 5, alignItems: "center", marginRight: 8 }}
                          >
                            L{st.pit_lap} <CompoundBadge compound={st.compound} setId={st.tyre_set_id} />
                            <span className="text-muted" style={{ fontSize: "10px" }}>
                              ({st.tyre_set_id})
                            </span>
                          </span>
                        ))
                      ) : (
                        <span className="text-muted">No initial stop</span>
                      )}
                    </td>
                    <td>P{fmtNumber(a.outcomes.position.mean, settings.numericPrecision)}</td>
                    <td>
                      {fmtNumber(a.outcomes.position.p05, 1)} /{" "}
                      {fmtNumber(a.outcomes.position.p50, 1)} /{" "}
                      {fmtNumber(a.outcomes.position.p95, 1)}
                    </td>
                    <td>
                      {a.paired_positions
                        ? fmtSigned(a.paired_positions.position_gain.mean, settings.numericPrecision)
                        : "Baseline"}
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
                    <td>
                      {a.paired_positions
                        ? `${fmtPercent(a.paired_positions.improvement_probability, 0)} / ${fmtPercent(a.paired_positions.deterioration_probability, 0)}`
                        : "—"}
                    </td>
                    <td>
                      {fmtPercent(a.outcomes.finish_probability, 0)} /{" "}
                      {fmtPercent(a.outcomes.classified_probability, 0)}
                    </td>
                    <td>
                      {fmtPercent(a.outcomes.win_probability, 0)} /{" "}
                      {fmtPercent(a.outcomes.podium_probability, 0)}
                    </td>
                    <td className={a.eligible ? "text-good" : "text-bad"}>
                      {a.eligible ? "Eligible" : "Rejected"}
                    </td>
                    <td>
                      <button
                        type="button"
                        onClick={(ev) => {
                          ev.stopPropagation();
                          const added = toggleStrategyBookmark(a.alternative_id);
                          notify({
                            severity: "info",
                            title: added ? "Strategy bookmarked" : "Bookmark removed",
                            detail: a.alternative_id,
                          });
                        }}
                        title="Bookmark strategy"
                        style={{ padding: "3px 6px" }}
                      >
                        <Bookmark size={12} />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Panel>

      <div className="grid-2col">
        <Panel
          title={`Side-by-Side Comparison: ${selectedAlternative.alternative_id} vs ${compareAlt.alternative_id}`}
          subtitle="Direct numerical verification without losing original recommendation context"
          accent="cyan"
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>{selectedAlternative.alternative_id}</th>
                  <th>{compareAlt.alternative_id}</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Policy Rank / Status</td>
                  <td className={selectedAlternative.eligible ? "text-good" : "text-bad"}>
                    #{selectedAlternative.rank} ·{" "}
                    {selectedAlternative.eligible ? "Eligible" : "Rejected"}
                  </td>
                  <td className={compareAlt.eligible ? "text-good" : "text-bad"}>
                    #{compareAlt.rank} · {compareAlt.eligible ? "Eligible" : "Rejected"}
                  </td>
                </tr>
                <tr>
                  <td>Mean Position (±SE)</td>
                  <td>
                    P{fmtNumber(selectedAlternative.outcomes.position.mean)} (±
                    {fmtNumber(selectedAlternative.outcomes.position.standard_error, 3)})
                  </td>
                  <td>
                    P{fmtNumber(compareAlt.outcomes.position.mean)} (±
                    {fmtNumber(compareAlt.outcomes.position.standard_error, 3)})
                  </td>
                </tr>
                <tr>
                  <td>Empirical P05 / P50 / P95</td>
                  <td>
                    {fmtNumber(selectedAlternative.outcomes.position.p05, 1)} /{" "}
                    {fmtNumber(selectedAlternative.outcomes.position.p50, 1)} /{" "}
                    {fmtNumber(selectedAlternative.outcomes.position.p95, 1)}
                  </td>
                  <td>
                    {fmtNumber(compareAlt.outcomes.position.p05, 1)} /{" "}
                    {fmtNumber(compareAlt.outcomes.position.p50, 1)} /{" "}
                    {fmtNumber(compareAlt.outcomes.position.p95, 1)}
                  </td>
                </tr>
                <tr>
                  <td>Risk-Adjusted Gain</td>
                  <td>{fmtSigned(selectedAlternative.risk_adjusted_gain)}</td>
                  <td>{fmtSigned(compareAlt.risk_adjusted_gain)}</td>
                </tr>
                <tr>
                  <td>Win / Podium / Finish</td>
                  <td>
                    {fmtPercent(selectedAlternative.outcomes.win_probability, 0)} /{" "}
                    {fmtPercent(selectedAlternative.outcomes.podium_probability, 0)} /{" "}
                    {fmtPercent(selectedAlternative.outcomes.finish_probability, 0)}
                  </td>
                  <td>
                    {fmtPercent(compareAlt.outcomes.win_probability, 0)} /{" "}
                    {fmtPercent(compareAlt.outcomes.podium_probability, 0)} /{" "}
                    {fmtPercent(compareAlt.outcomes.finish_probability, 0)}
                  </td>
                </tr>
                <tr>
                  <td>Paired Mean Clock Gain</td>
                  <td>
                    {selectedAlternative.time_attribution
                      ? `${fmtSigned(selectedAlternative.time_attribution.mean_time_gain_seconds, 3)} s`
                      : "Baseline"}
                  </td>
                  <td>
                    {compareAlt.time_attribution
                      ? `${fmtSigned(compareAlt.time_attribution.mean_time_gain_seconds, 3)} s`
                      : "Baseline"}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          <div style={{ marginTop: 12 }}>
            <PitTimelineChart
              alternatives={[selectedAlternative, compareAlt].filter(
                (v, i, arr) => arr.findIndex((x) => x.alternative_id === v.alternative_id) === i,
              )}
              driver={focusedDriver}
              scheduledLaps={frame.observations.scheduled_laps}
              referenceId={e.recommended_alternative_id}
              robustId={s?.robust_recommendation_id ?? null}
              selectedId={selectedAlternative.alternative_id}
            />
          </div>
        </Panel>

        <Panel
          title={`Acceptance & Rejection Evidence: ${selectedAlternative.alternative_id}`}
          subtitle="Exact Phase 8 eligibility policy thresholds and paired completed-distance clock accounting"
          actions={
            <StatusPill variant={selectedAlternative.eligible ? "green" : "danger"}>
              {selectedAlternative.eligible ? "ACCEPTED" : "REJECTED"}
            </StatusPill>
          }
          accent="red"
        >
          {selectedAlternative.policy_gates.length > 0 ? (
            <div className="metric-grid-2" style={{ marginBottom: 12 }}>
              {selectedAlternative.policy_gates.map((g) => (
                <GateCard key={g.code} gate={g} />
              ))}
            </div>
          ) : (
            <p className="text-muted" style={{ marginBottom: 12 }}>
              Baseline reference strategy; always eligible with zero alternative gates.
            </p>
          )}

          {selectedAlternative.time_attribution ? (
            <>
              <div className="metric-grid-3" style={{ marginBottom: 10 }}>
                <MetricTile
                  label="Comparable Pairs"
                  value={`${selectedAlternative.time_attribution.comparable_trial_indices.length}/${selectedAlternative.time_attribution.trial_count}`}
                />
                <MetricTile
                  label="Excluded (DNF / Dist)"
                  value={`${selectedAlternative.time_attribution.excluded_nonfinish_count} / ${selectedAlternative.time_attribution.excluded_distance_count}`}
                />
                <MetricTile
                  label="Mean Clock Gain"
                  value={`${fmtSigned(selectedAlternative.time_attribution.mean_time_gain_seconds, 3)} s`}
                  tone={
                    (selectedAlternative.time_attribution.mean_time_gain_seconds ?? 0) >= 0
                      ? "good"
                      : "bad"
                  }
                />
              </div>
              <ClockAttributionChart
                factors={selectedAlternative.time_attribution.mean_factor_gains}
                showZeroFactors={settings.showZeroClockFactors}
                height={200}
              />
              <p className="text-muted" style={{ fontSize: "11px", marginTop: 6 }}>
                Accounting direction: baseline duration − alternative duration (positive = faster).
                Completed-distance accounting only; not proof of causation.
              </p>
            </>
          ) : (
            <p className="text-muted">
              Baseline reference strategy; select any alternative candidate to view paired clock
              accounting.
            </p>
          )}
        </Panel>
      </div>
    </motion.div>
  );
}
