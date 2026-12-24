import { CompoundBadge } from "../../components/CompoundBadge";
import { Panel } from "../../components/Panel";
import { StatusPill } from "../../components/StatusPill";
import type { DashboardFrame } from "../../types/dashboard";
import { fmtNumber, fmtPercent, fmtSigned } from "../../utils/format";

interface StrategyComparisonCardProps {
  frame: DashboardFrame;
  onInspect: (alternativeId: string) => void;
}

export function StrategyComparisonCard({ frame, onInspect }: StrategyComparisonCardProps) {
  const e = frame.record.report.explanation;
  const s = frame.record.report.sensitivity;

  const refAlt = e.alternatives.find((a) => a.alternative_id === e.recommended_alternative_id);
  const robId = s?.robust_recommendation_id ?? null;
  const robAlt = robId ? e.alternatives.find((a) => a.alternative_id === robId) : undefined;
  const refRob = s?.robust_ranking.find((r) => r.alternative_id === e.recommended_alternative_id);
  const robRob = robId ? s?.robust_ranking.find((r) => r.alternative_id === robId) : undefined;

  const aligned = s ? s.reference_recommendation_id === s.robust_recommendation_id : null;

  return (
    <div className="grid-2col">
      <Panel
        title="Reference Strategy Call"
        subtitle={`Simulated under reference scenario (${e.trial_count} paired trials)`}
        actions={<StatusPill variant="red">REFERENCE</StatusPill>}
        accent="red"
      >
        {refAlt && (
          <>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                flexWrap: "wrap",
                marginBottom: 10,
              }}
            >
              <strong className="mono" style={{ fontSize: "19px" }}>
                {refAlt.alternative_id}
              </strong>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {refAlt.initial_remaining_plan.length > 0 ? (
                  refAlt.initial_remaining_plan.map((st) => (
                    <span key={st.pit_lap} className="pill">
                      L{st.pit_lap} <CompoundBadge compound={st.compound} />
                    </span>
                  ))
                ) : (
                  <StatusPill>STAY OUT</StatusPill>
                )}
              </div>
            </div>
            <div className="kv-list">
              <div className="kv-row">
                <span className="kv-key">Mean / Empirical P05–P95</span>
                <span className="kv-val">
                  P{fmtNumber(refAlt.outcomes.position.mean)} (P
                  {fmtNumber(refAlt.outcomes.position.p05, 1)}–P
                  {fmtNumber(refAlt.outcomes.position.p95, 1)})
                </span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Risk-Adjusted Gain</span>
                <span className="kv-val text-good">
                  {fmtSigned(refAlt.risk_adjusted_gain)}
                </span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Win / Podium / Finish</span>
                <span className="kv-val">
                  {fmtPercent(refAlt.outcomes.win_probability, 0)} /{" "}
                  {fmtPercent(refAlt.outcomes.podium_probability, 0)} /{" "}
                  {fmtPercent(refAlt.outcomes.finish_probability, 0)}
                </span>
              </div>
              {refRob && (
                <div className="kv-row">
                  <span className="kv-key">Stress Cases Eligible / #1</span>
                  <span className="kv-val">
                    {refRob.eligible_scenario_count}/{refRob.scenario_count} ·{" "}
                    {refRob.winning_scenario_count}/{refRob.scenario_count}
                  </span>
                </div>
              )}
            </div>
            <div style={{ marginTop: 8 }}>
              <button type="button" onClick={() => onInspect(refAlt.alternative_id)}>
                Inspect Reference Evidence
              </button>
            </div>
          </>
        )}
      </Panel>

      <Panel
        title="Robust Strategy Call"
        subtitle={
          s
            ? `Worst-case ranking across ${s.scenarios.length} unweighted stress scenarios`
            : "Sensitivity was not evaluated for this decision"
        }
        actions={
          aligned === null ? (
            <StatusPill>Not Evaluated</StatusPill>
          ) : (
            <StatusPill variant={aligned ? "green" : "amber"}>
              {aligned ? "Aligned" : "DIVERGENCE"}
            </StatusPill>
          )
        }
      >
        {robAlt && robRob ? (
          <>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                flexWrap: "wrap",
                marginBottom: 10,
              }}
            >
              <strong className="mono text-purple" style={{ fontSize: "19px" }}>
                {robAlt.alternative_id}
              </strong>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {robAlt.initial_remaining_plan.length > 0 ? (
                  robAlt.initial_remaining_plan.map((st) => (
                    <span key={st.pit_lap} className="pill">
                      L{st.pit_lap} <CompoundBadge compound={st.compound} />
                    </span>
                  ))
                ) : (
                  <StatusPill>STAY OUT</StatusPill>
                )}
              </div>
            </div>
            <div className="kv-list">
              <div className="kv-row">
                <span className="kv-key">Eligible / Ranked #1 Cases</span>
                <span className="kv-val">
                  {robRob.eligible_scenario_count}/{robRob.scenario_count} ·{" "}
                  {robRob.winning_scenario_count}/{robRob.scenario_count}
                </span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Worst Risk-Adjusted Gain</span>
                <span className="kv-val">{fmtSigned(robRob.minimum_risk_adjusted_gain)}</span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Min Finish / Max Deterioration</span>
                <span className="kv-val">
                  {fmtPercent(robRob.minimum_finish_probability, 0)} /{" "}
                  {fmtPercent(robRob.maximum_deterioration_probability, 0)}
                </span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Max Eligible Regret</span>
                <span className="kv-val">{fmtNumber(robRob.maximum_eligible_regret)}</span>
              </div>
            </div>
            <div style={{ marginTop: 8 }}>
              <button type="button" onClick={() => onInspect(robAlt.alternative_id)}>
                Inspect Robust Evidence
              </button>
            </div>
          </>
        ) : (
          <p className="text-muted">
            Attach scenario sensitivity evaluations to compare reference vs. worst-case robust
            selections.
          </p>
        )}
      </Panel>
    </div>
  );
}
