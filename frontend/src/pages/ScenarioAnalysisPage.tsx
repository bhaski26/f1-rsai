import { motion } from "framer-motion";
import { useState } from "react";
import { useStrategy } from "../app/StrategyContext";
import { RobustnessProfileChart } from "../charts/RobustnessProfileChart";
import { SensitivityMatrixChart } from "../charts/SensitivityMatrixChart";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { EmptyStateBox, ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useSettingsStore } from "../stores/useSettingsStore";
import { fmtNumber, fmtPercent, fmtPretty, fmtSigned } from "../utils/format";

export function ScenarioAnalysisPage() {
  const { frame, frameLoading, frameError, refetchFrame, selectAlternative } = useStrategy();
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);
  const [kindFilter, setKindFilter] = useState<"all" | "scenarios" | "policies">("all");
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(null);

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load scenario analysis"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if ((frameLoading && !frame) || !frame) {
    return <WorkstationSkeleton />;
  }

  const s = frame.record.report.sensitivity;

  if (!s) {
    return (
      <div className="stack">
        <div className="page-header">
          <div>
            <h1 className="page-title">Scenario &amp; Policy Sensitivity Analysis</h1>
            <p className="page-desc">
              Precomputed stress-case and risk-policy sensitivity evaluations from the F1-RSAI
              backend.
            </p>
          </div>
        </div>
        <EmptyStateBox
          title="Sensitivity analysis was not evaluated for this decision"
          detail="Only verified backend stress-case evaluations are displayed. No client-side simulation approximations are synthesized."
        />
      </div>
    );
  }

  const allCases = [
    ...s.scenarios.map((c) => ({ ...c, kind: "scenario" as const })),
    ...s.policies.map((c) => ({ ...c, kind: "policy" as const })),
  ];

  const visibleCases = allCases.filter((c) => {
    if (kindFilter === "scenarios") return c.kind === "scenario";
    if (kindFilter === "policies") return c.kind === "policy";
    return true;
  });

  const inspectedCase =
    allCases.find((c) => c.case_id === selectedCaseId) ?? visibleCases[0] ?? allCases[0];

  const aligned = s.reference_recommendation_id === s.robust_recommendation_id;
  const flipCount = allCases.filter(
    (c) => c.recommendation_id !== s.reference_recommendation_id,
  ).length;

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Scenario &amp; Policy Sensitivity Analysis</h1>
          <p className="page-desc">
            Evaluated stress scenarios and policy what-if rescorings for car {frame.driver_id}.
            Unweighted stress-case counts are explicitly distinguished from simulated frequencies.
          </p>
        </div>
        <div className="filter-bar">
          <div className="tab-group" role="tablist" aria-label="Filter stress cases">
            {(["all", "scenarios", "policies"] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                role="tab"
                aria-selected={kindFilter === tab}
                className={`tab-pill ${kindFilter === tab ? "active" : ""}`}
                onClick={() => setKindFilter(tab)}
              >
                {tab.toUpperCase()}
              </button>
            ))}
          </div>
          <StatusPill variant={aligned ? "green" : "amber"}>
            {aligned ? "REF = ROBUST" : "DIVERGENCE DETECTED"}
          </StatusPill>
        </div>
      </div>

      <div className="metric-grid-4">
        <MetricTile
          label="Reference Recommendation"
          value={s.reference_recommendation_id}
          sub="Reference scenario pick"
        />
        <MetricTile
          label="Robust Recommendation"
          value={s.robust_recommendation_id}
          sub={`Across ${s.scenarios.length} unweighted scenarios`}
          tone="purple"
        />
        <MetricTile
          label="Recommendation Flips"
          value={`${flipCount} / ${allCases.length}`}
          sub="Across scenario + policy cases"
          tone={flipCount > 0 ? "warn" : "good"}
        />
        <MetricTile
          label="Evaluated Cases"
          value={`${s.scenarios.length} Scen · ${s.policies.length} Pol`}
          sub="Precomputed backend cases only"
        />
      </div>

      <div className="grid-2col">
        <Panel
          title="Stress & Policy Impact on Reference Call"
          subtitle="Click any bar to inspect parameter shifts and recommendation flips"
          accent="red"
        >
          <SensitivityMatrixChart
            scenarios={s.scenarios}
            policies={s.policies}
            referenceRecommendationId={s.reference_recommendation_id}
            height={250}
            onSelectCase={setSelectedCaseId}
          />
        </Panel>

        <Panel
          title="Robustness Profile (Unweighted Stress-Case Counts)"
          subtitle="Ranked-first fractions are unweighted case counts, not forecast probabilities"
          accent="purple"
        >
          <RobustnessProfileChart
            ranking={s.robust_ranking}
            robustId={s.robust_recommendation_id}
            height={250}
            onSelect={selectAlternative}
          />
        </Panel>
      </div>

      <div className="grid-asym">
        <Panel
          title="Scenario & Policy Eligibility Heatmap Matrix"
          subtitle="Click a case row to inspect exact parameter perturbations"
          actions={<StatusPill>{visibleCases.length} CASES</StatusPill>}
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Type</th>
                  <th>Case ID</th>
                  <th>Recommended</th>
                  <th>Decision Shift</th>
                  <th>Ref Eligible</th>
                  <th>Ref Pos Gain</th>
                  <th>Ref Risk-Adj</th>
                  <th>Ref Finish</th>
                </tr>
              </thead>
              <tbody>
                {visibleCases.map((c) => {
                  const flipped = c.recommendation_id !== s.reference_recommendation_id;
                  const isSel = inspectedCase?.case_id === c.case_id;
                  return (
                    <tr
                      key={`${c.kind}-${c.case_id}`}
                      className={`clickable ${isSel ? "row-selected" : ""}`}
                      onClick={() => setSelectedCaseId(c.case_id)}
                    >
                      <td>
                        <StatusPill variant={c.kind === "policy" ? "purple" : "cyan"}>
                          {c.kind === "policy" ? "POLICY" : "SCENARIO"}
                        </StatusPill>
                      </td>
                      <td>
                        <strong>{c.case_id}</strong>
                      </td>
                      <td>{c.recommendation_id}</td>
                      <td>
                        <span className={`heat-cell ${flipped ? "heat-flip" : "heat-pass"}`}>
                          {flipped ? "FLIP" : "HOLD"}
                        </span>
                      </td>
                      <td>
                        <span
                          className={`heat-cell ${c.reference_eligible ? "heat-pass" : "heat-fail"}`}
                        >
                          {c.reference_eligible ? "PASS" : "FAIL"}
                        </span>
                      </td>
                      <td>{fmtSigned(c.reference_position_gain)}</td>
                      <td>{fmtSigned(c.reference_risk_adjusted_gain)}</td>
                      <td>{fmtPercent(c.reference_finish_probability, 0)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel
          title={`Selected Case Perturbations: ${inspectedCase?.case_id ?? "—"}`}
          subtitle="Exact configuration deltas applied in this precomputed evaluation"
          accent="cyan"
        >
          {inspectedCase && (
            <div className="stack">
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-key">Case Category</span>
                  <span className="kv-val">{inspectedCase.kind.toUpperCase()}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Case Recommendation</span>
                  <span className="kv-val">{inspectedCase.recommendation_id}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Evidence Fingerprint</span>
                  <span className="kv-val">{inspectedCase.evidence_fingerprint.slice(0, 18)}…</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Monte Carlo Fingerprint</span>
                  <span className="kv-val">
                    {inspectedCase.monte_carlo_fingerprint.slice(0, 18)}…
                  </span>
                </div>
              </div>

              <div>
                <div
                  className="text-muted"
                  style={{ fontSize: "10px", fontWeight: 800, textTransform: "uppercase", marginBottom: 6 }}
                >
                  Parameter Shifts (Reference → Stress Case)
                </div>
                {inspectedCase.changes.length > 0 ? (
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Parameter</th>
                          <th>Reference</th>
                          <th>Case</th>
                        </tr>
                      </thead>
                      <tbody>
                        {inspectedCase.changes.map((ch) => (
                          <tr key={ch.parameter}>
                            <td>{fmtPretty(ch.parameter)}</td>
                            <td>{ch.reference}</td>
                            <td className="text-warn">{ch.case}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="text-muted">Unperturbed reference baseline configuration.</p>
                )}
              </div>
            </div>
          )}
        </Panel>
      </div>

      <Panel
        title="Worst-Case Robust Ranking Table"
        subtitle="Minimax robustness metrics across all supplied future-event stress scenarios"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Alternative</th>
                <th>Eligible Cases</th>
                <th>Ranked #1</th>
                <th>Worst Pos Gain</th>
                <th>Best Pos Gain</th>
                <th>Worst Risk-Adj</th>
                <th>Min Finish</th>
                <th>Max Det.</th>
                <th>Max Elig. Regret</th>
              </tr>
            </thead>
            <tbody>
              {s.robust_ranking.map((r) => (
                <tr
                  key={r.alternative_id}
                  className={`clickable ${r.alternative_id === s.robust_recommendation_id ? "row-selected" : ""}`}
                  onClick={() => selectAlternative(r.alternative_id)}
                >
                  <td>
                    <strong>{r.alternative_id}</strong>
                    {r.alternative_id === s.robust_recommendation_id && (
                      <span style={{ marginLeft: 5 }}>
                        <StatusPill variant="purple">ROBUST</StatusPill>
                      </span>
                    )}
                  </td>
                  <td>
                    {r.eligible_scenario_count}/{r.scenario_count}
                  </td>
                  <td>
                    {r.winning_scenario_count}/{r.scenario_count}
                  </td>
                  <td>{fmtSigned(r.minimum_expected_position_gain)}</td>
                  <td>{fmtSigned(r.maximum_expected_position_gain)}</td>
                  <td>{fmtSigned(r.minimum_risk_adjusted_gain)}</td>
                  <td>{fmtPercent(r.minimum_finish_probability, 0)}</td>
                  <td>{fmtPercent(r.maximum_deterioration_probability, 0)}</td>
                  <td>{fmtNumber(r.maximum_eligible_regret)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </motion.div>
  );
}
