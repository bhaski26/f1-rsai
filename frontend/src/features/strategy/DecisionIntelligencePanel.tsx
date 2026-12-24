import { AlertTriangle, CheckCircle2, CloudRain, ShieldAlert, ShieldCheck } from "lucide-react";
import { Disclosure } from "../../components/Disclosure";
import { GateCard } from "../../components/GateCard";
import { MetricTile } from "../../components/MetricTile";
import { Panel } from "../../components/Panel";
import { StatusPill } from "../../components/StatusPill";
import { useSettingsStore } from "../../stores/useSettingsStore";
import type { DashboardFrame, ExplainedAlternative } from "../../types/dashboard";
import {
  fmtBool,
  fmtNumber,
  fmtPercent,
  fmtPretty,
  fmtSigned,
  fmtTrackCondition,
} from "../../utils/format";

interface DecisionIntelligencePanelProps {
  frame: DashboardFrame;
  inspected: ExplainedAlternative;
}

export function DecisionIntelligencePanel({
  frame,
  inspected,
}: DecisionIntelligencePanelProps) {
  const density = useSettingsStore((s) => s.settings.density);
  const expandDetailsByDefault = density === "workstation";

  const report = frame.record.report;
  const e = report.explanation;
  const s = report.sensitivity;
  const c = frame.observations.conditions;
  const isRecommended = inspected.alternative_id === e.recommended_alternative_id;
  const aligned = s ? s.reference_recommendation_id === s.robust_recommendation_id : null;

  const passedGates = inspected.policy_gates.filter((g) => g.passed).length;
  const totalGates = inspected.policy_gates.length;

  return (
    <div className="stack">
      <Panel
        title="Decision Summary"
        subtitle={
          isRecommended
            ? fmtPretty(e.selection_reason)
            : `Inspecting rank #${inspected.rank} candidate (${inspected.eligible ? "eligible" : "rejected"})`
        }
        actions={
          <StatusPill variant={inspected.eligible ? "green" : "danger"}>
            {inspected.eligible ? "Eligible" : "Rejected"}
          </StatusPill>
        }
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            marginBottom: 14,
            flexWrap: "wrap",
          }}
        >
          <div>
            <div className="text-muted" style={{ fontSize: "12px" }}>
              {isRecommended ? "Recommended Strategy" : "Inspected Strategy"}
            </div>
            <div className="mono" style={{ fontSize: "18px", fontWeight: 700, marginTop: 2 }}>
              {inspected.alternative_id}
            </div>
          </div>
          {aligned !== null && (
            <StatusPill variant={aligned ? "green" : "amber"}>
              {aligned ? (
                <>
                  <CheckCircle2 size={12} /> Robust Aligned
                </>
              ) : (
                <>
                  <AlertTriangle size={12} /> Stress Divergence
                </>
              )}
            </StatusPill>
          )}
        </div>

        <div className="metric-grid-2">
          <MetricTile
            label="Expected Position Gain"
            value={
              inspected.paired_positions
                ? fmtSigned(inspected.paired_positions.position_gain.mean)
                : "Baseline"
            }
            sub="vs baseline (paired)"
            tone={
              inspected.paired_positions
                ? inspected.paired_positions.position_gain.mean > 0
                  ? "good"
                  : inspected.paired_positions.position_gain.mean < 0
                    ? "bad"
                    : "default"
                : "default"
            }
          />
          <MetricTile
            label="Risk-Adjusted Gain"
            value={fmtSigned(inspected.risk_adjusted_gain)}
            sub={`Penalty λ=${fmtNumber(e.deterioration_penalty, 1)}`}
            tone={
              inspected.risk_adjusted_gain > 0
                ? "good"
                : inspected.risk_adjusted_gain < 0
                  ? "bad"
                  : "default"
            }
          />
          <MetricTile
            label="Finish / Podium"
            value={`${fmtPercent(inspected.outcomes.finish_probability, 0)} / ${fmtPercent(inspected.outcomes.podium_probability, 0)}`}
            sub={`Win: ${fmtPercent(inspected.outcomes.win_probability)}`}
          />
          <MetricTile
            label="Deterioration"
            value={
              inspected.paired_positions
                ? fmtPercent(inspected.paired_positions.deterioration_probability)
                : "Baseline"
            }
            sub={`${e.trial_count} paired trials`}
          />
        </div>
      </Panel>

      <Panel
        title={
          <>
            <CloudRain size={15} /> Track Conditions
          </>
        }
        actions={
          <StatusPill
            variant={
              c.condition === "green"
                ? "green"
                : c.condition === "red"
                  ? "danger"
                  : "amber"
            }
          >
            {fmtTrackCondition(c.condition)}
          </StatusPill>
        }
      >
        <div className="kv-list">
          <div className="kv-row">
            <span className="kv-key">Track Surface</span>
            <span className="kv-val">
              {fmtPretty(c.surface).toUpperCase()} ({c.surface_status})
            </span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Rainfall</span>
            <span className="kv-val">
              {fmtBool(c.rainfall, "ACTIVE", "NONE")} ({c.rainfall_status})
            </span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Pit Lane</span>
            <span className="kv-val">
              {fmtBool(c.pit_lane_closed, "CLOSED", "OPEN")} ({c.pit_lane_status})
            </span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Track Temperature</span>
            <span className="kv-val">
              {c.track_temperature_celsius !== null
                ? `${fmtNumber(c.track_temperature_celsius, 1)} °C`
                : "Unavailable"}{" "}
              ({c.track_temperature_status})
            </span>
          </div>
        </div>
      </Panel>

      <Disclosure
        title={
          <>
            <ShieldCheck size={15} /> Eligibility Policy Gates
          </>
        }
        summary={
          totalGates > 0
            ? `${passedGates} of ${totalGates} threshold gates passed`
            : "Baseline reference strategy"
        }
        badge={
          totalGates > 0 ? (
            <StatusPill variant={passedGates === totalGates ? "green" : "danger"}>
              {passedGates}/{totalGates}
            </StatusPill>
          ) : undefined
        }
        defaultOpen={expandDetailsByDefault}
      >
        {totalGates > 0 ? (
          <div className="stack" style={{ gap: 8 }}>
            {inspected.policy_gates.map((g) => (
              <GateCard key={g.code} gate={g} />
            ))}
          </div>
        ) : (
          <p className="text-muted" style={{ fontSize: "12.5px" }}>
            Baseline reference strategy; eligibility gates apply to non-baseline alternatives.
          </p>
        )}
      </Disclosure>

      <Disclosure
        title={
          <>
            <ShieldAlert size={15} /> Model Assumptions &amp; Limitations
          </>
        }
        summary={`${e.assumptions.length} explicit simulation assumptions`}
        badge={<StatusPill variant="amber">Uncalibrated</StatusPill>}
        defaultOpen={expandDetailsByDefault}
      >
        <ul
          style={{
            margin: 0,
            paddingLeft: 18,
            fontSize: "12.5px",
            color: "var(--text-secondary)",
            lineHeight: 1.55,
          }}
        >
          {e.assumptions.map((a) => (
            <li key={a} style={{ marginBottom: 6 }}>
              {fmtPretty(a)}
            </li>
          ))}
        </ul>
      </Disclosure>
    </div>
  );
}
