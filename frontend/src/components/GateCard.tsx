import type { PolicyGateEvidence } from "../types/dashboard";
import { fmtNumber, fmtOperator, fmtTitle } from "../utils/format";

export function GateCard({ gate }: { gate: PolicyGateEvidence }) {
  return (
    <div className={`gate-card ${gate.passed ? "passed" : "failed"}`}>
      <div className="gate-card-head">
        <span className="gate-card-title">{fmtTitle(gate.code)}</span>
        <span className={gate.passed ? "text-good mono" : "text-bad mono"}>
          {gate.passed ? "PASS" : "FAIL"}
        </span>
      </div>
      <div className="gate-card-body">
        <strong>{fmtNumber(gate.actual, 3)}</strong> {fmtOperator(gate.operator)}{" "}
        {fmtNumber(gate.threshold, 3)}
      </div>
    </div>
  );
}
