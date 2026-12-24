import type { DashboardFrame } from "../types/dashboard";

function escapeCsv(val: unknown): string {
  if (val === null || val === undefined) return "";
  const str = String(val);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replaceAll('"', '""')}"`;
  }
  return str;
}

export function buildCsv(headers: string[], rows: unknown[][]): string {
  const lines = [headers.map(escapeCsv).join(",")];
  for (const row of rows) {
    lines.push(row.map(escapeCsv).join(","));
  }
  return lines.join("\r\n");
}

export function downloadTextFile(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function exportStrategiesCsv(frame: DashboardFrame): string {
  const e = frame.record.report.explanation;
  const headers = [
    "driver_id",
    "decision_cutoff_ms",
    "evidence_sources",
    "rank",
    "alternative_id",
    "eligible",
    "mean_position",
    "p05_position",
    "p50_position",
    "p95_position",
    "position_std_error",
    "risk_adjusted_gain",
    "finish_probability",
    "classified_probability",
    "win_probability",
    "podium_probability",
    "trial_count",
    "export_notice",
  ];
  const sources = frame.observations.evidence_source_modes.join("|");
  const rows = e.alternatives.map((a) => [
    frame.driver_id,
    frame.decision_cutoff_ms,
    sources,
    a.rank,
    a.alternative_id,
    a.eligible,
    a.outcomes.position.mean,
    a.outcomes.position.p05,
    a.outcomes.position.p50,
    a.outcomes.position.p95,
    a.outcomes.position.standard_error,
    a.risk_adjusted_gain,
    a.outcomes.finish_probability,
    a.outcomes.classified_probability,
    a.outcomes.win_probability,
    a.outcomes.podium_probability,
    e.trial_count,
    "PRESENTATION_EXPORT_NOT_CANONICAL_ARTIFACT_UNCALIBRATED",
  ]);
  return buildCsv(headers, rows);
}

export function exportTimingCsv(frame: DashboardFrame): string {
  const o = frame.observations;
  const headers = [
    "cutoff_ms",
    "scheduled_laps",
    "driver_id",
    "position",
    "completed_laps",
    "last_lap_time_seconds",
    "gap_to_leader_seconds",
    "laps_down",
    "compound",
    "tyre_age_laps",
    "tyre_set_id",
    "timing_status",
    "tyre_status",
    "retired",
    "evidence_sources",
  ];
  const sources = o.evidence_source_modes.join("|");
  const rows = o.drivers.map((d) => [
    o.cutoff_ms,
    o.scheduled_laps,
    d.driver_id,
    d.position,
    d.completed_laps,
    d.last_lap_time_seconds,
    d.gap_to_leader_seconds,
    d.laps_down,
    d.compound,
    d.tyre_age_laps,
    d.tyre_set_id,
    d.timing_status,
    d.tyre_status,
    d.retired,
    sources,
  ]);
  return buildCsv(headers, rows);
}

export function exportSensitivityCsv(frame: DashboardFrame): string {
  const s = frame.record.report.sensitivity;
  const headers = [
    "case_type",
    "case_id",
    "recommended_alternative_id",
    "reference_eligible",
    "reference_position_gain",
    "reference_risk_adjusted_gain",
    "reference_finish_probability",
    "parameter_changes",
  ];
  if (!s) return buildCsv(headers, []);
  const mapRow = (type: string, c: (typeof s.scenarios)[number]) => [
    type,
    c.case_id,
    c.recommendation_id,
    c.reference_eligible,
    c.reference_position_gain,
    c.reference_risk_adjusted_gain,
    c.reference_finish_probability,
    c.changes.map((ch) => `${ch.parameter}:${ch.reference}->${ch.case}`).join("; "),
  ];
  const rows = [
    ...s.scenarios.map((c) => mapRow("scenario", c)),
    ...s.policies.map((c) => mapRow("policy", c)),
  ];
  return buildCsv(headers, rows);
}

export function exportDecisionJson(frame: DashboardFrame): string {
  return JSON.stringify(
    {
      export_kind: "f1_rsai_studio_presentation_export",
      canonical_research_artifact: false,
      deployment_authorized: false,
      historically_calibrated: false,
      exported_at: new Date().toISOString(),
      frame,
    },
    null,
    2,
  );
}

export function exportExplanationMarkdown(frame: DashboardFrame): string {
  const e = frame.record.report.explanation;
  const s = frame.record.report.sensitivity;
  const lines = [
    `# F1-RSAI Studio Research Strategy Summary`,
    ``,
    `> Presentation export only — not a canonical verified artifact. Research decision support only; historical calibration not established; deployment_authorized=false.`,
    ``,
    `- **Session:** ${frame.session.race.season} Round ${frame.session.race.round_number} (${frame.circuit_id})`,
    `- **Focus Car:** ${frame.driver_id}`,
    `- **Decision Cutoff:** ${frame.decision_cutoff_ms} ms (Sequence #${frame.record.sequence} of ${frame.history_record_count})`,
    `- **Evidence Sources:** ${frame.observations.evidence_source_modes.join(", ")}`,
    `- **Reference Recommendation:** \`${e.recommended_alternative_id}\` (${e.selection_reason})`,
    `- **Robust Recommendation:** \`${s ? s.robust_recommendation_id : "Not evaluated"}\``,
    `- **Paired Trials:** ${e.trial_count}`,
    `- **Record Fingerprint (SHA-256):** \`${frame.record_fingerprint}\``,
    `- **Telemetry View Fingerprint (SHA-256):** \`${frame.observations.view_fingerprint}\``,
    ``,
    `## Ranked Alternatives`,
    ``,
    `| Rank | Strategy | Eligible | Mean Pos | P05/P50/P95 | Risk-Adj Gain | Finish | Win |`,
    `|---:|---|---|---:|---|---:|---:|---:|`,
    ...e.alternatives.map(
      (a) =>
        `| ${a.rank} | ${a.alternative_id} | ${a.eligible ? "Yes" : "No"} | ${a.outcomes.position.mean.toFixed(2)} | ${a.outcomes.position.p05.toFixed(1)}/${a.outcomes.position.p50.toFixed(1)}/${a.outcomes.position.p95.toFixed(1)} | ${a.risk_adjusted_gain.toFixed(2)} | ${(a.outcomes.finish_probability * 100).toFixed(1)}% | ${(a.outcomes.win_probability * 100).toFixed(1)}% |`,
    ),
    ``,
    `## Declared Assumptions (${e.assumption_source})`,
    ...e.assumptions.map((a) => `- ${a.replaceAll("_", " ")}`),
  ];
  return lines.join("\n");
}
