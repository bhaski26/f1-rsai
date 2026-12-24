export type ObservationStatus =
  | "missing"
  | "current"
  | "stale"
  | "conflict"
  | "unusable"
  | "unknown";

export type TelemetrySourceMode =
  | "synthetic"
  | "historical_replay"
  | "received";

export type TelemetrySurface = "dry" | "damp" | "wet" | "unknown";

export type TelemetryTrackCondition =
  | "green"
  | "yellow"
  | "safety_car"
  | "virtual_safety_car"
  | "red"
  | "unknown";

export type TyreCompound =
  | "soft"
  | "medium"
  | "hard"
  | "intermediate"
  | "wet"
  | "unknown";

export type GateOperator = "ge" | "le" | "gt";

export type SelectionReason =
  | "baseline_only"
  | "no_eligible_alternative"
  | "highest_eligible_risk_adjusted_gain";

export type InferenceStatus =
  | "predicted"
  | "model_unavailable"
  | "timing_unavailable"
  | "tyre_unavailable"
  | "unsupported_age_or_compound"
  | "dry_green_not_established"
  | "driver_retired"
  | "retirement_unusable";

export interface RaceIdentity {
  season: number;
  round_number: number;
}

export interface SessionIdentity {
  race: RaceIdentity;
  session_type: string;
}

export interface DashboardDecisionPoint {
  sequence: number;
  cutoff_ms: number;
  report_fingerprint: string;
  reference_recommendation_id: string;
  robust_recommendation_id: string | null;
}

export interface DashboardDriverIndex {
  driver_id: string;
  history_fingerprint: string;
  decisions: DashboardDecisionPoint[];
}

export interface DashboardCatalog {
  schema_version: "1.0.0";
  deployment_authorized: false;
  session: SessionIdentity;
  circuit_id: string;
  dataset_fingerprint: string;
  latest_view_cutoff_ms: number;
  latest_view_fingerprint: string;
  drivers: DashboardDriverIndex[];
}

export interface DashboardDriverRow {
  driver_id: string;
  timing_status: ObservationStatus;
  completed_laps: number | null;
  position: number | null;
  last_lap_time_seconds: number | null;
  gap_to_leader_seconds: number | null;
  laps_down: number | null;
  in_pit_lane: boolean | null;
  tyre_status: ObservationStatus;
  compound: TyreCompound | null;
  tyre_age_laps: number | null;
  tyre_set_id: string | null;
  retirement_status: ObservationStatus;
  retired: boolean | null;
}

export interface DashboardConditions {
  surface_status: ObservationStatus;
  surface: TelemetrySurface | null;
  rainfall_status: ObservationStatus;
  rainfall: boolean | null;
  track_temperature_status: ObservationStatus;
  track_temperature_celsius: number | null;
  control_status: ObservationStatus;
  condition: TelemetryTrackCondition | null;
  pit_lane_status: ObservationStatus;
  pit_lane_closed: boolean | null;
}

export interface DashboardObservations {
  cutoff_ms: number;
  scheduled_laps: number;
  view_fingerprint: string;
  drivers: DashboardDriverRow[];
  conditions: DashboardConditions;
  evidence_source_modes: TelemetrySourceMode[];
}

export interface EmpiricalSummary {
  sample_count: number;
  mean: number;
  p05: number;
  p50: number;
  p95: number;
  standard_error: number | null;
}

export interface ExplainedPitStop {
  pit_lap: number;
  tyre_set_id: string;
  compound: TyreCompound;
}

export interface AlternativeOutcomeEvidence {
  position: EmpiricalSummary;
  finish_probability: number;
  classified_probability: number;
  win_probability: number;
  podium_probability: number;
  first_future_stop_lap: EmpiricalSummary | null;
  no_future_stop_count: number;
}

export interface PolicyGateEvidence {
  code: string;
  actual: number;
  operator: GateOperator;
  threshold: number;
  passed: boolean;
}

export interface PairedPositionEvidence {
  position_gain: EmpiricalSummary;
  improved_count: number;
  unchanged_count: number;
  deteriorated_count: number;
  improvement_probability: number;
  unchanged_probability: number;
  deterioration_probability: number;
}

export interface FactorGain {
  factor: string;
  seconds: number;
}

export interface PairedTimeAttribution {
  trial_count: number;
  comparable_trial_indices: number[];
  excluded_nonfinish_count: number;
  excluded_distance_count: number;
  mean_time_gain_seconds: number | null;
  mean_factor_gains: FactorGain[];
  scope: string;
  causal_attribution: false;
}

export interface ExplainedAlternative {
  alternative_id: string;
  rank: number;
  eligible: boolean;
  initial_remaining_plan: ExplainedPitStop[];
  outcomes: AlternativeOutcomeEvidence;
  risk_adjusted_gain: number;
  policy_gates: PolicyGateEvidence[];
  paired_positions: PairedPositionEvidence | null;
  time_attribution: PairedTimeAttribution | null;
}

export interface ObservationReference {
  source: string;
  record_id: string;
  fingerprint: string;
  source_mode: TelemetrySourceMode;
  quality_flag: string;
  event_time_ms: number;
  available_time_ms: number;
}

export interface ObservedValue<T> {
  status: ObservationStatus;
  value: T | null;
  evidence: ObservationReference[];
}

export interface ObservedWeather {
  air_temperature_celsius: ObservedValue<number>;
  track_temperature_celsius: ObservedValue<number>;
  humidity_percent: ObservedValue<number>;
  pressure_hpa: ObservedValue<number>;
  wind_speed_mps: ObservedValue<number>;
  rainfall: ObservedValue<boolean>;
  surface: ObservedValue<TelemetrySurface>;
}

export interface LiveLapSample {
  completed_lap: number;
  lap_time_seconds: number;
  evidence: ObservationReference[];
}

export interface LiveDriverFeatures {
  driver_id: string;
  reported_laps: LiveLapSample[];
  inference_status: InferenceStatus;
  next_lap_degradation_change_seconds: number | null;
}

export interface LiveFeatureSnapshot {
  schema_version: "1.0.0";
  circuit_id: string;
  pace_window_laps: number;
  inference_fingerprint: string | null;
  drivers: LiveDriverFeatures[];
  observed: {
    cutoff_ms: number;
    view_fingerprint: string;
    weather: ObservedWeather;
    configuration: {
      session: SessionIdentity;
      scheduled_laps: number;
      driver_ids: string[];
    };
  };
  deployment_authorized: false;
}

export interface StrategyExplanation {
  schema_version: "1.0.0";
  features: LiveFeatureSnapshot;
  driver_id: string;
  decision_fingerprint: string;
  checkpoint_fingerprint: string;
  monte_carlo_fingerprint: string;
  engine_fingerprint: string;
  model_fingerprint: string;
  policy_fingerprint: string;
  deterioration_penalty: number;
  assumption_source: string;
  assumptions: string[];
  candidate_search_truncated: boolean;
  rejected_candidate_count: number;
  trial_count: number;
  recommended_alternative_id: string;
  selection_reason: SelectionReason;
  alternatives: ExplainedAlternative[];
  historically_calibrated: false;
  deployment_authorized: false;
}

export interface ParameterChange {
  parameter: string;
  reference: number;
  case: number;
}

export interface CaseReport {
  case_id: string;
  evidence_fingerprint: string;
  monte_carlo_fingerprint: string;
  changes: ParameterChange[];
  recommendation_id: string;
  reference_eligible: boolean;
  reference_position_gain: number;
  reference_risk_adjusted_gain: number;
  reference_finish_probability: number;
}

export interface RobustScoreReport {
  alternative_id: string;
  scenario_count: number;
  eligible_scenario_count: number;
  winning_scenario_count: number;
  minimum_expected_position_gain: number;
  maximum_expected_position_gain: number;
  minimum_risk_adjusted_gain: number;
  minimum_finish_probability: number;
  maximum_deterioration_probability: number;
  maximum_eligible_regret: number | null;
}

export interface SensitivityReportSummary {
  sensitivity_fingerprint: string;
  decision_fingerprint: string;
  reference_recommendation_id: string;
  robust_recommendation_id: string;
  scenarios: CaseReport[];
  policies: CaseReport[];
  robust_ranking: RobustScoreReport[];
}

export interface StrategyReport {
  schema_version: "1.0.0";
  explanation: StrategyExplanation;
  sensitivity: SensitivityReportSummary | null;
  deployment_authorized: false;
}

export interface StrategyHistoryRecord {
  sequence: number;
  previous_record_fingerprint: string | null;
  report: StrategyReport;
  report_fingerprint: string;
  markdown_sha256: string;
}

export interface DashboardFrame {
  schema_version: "1.0.0";
  deployment_authorized: false;
  dataset_fingerprint: string;
  session: SessionIdentity;
  circuit_id: string;
  driver_id: string;
  requested_cutoff_ms: number;
  latest_view_cutoff_ms: number;
  decision_cutoff_ms: number;
  decision_age_ms: number;
  history_fingerprint: string;
  record_fingerprint: string;
  history_record_count: number;
  record: StrategyHistoryRecord;
  observations: DashboardObservations;
}
