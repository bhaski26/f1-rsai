import type { StrategyReport, TyreCompound } from "./dashboard";

export interface HistoricalSessionSummary {
  digest: string;
  session_key: string;
  season: number;
  round_number: number;
  session_type: string;
  event_name: string;
  session_name: string;
  circuit_name: string | null;
  circuit_id: string | null;
  country: string | null;
  scheduled_at: string | null;
  scheduled_laps: number | null;
  source: string;
  provider_version: string | null;
  snapshot_manifest_sha256: string | null;
  cache_status: string;
  file_bytes: number;
  counts: {
    drivers: number;
    laps: number;
    tyre_stints: number;
    pit_stops: number;
    weather: number;
    race_control: number;
    results: number;
  };
  capabilities: {
    lap_timing: boolean;
    sector_timing: boolean;
    tyre_stints: boolean;
    pit_stops: boolean;
    weather: boolean;
    race_control: boolean;
    car_telemetry: boolean;
    circuit_geometry: boolean;
    historical_replay: boolean;
    counterfactual_research: boolean;
  };
}

export interface RejectedArtifact {
  file: string;
  digest: string;
  reason: string;
  expected_schema_version: number;
}

export interface HistoricalCatalog {
  availability?: string;
  schema_version: "1.0.0";
  deployment_authorized: false;
  source_mode: "historical_replay";
  canonical_schema_version: number;
  canonical_dir: string;
  seasons: number[];
  sessions: HistoricalSessionSummary[];
  rejected_artifacts: RejectedArtifact[];
}

export interface HistoricalDriver {
  driver_id: string;
  driver_number: number | null;
  source_car_number?: string | null;
  source_driver_reference?: string;
  abbreviation: string | null;
  first_name: string | null;
  last_name: string | null;
  constructor_id: string | null;
  constructor_name: string | null;
}

export interface HistoricalResult {
  driver_id: string;
  source_recorded_time?: string | null;
  source_status_code?: string | null;
  source_is_classified?: boolean | null;
  driver_number: number | null;
  finishing_position: number | null;
  classified_position: string | null;
  grid_position: number | null;
  completed_laps: number | null;
  race_time_seconds: number | null;
  gap_to_winner_seconds: number | null;
  points: number | null;
  status: string | null;
}

export interface HistoricalLap {
  driver_id: string;
  lap_number: number;
  lap_start_seconds: number | null;
  lap_end_seconds: number | null;
  lap_time_seconds: number | null;
  sector_1_seconds: number | null;
  sector_2_seconds: number | null;
  sector_3_seconds: number | null;
  position: number | null;
  stint_number: number | null;
  compound: TyreCompound;
  tyre_age_laps: number | null;
  fresh_tyre: boolean | null;
  pit_in_seconds: number | null;
  pit_out_seconds: number | null;
  track_status: string | null;
  is_accurate: boolean | null;
  is_deleted: boolean | null;
  quality_flag: string;
}

export interface HistoricalTyreStint {
  driver_id: string;
  stint_number: number;
  compound: TyreCompound;
  first_lap: number;
  last_lap: number;
  stint_length: number;
  initial_tyre_age_laps: number | null;
  final_tyre_age_laps: number | null;
  fresh_tyre: boolean | null;
}

export interface HistoricalPitStop {
  driver_id: string;
  source_id?: string;
  stop_number: number | null;
  pit_in_lap: number | null;
  pit_out_lap: number | null;
  pit_in_seconds: number | null;
  pit_out_seconds: number | null;
  pit_duration_seconds: number | null;
  incoming_compound: TyreCompound;
  outgoing_compound: TyreCompound;
}

export interface HistoricalWeatherPoint {
  observation_seconds: number;
  air_temperature_celsius: number | null;
  track_temperature_celsius: number | null;
  humidity_percent: number | null;
  pressure_hpa: number | null;
  wind_speed_mps: number | null;
  rainfall: boolean | null;
}

export interface HistoricalRaceControlEvent {
  event_id: string;
  event_seconds: number | null;
  lap_number: number | null;
  category: string;
  flag: string | null;
  scope: string | null;
  sector: number | null;
  message: string;
}

export interface HistoricalSessionData {
  unnumbered_laps?: Array<{
    driver_id: string;
    source_id: string;
    lap_number: null;
    lap_time_seconds: number | null;
    position: number | null;
    is_deleted: boolean | null;
    is_entry_fastest_lap: boolean | null;
  }>;
  schema_version: "1.0.0";
  deployment_authorized: false;
  source_mode: "historical_replay";
  digest: string;
  metadata: {
    session_key: string;
    season: number;
    round_number: number;
    session_type: string;
    event_name: string;
    session_name: string;
    circuit_name: string | null;
    circuit_id: string | null;
    country: string | null;
    scheduled_at: string | null;
    scheduled_laps: number | null;
    source: string;
    provider_version: string | null;
    snapshot_manifest_sha256: string | null;
    car_telemetry_available: boolean;
    circuit_geometry_available: boolean;
  };
  drivers: HistoricalDriver[];
  results: HistoricalResult[];
  laps: HistoricalLap[];
  tyre_stints: HistoricalTyreStint[];
  pit_stops: HistoricalPitStop[];
  weather: HistoricalWeatherPoint[];
  race_control: HistoricalRaceControlEvent[];
}

export interface HistoricalReplayFrame {
  schema_version: "1.0.0";
  deployment_authorized: false;
  source_mode: "historical_replay";
  historical_availability_measured: false;
  replay_policy: {
    lap_delay_ms: number;
    tyre_delay_ms: number;
    weather_delay_ms: number;
    control_delay_ms: number;
  };
  digest: string;
  lap: number;
  max_lap: number;
  cutoff_ms: number;
  view_fingerprint: string;
  journal_fingerprint: string;
  omission_count: number;
  drivers: Array<{
    driver_id: string;
    abbreviation: string | null;
    driver_number: number;
    constructor_name: string | null;
    timing_status: string;
    completed_laps: number | null;
    position: number | null;
    last_lap_time_seconds: number | null;
    gap_to_leader_seconds: number | null;
    laps_down: number | null;
    tyre_status: string;
    compound: TyreCompound | null;
    tyre_age_laps: number | null;
    stint_number: number | null;
    fresh_tyre: boolean | null;
    retirement_status: string;
    retired: boolean | null;
  }>;
  conditions: {
    condition: string | null;
    control_status: string;
    pit_lane_closed: boolean | null;
    air_temperature_celsius: number | null;
    track_temperature_celsius: number | null;
    humidity_percent: number | null;
    wind_speed_mps: number | null;
    rainfall: boolean | null;
    weather_status: string;
  };
  recent_race_control: Array<{
    event_id: string;
    event_seconds: number | null;
    lap_number: number | null;
    category: string;
    flag: string | null;
    message: string;
  }>;
}

export interface HistoricalCounterfactualResponse {
  schema_version: "1.0.0";
  deployment_authorized: false;
  historically_calibrated?: false;
  eligible: boolean;
  reason?: string;
  digest?: string;
  driver_id?: string;
  cutoff_lap?: number;
  simulated_horizon_laps?: number;
  simulated_field_drivers?: string[];
  explicit_assumptions?: string[];
  actual_historical_result?: {
    finishing_position: number | null;
    classified_position: string | null;
    grid_position: number | null;
    completed_laps: number | null;
    race_time_seconds: number | null;
    gap_to_winner_seconds: number | null;
    status: string | null;
    actual_stints: Array<{
      stint_number: number;
      compound: TyreCompound;
      first_lap: number;
      last_lap: number;
    }>;
    actual_pit_stops: Array<{
      stop_number: number;
      pit_in_lap: number;
      incoming_compound: TyreCompound;
      outgoing_compound: TyreCompound;
    }>;
  };
  report?: StrategyReport;
}
