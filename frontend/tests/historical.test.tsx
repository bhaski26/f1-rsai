import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { HistoricalExplorerPage } from "../src/pages/HistoricalExplorerPage";
import type {
  HistoricalCatalog,
  HistoricalCounterfactualResponse,
  HistoricalReplayFrame,
  HistoricalSessionData,
} from "../src/types/historical";

const HASH = "00f463636a1722e1".repeat(4);

const MOCK_HIST_CATALOG: HistoricalCatalog = {
  schema_version: "1.0.0",
  deployment_authorized: false,
  source_mode: "historical_replay",
  canonical_schema_version: 3,
  canonical_dir: "canonical",
  seasons: [2024],
  sessions: [
    {
      digest: HASH,
      session_key: "2024_r04_race",
      season: 2024,
      round_number: 4,
      session_type: "race",
      event_name: "Japanese Grand Prix",
      session_name: "Race",
      circuit_name: "Suzuka",
      circuit_id: "suzuka",
      country: "Japan",
      scheduled_at: "2024-04-07T05:00:00Z",
      scheduled_laps: 53,
      source: "fastf1",
      provider_version: "3.4.0",
      snapshot_manifest_sha256: HASH,
      cache_status: "validated_canonical_v3",
      file_bytes: 512000,
      counts: {
        drivers: 2,
        laps: 4,
        tyre_stints: 2,
        pit_stops: 1,
        weather: 2,
        race_control: 1,
        results: 2,
      },
      capabilities: {
        lap_timing: true,
        sector_timing: true,
        tyre_stints: true,
        pit_stops: true,
        weather: true,
        race_control: true,
        car_telemetry: false,
        circuit_geometry: false,
        historical_replay: true,
        counterfactual_research: true,
      },
    },
  ],
  rejected_artifacts: [
    {
      file: "legacy_v1.json",
      digest: "legacy_v1",
      reason: "Unsupported canonical schema version 1",
      expected_schema_version: 3,
    },
  ],
};

const MOCK_HIST_SESSION: HistoricalSessionData = {
  schema_version: "1.0.0",
  deployment_authorized: false,
  source_mode: "historical_replay",
  digest: HASH,
  metadata: {
    session_key: "2024_r04_race",
    season: 2024,
    round_number: 4,
    session_type: "race",
    event_name: "Japanese Grand Prix",
    session_name: "Race",
    circuit_name: "Suzuka",
    circuit_id: "suzuka",
    country: "Japan",
    scheduled_at: "2024-04-07T05:00:00Z",
    scheduled_laps: 53,
    source: "fastf1",
    provider_version: "3.4.0",
    snapshot_manifest_sha256: HASH,
    car_telemetry_available: false,
    circuit_geometry_available: false,
  },
  drivers: [
    {
      driver_id: "max_verstappen",
      driver_number: 1,
      abbreviation: "VER",
      first_name: "Max",
      last_name: "Verstappen",
      constructor_id: "red_bull",
      constructor_name: "Red Bull Racing",
    },
    {
      driver_id: "norris",
      driver_number: 4,
      abbreviation: "NOR",
      first_name: "Lando",
      last_name: "Norris",
      constructor_id: "mclaren",
      constructor_name: "McLaren",
    },
  ],
  results: [
    {
      driver_id: "max_verstappen",
      driver_number: 1,
      finishing_position: 1,
      classified_position: "1",
      grid_position: 1,
      completed_laps: 53,
      race_time_seconds: 6863.566,
      gap_to_winner_seconds: 0,
      points: 26,
      status: "Finished",
    },
    {
      driver_id: "norris",
      driver_number: 4,
      finishing_position: 5,
      classified_position: "5",
      grid_position: 3,
      completed_laps: 53,
      race_time_seconds: 6892.766,
      gap_to_winner_seconds: 29.2,
      points: 10,
      status: "Finished",
    },
  ],
  laps: [
    {
      driver_id: "max_verstappen",
      lap_number: 10,
      lap_start_seconds: 2000,
      lap_end_seconds: 2095.5,
      lap_time_seconds: 95.5,
      sector_1_seconds: 34.1,
      sector_2_seconds: 42.3,
      sector_3_seconds: 19.1,
      position: 1,
      stint_number: 1,
      compound: "medium",
      tyre_age_laps: 10,
      fresh_tyre: true,
      pit_in_seconds: null,
      pit_out_seconds: null,
      track_status: "1",
      is_accurate: true,
      is_deleted: false,
      quality_flag: "ok",
    },
    {
      driver_id: "norris",
      lap_number: 10,
      lap_start_seconds: 2005,
      lap_end_seconds: 2101.2,
      lap_time_seconds: 96.2,
      sector_1_seconds: 34.5,
      sector_2_seconds: 42.5,
      sector_3_seconds: 19.2,
      position: 3,
      stint_number: 1,
      compound: "medium",
      tyre_age_laps: 10,
      fresh_tyre: true,
      pit_in_seconds: null,
      pit_out_seconds: null,
      track_status: "1",
      is_accurate: true,
      is_deleted: false,
      quality_flag: "ok",
    },
  ],
  tyre_stints: [
    {
      driver_id: "max_verstappen",
      stint_number: 1,
      compound: "medium",
      first_lap: 1,
      last_lap: 16,
      stint_length: 16,
      initial_tyre_age_laps: 0,
      final_tyre_age_laps: 16,
      fresh_tyre: true,
    },
    {
      driver_id: "norris",
      stint_number: 1,
      compound: "medium",
      first_lap: 1,
      last_lap: 11,
      stint_length: 11,
      initial_tyre_age_laps: 0,
      final_tyre_age_laps: 11,
      fresh_tyre: true,
    },
  ],
  pit_stops: [
    {
      driver_id: "norris",
      stop_number: 1,
      pit_in_lap: 11,
      pit_out_lap: 12,
      pit_in_seconds: 2200,
      pit_out_seconds: 2222.4,
      pit_duration_seconds: 22.4,
      incoming_compound: "medium",
      outgoing_compound: "hard",
    },
  ],
  weather: [
    {
      observation_seconds: 600,
      air_temperature_celsius: 22.4,
      track_temperature_celsius: 39.8,
      humidity_percent: 44,
      pressure_hpa: 1012,
      wind_speed_mps: 2.3,
      rainfall: false,
    },
  ],
  race_control: [
    {
      event_id: "rc_1",
      event_seconds: 120,
      lap_number: 1,
      category: "flag",
      flag: "RED",
      scope: "Track",
      sector: null,
      message: "RED FLAG",
    },
  ],
};

const MOCK_REPLAY: HistoricalReplayFrame = {
  schema_version: "1.0.0",
  deployment_authorized: false,
  source_mode: "historical_replay",
  historical_availability_measured: false,
  replay_policy: {
    lap_delay_ms: 1500,
    tyre_delay_ms: 2000,
    weather_delay_ms: 5000,
    control_delay_ms: 1000,
  },
  digest: HASH,
  lap: 10,
  max_lap: 53,
  cutoff_ms: 2102700,
  view_fingerprint: HASH,
  journal_fingerprint: HASH,
  omission_count: 0,
  drivers: [
    {
      driver_id: "max_verstappen",
      abbreviation: "VER",
      driver_number: 1,
      constructor_name: "Red Bull Racing",
      timing_status: "current",
      completed_laps: 10,
      position: 1,
      last_lap_time_seconds: 95.5,
      gap_to_leader_seconds: 0,
      laps_down: 0,
      tyre_status: "current",
      compound: "medium",
      tyre_age_laps: 10,
      stint_number: 1,
      fresh_tyre: true,
      retirement_status: "current",
      retired: false,
    },
  ],
  conditions: {
    condition: "green",
    control_status: "current",
    pit_lane_closed: false,
    air_temperature_celsius: 22.4,
    track_temperature_celsius: 39.8,
    humidity_percent: 44,
    wind_speed_mps: 2.3,
    rainfall: false,
    weather_status: "current",
  },
  recent_race_control: [
    {
      event_id: "rc_1",
      event_seconds: 120,
      lap_number: 1,
      category: "flag",
      flag: "RED",
      message: "RED FLAG",
    },
  ],
};

const MOCK_COUNTERFACTUAL: HistoricalCounterfactualResponse = {
  schema_version: "1.0.0",
  deployment_authorized: false,
  historically_calibrated: false,
  eligible: true,
  digest: HASH,
  driver_id: "max_verstappen",
  cutoff_lap: 15,
  simulated_horizon_laps: 4,
  simulated_field_drivers: ["max_verstappen", "norris"],
  explicit_assumptions: ["Fuel mass assumed for bounded counterfactual horizon."],
  actual_historical_result: {
    finishing_position: 1,
    classified_position: "1",
    grid_position: 1,
    completed_laps: 53,
    race_time_seconds: 6863.566,
    gap_to_winner_seconds: 0,
    status: "Finished",
    actual_stints: [
      { stint_number: 1, compound: "medium", first_lap: 1, last_lap: 16 },
    ],
    actual_pit_stops: [
      {
        stop_number: 1,
        pit_in_lap: 16,
        incoming_compound: "medium",
        outgoing_compound: "hard",
      },
    ],
  },
  report: {
    schema_version: "1.0.0",
    deployment_authorized: false,
    explanation: {
      schema_version: "1.0.0",
      driver_id: "max_verstappen",
      decision_fingerprint: HASH,
      checkpoint_fingerprint: HASH,
      monte_carlo_fingerprint: HASH,
      engine_fingerprint: HASH,
      model_fingerprint: HASH,
      policy_fingerprint: HASH,
      deterioration_penalty: 1,
      assumption_source: "historical_counterfactual_explicit_assumptions",
      assumptions: ["supplied_fuel_and_reference_pace"],
      candidate_search_truncated: false,
      rejected_candidate_count: 0,
      trial_count: 2,
      recommended_alternative_id: "baseline",
      selection_reason: "no_eligible_alternative",
      historically_calibrated: false,
      deployment_authorized: false,
      features: {
        schema_version: "1.0.0",
        circuit_id: "suzuka",
        pace_window_laps: 5,
        inference_fingerprint: null,
        deployment_authorized: false,
        drivers: [],
        observed: {
          cutoff_ms: 1350000,
          view_fingerprint: HASH,
          configuration: {
            session: { race: { season: 2024, round_number: 4 }, session_type: "race" },
            scheduled_laps: 19,
            driver_ids: ["max_verstappen", "norris"],
          },
          weather: {
            air_temperature_celsius: { status: "missing", value: null, evidence: [] },
            track_temperature_celsius: { status: "missing", value: null, evidence: [] },
            humidity_percent: { status: "missing", value: null, evidence: [] },
            pressure_hpa: { status: "missing", value: null, evidence: [] },
            wind_speed_mps: { status: "missing", value: null, evidence: [] },
            rainfall: { status: "current", value: false, evidence: [] },
            surface: { status: "current", value: "dry", evidence: [] },
          },
        },
      },
      alternatives: [
        {
          alternative_id: "baseline",
          rank: 1,
          eligible: true,
          initial_remaining_plan: [],
          outcomes: {
            position: { sample_count: 2, mean: 1, p05: 1, p50: 1, p95: 1, standard_error: 0 },
            finish_probability: 1,
            classified_probability: 1,
            win_probability: 1,
            podium_probability: 1,
            first_future_stop_lap: null,
            no_future_stop_count: 2,
          },
          risk_adjusted_gain: 0,
          policy_gates: [],
          paired_positions: null,
          time_attribution: null,
        },
      ],
    },
    sensitivity: null,
  },
};

function mockHistoricalFetch() {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url.startsWith("/api/historical/catalog")) {
      return new Response(JSON.stringify(MOCK_HIST_CATALOG), { status: 200 });
    }
    if (url.startsWith("/api/historical/session")) {
      return new Response(JSON.stringify(MOCK_HIST_SESSION), { status: 200 });
    }
    if (url.startsWith("/api/historical/replay")) {
      return new Response(JSON.stringify(MOCK_REPLAY), { status: 200 });
    }
    if (url.startsWith("/api/historical/counterfactual")) {
      return new Response(JSON.stringify(MOCK_COUNTERFACTUAL), { status: 200 });
    }
    return new Response(JSON.stringify({ error: "Not found" }), { status: 404 });
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Historical Formula 1 Race Explorer", () => {
  it("loads real 2024 Japanese GP archive, renders missing car telemetry notices, causal replay, and actual vs simulated separation", async () => {
    mockHistoricalFetch();
    const user = userEvent.setup();
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <HistoricalExplorerPage />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    expect((await screen.findAllByText(/Japanese Grand Prix/i)).length).toBeGreaterThan(0);
    expect((await screen.findAllByText(/Max Verstappen/i)).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Lando Norris/i).length).toBeGreaterThan(0);
    expect(
      screen.getByText(/High-Freq Car \/ Track Map/i),
    ).toBeInTheDocument();

    // Switch to Causal Replay & Events tab and verify unmeasured delay disclaimer
    await user.click(screen.getByRole("tab", { name: /Replay & Events/i }));
    expect(await screen.findByText(/FALSE \(Assumed\)/i)).toBeInTheDocument();
    expect(screen.getByText(/RED FLAG/i)).toBeInTheDocument();

    // Switch to Counterfactuals tab and trigger bounded evaluation
    await user.click(screen.getByRole("tab", { name: /Counterfactuals/i }));
    await user.click(screen.getByRole("button", { name: /Run Bounded Counterfactual/i }));

    await waitFor(() => {
      expect(screen.getByText(/1\. Actual Historical Result/i)).toBeInTheDocument();
      expect(screen.getByText(/2\. Simulated Baseline/i)).toBeInTheDocument();
      expect(screen.getByText(/3\. Simulated Recommendation/i)).toBeInTheDocument();
    });

    // Open Archive Library and verify skipped legacy artifact notice
    await user.click(screen.getByRole("button", { name: /Archive Library/i }));
    expect(await screen.findByText(/legacy_v1\.json/i)).toBeInTheDocument();
  });
});

it("does not request unsupported research from Jolpica race records", async () => {
  const catalog: HistoricalCatalog =
    structuredClone(MOCK_HIST_CATALOG);

  catalog.canonical_schema_version = 0;
  catalog.canonical_dir = "jolpica";
  const referenceRace = catalog.sessions[0];
  if (!referenceRace) {
    throw new Error("Historical test fixture is empty");
  }
  referenceRace.source = "jolpica";

  referenceRace.capabilities.historical_replay = false;
  referenceRace.capabilities.counterfactual_research = false;

  const session: HistoricalSessionData =
    structuredClone(MOCK_HIST_SESSION);

  session.metadata.source = "jolpica";
  session.metadata.scheduled_laps = null;
  session.tyre_stints = [];
  session.weather = [];
  session.race_control = [];

  const requests = vi.spyOn(globalThis, "fetch")
    .mockImplementation(async (input) => {
      const url = typeof input === "string"
        ? input
        : input.toString();

      if (url.startsWith("/api/historical/catalog")) {
        return new Response(
          JSON.stringify(catalog),
          { status: 200 },
        );
      }

      if (url.startsWith("/api/historical/session")) {
        return new Response(
          JSON.stringify(session),
          { status: 200 },
        );
      }

      return new Response(
        JSON.stringify({ error: "Unsupported" }),
        { status: 503 },
      );
    });

  const user = userEvent.setup();

  const qc = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });

  render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <HistoricalExplorerPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );

  expect(
    (await screen.findAllByText(/Max Verstappen/i)).length,
  ).toBeGreaterThan(0);

  await user.click(
    screen.getByRole("tab", { name: /Replay & Events/i }),
  );

  expect(
    await screen.findByText(/Causal replay unavailable/i),
  ).toBeInTheDocument();

  await user.click(
    screen.getByRole("tab", { name: /Counterfactuals/i }),
  );

  expect(
    await screen.findByText(/Historical counterfactual unavailable/i),
  ).toBeInTheDocument();

  expect(
    requests.mock.calls.some(
      ([input]) =>
        String(input).includes("/api/historical/replay") ||
        String(input).includes("/api/historical/counterfactual"),
    ),
  ).toBe(false);
});
