import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../src/app/App";
import type { DashboardCatalog, DashboardFrame } from "../src/types/dashboard";

const HASH = "0123456789abcdef".repeat(4);

const MOCK_CATALOG: DashboardCatalog = {
  schema_version: "1.0.0",
  deployment_authorized: false,
  session: { race: { season: 2024, round_number: 1 }, session_type: "race" },
  circuit_id: "synthetic_research_circuit",
  dataset_fingerprint: HASH,
  latest_view_cutoff_ms: 402680,
  latest_view_fingerprint: HASH,
  drivers: [
    {
      driver_id: "D01",
      history_fingerprint: HASH,
      decisions: [
        {
          sequence: 1,
          cutoff_ms: 268369,
          report_fingerprint: HASH,
          reference_recommendation_id: "baseline",
          robust_recommendation_id: "baseline",
        },
        {
          sequence: 2,
          cutoff_ms: 402680,
          report_fingerprint: HASH,
          reference_recommendation_id: "baseline",
          robust_recommendation_id: "baseline",
        },
      ],
    },
    {
      driver_id: "D02",
      history_fingerprint: HASH,
      decisions: [
        {
          sequence: 1,
          cutoff_ms: 268369,
          report_fingerprint: HASH,
          reference_recommendation_id: "pit_3_D02_WET",
          robust_recommendation_id: "baseline",
        },
        {
          sequence: 2,
          cutoff_ms: 402680,
          report_fingerprint: HASH,
          reference_recommendation_id: "pit_4_D02_WET",
          robust_recommendation_id: "baseline",
        },
      ],
    },
  ],
};

function makeFrame(driverId: string, cutoffMs: number, withSensitivity = true): DashboardFrame {
  const isD02 = driverId === "D02";
  const recId = isD02 ? (cutoffMs === 268369 ? "pit_3_D02_WET" : "pit_4_D02_WET") : "baseline";
  const seq = cutoffMs === 268369 ? 1 : 2;

  return {
    schema_version: "1.0.0",
    deployment_authorized: false,
    dataset_fingerprint: HASH,
    session: { race: { season: 2024, round_number: 1 }, session_type: "race" },
    circuit_id: "synthetic_research_circuit",
    driver_id: driverId,
    requested_cutoff_ms: cutoffMs,
    latest_view_cutoff_ms: 402680,
    decision_cutoff_ms: cutoffMs,
    decision_age_ms: 0,
    history_fingerprint: HASH,
    record_fingerprint: HASH,
    history_record_count: 2,
    record: {
      sequence: seq,
      previous_record_fingerprint: seq === 2 ? HASH : null,
      report_fingerprint: HASH,
      markdown_sha256: HASH,
      report: {
        schema_version: "1.0.0",
        deployment_authorized: false,
        explanation: {
          schema_version: "1.0.0",
          driver_id: driverId,
          decision_fingerprint: HASH,
          checkpoint_fingerprint: HASH,
          monte_carlo_fingerprint: HASH,
          engine_fingerprint: HASH,
          model_fingerprint: HASH,
          policy_fingerprint: HASH,
          deterioration_penalty: 1.0,
          assumption_source: "synthetic_dashboard_demo",
          assumptions: ["supplied_fuel_and_reference_pace"],
          candidate_search_truncated: false,
          rejected_candidate_count: 0,
          trial_count: 3,
          recommended_alternative_id: recId,
          selection_reason: isD02
            ? "highest_eligible_risk_adjusted_gain"
            : "no_eligible_alternative",
          historically_calibrated: false,
          deployment_authorized: false,
          features: {
            schema_version: "1.0.0",
            circuit_id: "synthetic_research_circuit",
            pace_window_laps: 5,
            inference_fingerprint: null,
            deployment_authorized: false,
            drivers: [
              {
                driver_id: "D01",
                reported_laps: [],
                inference_status: "model_unavailable",
                next_lap_degradation_change_seconds: null,
              },
              {
                driver_id: "D02",
                reported_laps: [],
                inference_status: "model_unavailable",
                next_lap_degradation_change_seconds: null,
              },
            ],
            observed: {
              cutoff_ms: cutoffMs,
              view_fingerprint: HASH,
              configuration: {
                session: { race: { season: 2024, round_number: 1 }, session_type: "race" },
                scheduled_laps: 8,
                driver_ids: ["D01", "D02"],
              },
              weather: {
                air_temperature_celsius: { status: "missing", value: null, evidence: [] },
                track_temperature_celsius: { status: "missing", value: null, evidence: [] },
                humidity_percent: { status: "missing", value: null, evidence: [] },
                pressure_hpa: { status: "missing", value: null, evidence: [] },
                wind_speed_mps: { status: "missing", value: null, evidence: [] },
                rainfall: { status: "current", value: true, evidence: [] },
                surface: { status: "current", value: "wet", evidence: [] },
              },
            },
          },
          alternatives: isD02
            ? [
                {
                  alternative_id: recId,
                  rank: 1,
                  eligible: true,
                  initial_remaining_plan: [
                    { pit_lap: seq === 1 ? 3 : 4, tyre_set_id: "D02_WET", compound: "wet" },
                  ],
                  outcomes: {
                    position: {
                      sample_count: 3,
                      mean: 1.0,
                      p05: 1.0,
                      p50: 1.0,
                      p95: 1.0,
                      standard_error: 0.0,
                    },
                    finish_probability: 1.0,
                    classified_probability: 1.0,
                    win_probability: 1.0,
                    podium_probability: 1.0,
                    first_future_stop_lap: {
                      sample_count: 3,
                      mean: seq === 1 ? 3 : 4,
                      p05: seq === 1 ? 3 : 4,
                      p50: seq === 1 ? 3 : 4,
                      p95: seq === 1 ? 3 : 4,
                      standard_error: 0,
                    },
                    no_future_stop_count: 0,
                  },
                  risk_adjusted_gain: 1.0,
                  policy_gates: [
                    {
                      code: "minimum_expected_position_gain",
                      actual: 1.0,
                      operator: "ge",
                      threshold: 0.05,
                      passed: true,
                    },
                  ],
                  paired_positions: {
                    position_gain: {
                      sample_count: 3,
                      mean: 1.0,
                      p05: 1.0,
                      p50: 1.0,
                      p95: 1.0,
                      standard_error: 0.0,
                    },
                    improved_count: 3,
                    unchanged_count: 0,
                    deteriorated_count: 0,
                    improvement_probability: 1.0,
                    unchanged_probability: 0.0,
                    deterioration_probability: 0.0,
                  },
                  time_attribution: {
                    trial_count: 3,
                    comparable_trial_indices: [0, 1, 2],
                    excluded_nonfinish_count: 0,
                    excluded_distance_count: 0,
                    mean_time_gain_seconds: 65.5,
                    mean_factor_gains: [
                      { factor: "tyre_weather", seconds: 86.5 },
                      { factor: "pit_loss", seconds: -21.0 },
                    ],
                    scope: "completed_crossing_clock_accounting",
                    causal_attribution: false,
                  },
                },
                {
                  alternative_id: "baseline",
                  rank: 2,
                  eligible: true,
                  initial_remaining_plan: [],
                  outcomes: {
                    position: {
                      sample_count: 3,
                      mean: 2.0,
                      p05: 2.0,
                      p50: 2.0,
                      p95: 2.0,
                      standard_error: 0.0,
                    },
                    finish_probability: 1.0,
                    classified_probability: 1.0,
                    win_probability: 0.0,
                    podium_probability: 1.0,
                    first_future_stop_lap: null,
                    no_future_stop_count: 3,
                  },
                  risk_adjusted_gain: 0.0,
                  policy_gates: [],
                  paired_positions: null,
                  time_attribution: null,
                },
              ]
            : [
                {
                  alternative_id: "baseline",
                  rank: 1,
                  eligible: true,
                  initial_remaining_plan: [],
                  outcomes: {
                    position: {
                      sample_count: 3,
                      mean: 1.0,
                      p05: 1.0,
                      p50: 1.0,
                      p95: 1.0,
                      standard_error: 0.0,
                    },
                    finish_probability: 1.0,
                    classified_probability: 1.0,
                    win_probability: 1.0,
                    podium_probability: 1.0,
                    first_future_stop_lap: null,
                    no_future_stop_count: 3,
                  },
                  risk_adjusted_gain: 0.0,
                  policy_gates: [],
                  paired_positions: null,
                  time_attribution: null,
                },
              ],
        },
        sensitivity: withSensitivity
          ? {
              sensitivity_fingerprint: HASH,
              decision_fingerprint: HASH,
              reference_recommendation_id: recId,
              robust_recommendation_id: "baseline",
              scenarios: [
                {
                  case_id: "reference",
                  evidence_fingerprint: HASH,
                  monte_carlo_fingerprint: HASH,
                  changes: [],
                  recommendation_id: recId,
                  reference_eligible: true,
                  reference_position_gain: isD02 ? 1.0 : 0.0,
                  reference_risk_adjusted_gain: isD02 ? 1.0 : 0.0,
                  reference_finish_probability: 1.0,
                },
                {
                  case_id: "drying_track",
                  evidence_fingerprint: HASH,
                  monte_carlo_fingerprint: HASH,
                  changes: [
                    {
                      parameter: "event_configuration.rain_end_probability",
                      reference: 0.1,
                      case: 1.0,
                    },
                  ],
                  recommendation_id: "baseline",
                  reference_eligible: false,
                  reference_position_gain: -0.5,
                  reference_risk_adjusted_gain: -1.0,
                  reference_finish_probability: 1.0,
                },
              ],
              policies: [
                {
                  case_id: "strict_position_gain",
                  evidence_fingerprint: HASH,
                  monte_carlo_fingerprint: HASH,
                  changes: [
                    { parameter: "minimum_expected_position_gain", reference: 0.05, case: 1.5 },
                  ],
                  recommendation_id: "baseline",
                  reference_eligible: false,
                  reference_position_gain: isD02 ? 1.0 : 0.0,
                  reference_risk_adjusted_gain: isD02 ? 1.0 : 0.0,
                  reference_finish_probability: 1.0,
                },
              ],
              robust_ranking: [
                {
                  alternative_id: "baseline",
                  scenario_count: 2,
                  eligible_scenario_count: 2,
                  winning_scenario_count: 1,
                  minimum_expected_position_gain: 0.0,
                  maximum_expected_position_gain: 0.0,
                  minimum_risk_adjusted_gain: 0.0,
                  minimum_finish_probability: 1.0,
                  maximum_deterioration_probability: 0.0,
                  maximum_eligible_regret: 1.0,
                },
              ],
            }
          : null,
      },
    },
    observations: {
      cutoff_ms: cutoffMs,
      scheduled_laps: 8,
      view_fingerprint: HASH,
      evidence_source_modes: ["synthetic"],
      conditions: {
        surface_status: "current",
        surface: "wet",
        rainfall_status: "current",
        rainfall: true,
        track_temperature_status: "missing",
        track_temperature_celsius: null,
        control_status: "current",
        condition: "green",
        pit_lane_status: "current",
        pit_lane_closed: false,
      },
      drivers: [
        {
          driver_id: "D01",
          timing_status: "current",
          completed_laps: seq === 1 ? 2 : 3,
          position: 1,
          last_lap_time_seconds: null,
          gap_to_leader_seconds: null,
          laps_down: 0,
          in_pit_lane: null,
          tyre_status: "current",
          compound: "medium",
          tyre_age_laps: seq === 1 ? 2 : 3,
          tyre_set_id: "D01_START",
          retirement_status: "current",
          retired: false,
        },
        {
          driver_id: "D02",
          timing_status: "current",
          completed_laps: seq === 1 ? 1 : 2,
          position: 2,
          last_lap_time_seconds: null,
          gap_to_leader_seconds: null,
          laps_down: 1,
          in_pit_lane: null,
          tyre_status: "current",
          compound: "medium",
          tyre_age_laps: seq === 1 ? 1 : 2,
          tyre_set_id: "D02_START",
          retirement_status: "current",
          retired: false,
        },
      ],
    },
  };
}

function mockBackendFetch(options?: { failCatalog?: boolean; withoutSensitivity?: boolean }) {
  const spy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url.startsWith("/api/catalog")) {
      if (options?.failCatalog) {
        return new Response(JSON.stringify({ error: "Backend offline" }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify(MOCK_CATALOG), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.startsWith("/api/frame?")) {
      const qs = new URLSearchParams(url.split("?")[1]);
      const driverId = qs.get("driver_id") ?? "D02";
      const cutoffMs = Number(qs.get("cutoff_ms") ?? 402680);
      return new Response(
        JSON.stringify(makeFrame(driverId, cutoffMs, !options?.withoutSensitivity)),
        {
          status: 200,
          headers: { "Content-Type": "application/json" },
        },
      );
    }
    return new Response(JSON.stringify({ error: "Not found" }), { status: 404 });
  });
  return spy;
}

function mockViewport(isMobile: boolean) {
  const originalMatchMedia = window.matchMedia.bind(window);

  return vi.spyOn(window, "matchMedia").mockImplementation((query) => {
    if (query === "(max-width: 1024px)") {
      return {
        matches: isMobile,
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn(() => true),
      };
    }

    return originalMatchMedia(query);
  });
}

afterEach(() => {
  vi.restoreAllMocks();
  window.localStorage.clear();
  window.history.pushState({}, "", "/command");
});

describe("F1-RSAI Studio integration", () => {
  it("loads catalog on Command Centre, selects divergent driver D02, displays synthetic labels and missing track temp honestly", async () => {
    window.history.pushState({}, "", "/command");
    mockBackendFetch();
    render(<App />);

    expect(await screen.findByText(/DATA: SYNTHETIC/i, {}, { timeout: 4000 })).toBeInTheDocument();
    expect(await screen.findByText(/Unavailable \(missing\)/i, {}, { timeout: 4000 })).toBeInTheDocument();
    expect(screen.getAllByText("pit_4_D02_WET").length).toBeGreaterThan(0);
    expect(screen.getAllByText(/DIVERGENCE/i).length).toBeGreaterThanOrEqual(2);
  });

  it("switches historical cutoffs without leaking future decisions and switches drivers via timing tower", async () => {
    window.history.pushState({}, "", "/command");
    const user = userEvent.setup();
    mockBackendFetch();
    render(<App />);

    expect(await screen.findByText(/DATA: SYNTHETIC/i, {}, { timeout: 4000 })).toBeInTheDocument();
    await screen.findByRole("listbox", { name: /Race timing tower/i }, { timeout: 4000 });

    // Step back to Decision #1 (cutoff 268369 -> pit_3_D02_WET)
    await user.click(screen.getByRole("button", { name: /Previous decision/i }));
    await waitFor(() => {
      expect(screen.getAllByText("pit_3_D02_WET").length).toBeGreaterThan(0);
    });

    // Switch driver to D01 via Timing Tower row
    const tower = screen.getByRole("listbox", { name: /Race timing tower/i });
    const d01Row = within(tower).getByRole("option", { name: /D01/i });
    await user.click(d01Row);
    await waitFor(() => {
      expect(screen.getByText(/no eligible alternative/i)).toBeInTheDocument();
    });
  });

  it("navigates across Scenario Analysis and Model Integrity views and renders empty sensitivity cleanly", async () => {
    mockViewport(false);

    window.history.pushState({}, "", "/command");
    const user = userEvent.setup();
    mockBackendFetch({ withoutSensitivity: true });
    render(<App />);

    expect(await screen.findByText(/DATA: SYNTHETIC/i)).toBeInTheDocument();

    // Expand Simulation group then navigate to Scenario Analysis
    await user.click(screen.getByRole("button", { name: /^Simulation$/i }));
    await user.click(screen.getByRole("link", { name: /Scenario Analysis/i }));
    await waitFor(() => {
      expect(
        screen.getByText(/Sensitivity analysis was not evaluated for this decision/i),
      ).toBeInTheDocument();
    });

    // Expand Research group then navigate to Model & Data Integrity
    await user.click(screen.getByRole("button", { name: /^Research$/i }));
    await user.click(screen.getByRole("link", { name: /Model & Data Integrity/i }));
    await waitFor(() => {
      expect(screen.getByText(/Verified Artifact SHA-256 Digests/i)).toBeInTheDocument();
      expect(screen.getByText(/Disabled \(False\)/i)).toBeInTheDocument();
    });
  });

  it("opens mobile navigation, expands sections and closes the drawer after navigation", async () => {
    mockViewport(true);

    window.history.pushState({}, "", "/command");

    const user = userEvent.setup();

    mockBackendFetch({ withoutSensitivity: true });

    render(<App />);

    expect(
      await screen.findByText(/DATA: SYNTHETIC/i),
    ).toBeInTheDocument();

    const navigation = document.getElementById("primary-navigation");

    expect(navigation).toBeInTheDocument();
    expect(navigation).toHaveAttribute("aria-hidden", "true");
    expect(navigation).toHaveAttribute("inert");

    // Open mobile navigation.
    await user.click(
      screen.getByRole("button", { name: "Open menu" }),
    );

    expect(navigation).not.toHaveAttribute("aria-hidden");
    expect(navigation).not.toHaveAttribute("inert");

    expect(
      screen.getByRole("button", { name: "Close menu" }),
    ).toHaveAttribute("aria-expanded", "true");

    // Expand Simulation without prematurely closing the drawer.
    await user.click(
      screen.getByRole("button", { name: /^Simulation$/i }),
    );

    expect(navigation).not.toHaveAttribute("aria-hidden");

    // Navigate to Scenario Analysis.
    await user.click(
      screen.getByRole("link", { name: /Scenario Analysis/i }),
    );

    await waitFor(() => {
      expect(
        screen.getByText(
          /Sensitivity analysis was not evaluated for this decision/i,
        ),
      ).toBeInTheDocument();

      expect(navigation).toHaveAttribute("aria-hidden", "true");
      expect(navigation).toHaveAttribute("inert");
    });

    // Reopen navigation and verify Escape dismissal.
    await user.click(
      screen.getByRole("button", { name: "Open menu" }),
    );

    await user.keyboard("{Escape}");

    expect(navigation).toHaveAttribute("aria-hidden", "true");

    // Verify explicit close button.
    await user.click(
      screen.getByRole("button", { name: "Open menu" }),
    );

    await user.click(
      screen.getByRole("button", { name: "Close navigation" }),
    );

    expect(navigation).toHaveAttribute("aria-hidden", "true");

    // Verify backdrop dismissal.
    await user.click(
      screen.getByRole("button", { name: "Open menu" }),
    );

    await user.click(
      screen.getByRole("button", {
        name: "Dismiss navigation menu",
      }),
    );

    expect(navigation).toHaveAttribute("aria-hidden", "true");

    expect(
      screen.getByRole("button", { name: "Open menu" }),
    ).toHaveAttribute("aria-expanded", "false");
  });

  it("passes AbortSignal to fetch for request cancellation and renders error recovery state on failure", async () => {
    window.history.pushState({}, "", "/command");
    const spy = mockBackendFetch({ failCatalog: true });
    render(<App />);

    await waitFor(
      () => {
        expect(
          screen.getByText(/Unable to connect to F1-RSAI dashboard backend/i),
        ).toBeInTheDocument();
      },
      { timeout: 3500 },
    );
    expect(screen.getByRole("button", { name: /Retry Request/i })).toBeInTheDocument();
    const firstInit = spy.mock.calls[0]?.[1];
    expect(firstInit?.signal).toBeInstanceOf(AbortSignal);
  });
});
