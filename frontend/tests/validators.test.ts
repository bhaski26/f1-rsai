import { describe, expect, it } from "vitest";
import {
  ContractValidationError,
  validateCatalog,
  validateFrame,
} from "../src/services/validators";

const HASH = "a".repeat(64);

const VALID_CATALOG = {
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
      ],
    },
  ],
};

const VALID_FRAME = {
  schema_version: "1.0.0",
  deployment_authorized: false,
  dataset_fingerprint: HASH,
  session: { race: { season: 2024, round_number: 1 }, session_type: "race" },
  circuit_id: "synthetic_research_circuit",
  driver_id: "D01",
  requested_cutoff_ms: 402680,
  latest_view_cutoff_ms: 402680,
  decision_cutoff_ms: 402680,
  decision_age_ms: 0,
  history_fingerprint: HASH,
  record_fingerprint: HASH,
  history_record_count: 1,
  record: {
    sequence: 1,
    previous_record_fingerprint: null,
    report_fingerprint: HASH,
    markdown_sha256: HASH,
    report: {
      schema_version: "1.0.0",
      deployment_authorized: false,
      sensitivity: null,
      explanation: {
        schema_version: "1.0.0",
        historically_calibrated: false,
        deployment_authorized: false,
        alternatives: [{ alternative_id: "baseline" }],
      },
    },
  },
  observations: {
    cutoff_ms: 402680,
    scheduled_laps: 8,
    view_fingerprint: HASH,
    drivers: [],
    conditions: {},
    evidence_source_modes: ["synthetic"],
  },
};

describe("contract validators", () => {
  it("accepts a valid catalog and frame", () => {
    expect(validateCatalog(VALID_CATALOG).circuit_id).toBe("synthetic_research_circuit");
    expect(validateFrame(VALID_FRAME, HASH).driver_id).toBe("D01");
  });

  it("rejects deployment_authorized=true", () => {
    expect(() =>
      validateCatalog({ ...VALID_CATALOG, deployment_authorized: true }),
    ).toThrow(ContractValidationError);
    expect(() =>
      validateFrame({ ...VALID_FRAME, deployment_authorized: true }),
    ).toThrow(ContractValidationError);
  });

  it("rejects future decision cutoff leakage", () => {
    expect(() =>
      validateFrame({
        ...VALID_FRAME,
        requested_cutoff_ms: 1000,
        decision_cutoff_ms: 2000,
      }),
    ).toThrow(ContractValidationError);
  });

  it("rejects dataset fingerprint mismatch", () => {
    expect(() => validateFrame(VALID_FRAME, "b".repeat(64))).toThrow(ContractValidationError);
  });

  it("rejects mismatched observation cutoff", () => {
    expect(() =>
      validateFrame({
        ...VALID_FRAME,
        observations: { ...VALID_FRAME.observations, cutoff_ms: 1234 },
      }),
    ).toThrow(ContractValidationError);
  });
});
