import type { DashboardCatalog, DashboardFrame } from "../types/dashboard";

export class ContractValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ContractValidationError";
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireString(obj: Record<string, unknown>, key: string): string {
  const val = obj[key];
  if (typeof val !== "string" || val.length === 0) {
    throw new ContractValidationError(`Missing or invalid string field "${key}".`);
  }
  return val;
}

function requireNumber(obj: Record<string, unknown>, key: string): number {
  const val = obj[key];
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new ContractValidationError(`Missing or invalid finite number field "${key}".`);
  }
  return val;
}

function requireArray(obj: Record<string, unknown>, key: string): unknown[] {
  const val = obj[key];
  if (!Array.isArray(val)) {
    throw new ContractValidationError(`Missing or invalid array field "${key}".`);
  }
  return val;
}

export function validateCatalog(raw: unknown): DashboardCatalog {
  if (!isRecord(raw)) {
    throw new ContractValidationError("Catalog payload must be an object.");
  }
  if (raw.schema_version !== "1.0.0") {
    throw new ContractValidationError(`Unsupported catalog schema version: ${String(raw.schema_version)}`);
  }
  if (raw.deployment_authorized !== false) {
    throw new ContractValidationError("Catalog violated research-only deployment_authorized=false invariant.");
  }
  requireString(raw, "circuit_id");
  requireString(raw, "dataset_fingerprint");
  requireNumber(raw, "latest_view_cutoff_ms");
  requireString(raw, "latest_view_fingerprint");
  const drivers = requireArray(raw, "drivers");
  if (drivers.length === 0) {
    throw new ContractValidationError("Catalog contains no driver histories.");
  }
  for (const item of drivers) {
    if (!isRecord(item)) {
      throw new ContractValidationError("Invalid driver index record.");
    }
    requireString(item, "driver_id");
    requireString(item, "history_fingerprint");
    const decisions = requireArray(item, "decisions");
    if (decisions.length === 0) {
      throw new ContractValidationError(`Driver "${String(item.driver_id)}" has no decisions.`);
    }
  }
  return raw as unknown as DashboardCatalog;
}

export function validateFrame(
  raw: unknown,
  expectedDatasetFingerprint?: string,
): DashboardFrame {
  if (!isRecord(raw)) {
    throw new ContractValidationError("Frame payload must be an object.");
  }
  if (raw.schema_version !== "1.0.0") {
    throw new ContractValidationError(`Unsupported frame schema version: ${String(raw.schema_version)}`);
  }
  if (raw.deployment_authorized !== false) {
    throw new ContractValidationError("Frame violated research-only deployment_authorized=false invariant.");
  }
  const datasetFp = requireString(raw, "dataset_fingerprint");
  if (expectedDatasetFingerprint && datasetFp !== expectedDatasetFingerprint) {
    throw new ContractValidationError(
      "Dataset fingerprint changed on server. Reload the workstation.",
    );
  }
  requireString(raw, "driver_id");
  const decisionCutoff = requireNumber(raw, "decision_cutoff_ms");
  const requestedCutoff = requireNumber(raw, "requested_cutoff_ms");
  if (decisionCutoff > requestedCutoff) {
    throw new ContractValidationError("Causal boundary violation: decision cutoff exceeds requested cutoff.");
  }

  const record = raw.record;
  if (!isRecord(record) || !isRecord(record.report) || !isRecord(record.report.explanation)) {
    throw new ContractValidationError("Frame is missing verified strategy report explanation.");
  }
  if (record.report.explanation.historically_calibrated !== false) {
    throw new ContractValidationError("Unexpected historically_calibrated flag.");
  }
  const alts = requireArray(record.report.explanation, "alternatives");
  if (alts.length === 0) {
    throw new ContractValidationError("Strategy explanation contains no evaluated alternatives.");
  }

  const observations = raw.observations;
  if (!isRecord(observations)) {
    throw new ContractValidationError("Frame is missing observed telemetry projection.");
  }
  if (observations.cutoff_ms !== decisionCutoff) {
    throw new ContractValidationError("Observation cutoff does not match decision cutoff.");
  }
  requireArray(observations, "drivers");
  requireArray(observations, "evidence_source_modes");

  return raw as unknown as DashboardFrame;
}
