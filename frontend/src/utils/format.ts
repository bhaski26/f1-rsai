import type {
  GateOperator,
  ObservationStatus,
  TelemetryTrackCondition,
  TyreCompound,
} from "../types/dashboard";

export function isMissing(value: unknown): value is null | undefined {
  return value === null || value === undefined;
}

export function fmtNumber(value: number | null | undefined, digits = 2): string {
  if (isMissing(value) || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

export function fmtSigned(value: number | null | undefined, digits = 2): string {
  if (isMissing(value) || !Number.isFinite(value)) return "—";
  return `${value > 0 ? "+" : ""}${value.toFixed(digits)}`;
}

export function fmtPercent(value: number | null | undefined, digits = 1): string {
  if (isMissing(value) || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function fmtPretty(value: string | null | undefined): string {
  if (isMissing(value) || value === "") return "Unavailable";
  return value.replaceAll("_", " ");
}

export function fmtTitle(value: string | null | undefined): string {
  if (isMissing(value) || value === "") return "Unavailable";
  return value
    .replaceAll("_", " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function fmtBool(
  value: boolean | null | undefined,
  yes = "Yes",
  no = "No",
): string {
  if (isMissing(value)) return "Unavailable";
  return value ? yes : no;
}

export function fmtLapTime(seconds: number | null | undefined): string {
  if (isMissing(seconds) || !Number.isFinite(seconds)) return "—";
  if (seconds >= 60) {
    const mins = Math.floor(seconds / 60);
    const rem = (seconds - mins * 60).toFixed(3).padStart(6, "0");
    return `${mins}:${rem}`;
  }
  return `${seconds.toFixed(3)}s`;
}

export function fmtClockMs(ms: number | null | undefined): string {
  if (isMissing(ms) || !Number.isFinite(ms)) return "—";
  const totalSec = Math.floor(ms / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  const tenths = Math.floor((ms % 1000) / 100);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

export function fmtShortHash(hash: string | null | undefined, chars = 10): string {
  if (!hash) return "—";
  return hash.length <= chars ? hash : `${hash.slice(0, chars)}…`;
}

export function fmtOperator(op: GateOperator): string {
  const map: Record<GateOperator, string> = {
    ge: "≥",
    le: "≤",
    gt: ">",
  };
  return map[op];
}

export interface CompoundStyle {
  letter: string;
  label: string;
  hex: string;
  className: string;
}

export const COMPOUND_STYLES: Record<TyreCompound, CompoundStyle> = {
  soft: { letter: "S", label: "Soft", hex: "#FF2A2A", className: "compound-soft" },
  medium: { letter: "M", label: "Medium", hex: "#FFD100", className: "compound-medium" },
  hard: { letter: "H", label: "Hard", hex: "#F2F4F8", className: "compound-hard" },
  intermediate: {
    letter: "I",
    label: "Intermediate",
    hex: "#2ECC71",
    className: "compound-intermediate",
  },
  wet: { letter: "W", label: "Wet", hex: "#0094FF", className: "compound-wet" },
  unknown: { letter: "?", label: "Unknown", hex: "#7A869A", className: "compound-unknown" },
};

export function getCompoundStyle(compound: TyreCompound | null | undefined): CompoundStyle {
  if (!compound) return COMPOUND_STYLES.unknown;
  return COMPOUND_STYLES[compound] ?? COMPOUND_STYLES.unknown;
}

export function fmtTrackCondition(cond: TelemetryTrackCondition | null | undefined): string {
  if (!cond) return "UNAVAILABLE";
  const map: Record<TelemetryTrackCondition, string> = {
    green: "GREEN FLAG · TRACK CLEAR",
    yellow: "YELLOW FLAG · CAUTION",
    safety_car: "SAFETY CAR DEPLOYED",
    virtual_safety_car: "VIRTUAL SAFETY CAR",
    red: "RED FLAG · SUSPENDED",
    unknown: "CONDITION UNKNOWN",
  };
  return map[cond];
}

export function getStatusTone(
  status: ObservationStatus,
): "good" | "warn" | "bad" | "neutral" {
  if (status === "current") return "good";
  if (status === "stale") return "warn";
  if (status === "conflict" || status === "unusable") return "bad";
  return "neutral";
}
