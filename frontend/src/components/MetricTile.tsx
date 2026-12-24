interface MetricTileProps {
  label: string;
  value: string;
  sub?: string;
  tone?: "default" | "good" | "bad" | "warn" | "cyan" | "purple";
}

export function MetricTile({ label, value, sub, tone = "default" }: MetricTileProps) {
  const toneCls =
    tone === "good"
      ? "text-good"
      : tone === "bad"
        ? "text-bad"
        : tone === "warn"
          ? "text-warn"
          : tone === "cyan"
            ? "text-cyan"
            : tone === "purple"
              ? "text-purple"
              : "";

  return (
    <div className="metric-tile">
      <div className="metric-tile-label">{label}</div>
      <div className={`metric-tile-value ${toneCls}`}>{value}</div>
      {sub && <div className="metric-tile-sub">{sub}</div>}
    </div>
  );
}
