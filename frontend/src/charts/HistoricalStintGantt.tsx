import type {
  HistoricalDriver,
  HistoricalResult,
  HistoricalTyreStint,
} from "../types/historical";
import { getCompoundStyle } from "../utils/format";

interface HistoricalStintGanttProps {
  drivers: HistoricalDriver[];
  results: HistoricalResult[];
  stints: HistoricalTyreStint[];
  scheduledLaps: number;
  selectedDriverId: string | null;
  onSelectDriver: (driverId: string) => void;
}

export function HistoricalStintGantt({
  drivers,
  results,
  stints,
  scheduledLaps,
  selectedDriverId,
  onSelectDriver,
}: HistoricalStintGanttProps) {
  const drvMap = new Map(drivers.map((d) => [d.driver_id, d]));
  const orderedIds =
    results.length > 0
      ? results.map((r) => r.driver_id)
      : drivers.map((d) => d.driver_id);

  const width = 760;
  const labelW = 132;
  const rightPad = 18;
  const trackW = width - labelW - rightPad;
  const topPad = 24;
  const rowH = 24;
  const botPad = 12;
  const height = Math.max(160, topPad + orderedIds.length * rowH + botPad);

  const xLap = (lap: number) => labelW + (lap / Math.max(1, scheduledLaps)) * trackW;
  const step = scheduledLaps <= 15 ? 1 : scheduledLaps <= 40 ? 5 : 10;
  const ticks: number[] = [];
  for (let l = 0; l <= scheduledLaps; l += step) ticks.push(l);
  if (ticks[ticks.length - 1] !== scheduledLaps) ticks.push(scheduledLaps);

  return (
    <div
      className="chart-container"
      style={{ padding: 10, overflowX: "auto" }}
      role="img"
      aria-label="Full-field historical tyre stint timeline"
    >
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", display: "block" }}>
        {ticks.map((l) => {
          const x = xLap(l);
          return (
            <g key={l}>
              <line
                x1={x}
                y1={topPad - 4}
                x2={x}
                y2={height - botPad}
                stroke="var(--border-subtle)"
                strokeWidth={1}
              />
              <text
                x={x}
                y={topPad - 8}
                fill="var(--text-muted)"
                fontSize={9}
                fontFamily="monospace"
                textAnchor="middle"
              >
                L{l}
              </text>
            </g>
          );
        })}

        {orderedIds.map((driverId, idx) => {
          const y0 = topPad + idx * rowH;
          const barY = y0 + 4;
          const barH = 16;
          const info = drvMap.get(driverId);
          const res = results.find((r) => r.driver_id === driverId);
          const drvStints = stints
            .filter((s) => s.driver_id === driverId)
            .sort((a, b) => a.stint_number - b.stint_number);
          const isSel = driverId === selectedDriverId;

          const label = `P${res?.finishing_position ?? "—"} ${info?.abbreviation ?? driverId.slice(0, 3).toUpperCase()}`;

          return (
            <g
              key={driverId}
              style={{ cursor: "pointer" }}
              onClick={() => onSelectDriver(driverId)}
            >
              <rect
                x={2}
                y={y0}
                width={width - 4}
                height={rowH}
                rx={3}
                fill={isSel ? "var(--accent-cyan-soft)" : "transparent"}
              />
              {isSel && <rect x={2} y={y0} width={3} height={rowH} fill="var(--accent-cyan)" />}
              <text
                x={10}
                y={y0 + 15}
                fill={isSel ? "var(--text-primary)" : "var(--text-secondary)"}
                fontSize={10}
                fontFamily="monospace"
                fontWeight={isSel ? 800 : 600}
              >
                {label}
              </text>

              <rect
                x={labelW}
                y={barY}
                width={trackW}
                height={barH}
                rx={2}
                fill="var(--bg-panel)"
                stroke="var(--border-subtle)"
              />

              {drvStints.map((st) => {
                const x1 = xLap(Math.max(0, st.first_lap - 1));
                const x2 = xLap(Math.min(scheduledLaps, st.last_lap));
                const w = Math.max(3, x2 - x1);
                const c = getCompoundStyle(st.compound);
                const darkText = st.compound === "medium" || st.compound === "hard";
                return (
                  <g key={st.stint_number}>
                    <rect
                      x={x1}
                      y={barY + 1}
                      width={Math.max(2, w - 1.5)}
                      height={barH - 2}
                      rx={2}
                      fill={c.hex}
                      opacity={0.92}
                    >
                      <title>{`${info?.abbreviation ?? driverId} · Stint ${st.stint_number}: ${c.label} (L${st.first_lap}–L${st.last_lap}, ${st.stint_length} laps${st.fresh_tyre === true ? ", New" : st.fresh_tyre === false ? ", Used" : ""})`}</title>
                    </rect>
                    {w >= 28 && (
                      <text
                        x={x1 + w / 2}
                        y={barY + 11.5}
                        fill={darkText ? "#090b10" : "#ffffff"}
                        fontSize={8.5}
                        fontFamily="monospace"
                        fontWeight={800}
                        textAnchor="middle"
                      >
                        {c.letter}·{st.stint_length}L
                      </text>
                    )}
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
