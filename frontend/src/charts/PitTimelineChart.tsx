import type {
  DashboardDriverRow,
  ExplainedAlternative,
} from "../types/dashboard";
import { fmtNumber, getCompoundStyle } from "../utils/format";

interface PitTimelineChartProps {
  alternatives: ExplainedAlternative[];
  driver: DashboardDriverRow | undefined;
  scheduledLaps: number;
  referenceId: string;
  robustId: string | null;
  selectedId: string | null;
  onSelect?: (alternativeId: string) => void;
}

export function PitTimelineChart({
  alternatives,
  driver,
  scheduledLaps,
  referenceId,
  robustId,
  selectedId,
  onSelect,
}: PitTimelineChartProps) {
  const shown = alternatives.slice(0, 10);
  const completed = driver?.completed_laps ?? 0;
  const obsCompound = driver?.compound ?? null;
  const obsAge = driver?.tyre_age_laps ?? null;

  const width = 560;
  const labelW = 148;
  const rightPad = 14;
  const trackW = width - labelW - rightPad;
  const topPad = 24;
  const rowH = 30;
  const botPad = 20;
  const height = Math.max(130, topPad + shown.length * rowH + botPad);

  const xLap = (lap: number) => labelW + (lap / Math.max(1, scheduledLaps)) * trackW;
  const step = scheduledLaps <= 12 ? 1 : scheduledLaps <= 30 ? 5 : 10;
  const ticks: number[] = [];
  for (let lap = 0; lap <= scheduledLaps; lap += step) ticks.push(lap);
  if (ticks[ticks.length - 1] !== scheduledLaps) ticks.push(scheduledLaps);

  return (
    <div
      className="chart-container"
      style={{ padding: 8, overflowX: "auto" }}
      role="img"
      aria-label="Pit-stop strategy stint timelines"
    >
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", display: "block" }}>
        {ticks.map((lap) => {
          const x = xLap(lap);
          return (
            <g key={lap}>
              <line
                x1={x}
                y1={topPad - 4}
                x2={x}
                y2={height - botPad}
                stroke="#22293a"
                strokeWidth={1}
              />
              <text
                x={x}
                y={topPad - 8}
                fill="#7f8da6"
                fontSize={9}
                fontFamily="monospace"
                textAnchor="middle"
              >
                L{lap}
              </text>
            </g>
          );
        })}

        {shown.map((alt, idx) => {
          const y0 = topPad + idx * rowH;
          const barY = y0 + 7;
          const barH = 16;
          const isSel = alt.alternative_id === selectedId;
          const isRef = alt.alternative_id === referenceId;
          const isRob = alt.alternative_id === robustId;

          const stintStart =
            obsAge !== null && completed > 0 ? Math.max(0, completed - obsAge) : 0;
          const obsStyle = getCompoundStyle(obsCompound);

          // Build planned segments after completed lap
          const segments: Array<{
            start: number;
            end: number;
            compound: typeof obsCompound;
            planned: boolean;
          }> = [];
          let cursor = completed;
          let curCompound = obsCompound;
          for (const stop of alt.initial_remaining_plan) {
            const pitLap = Math.min(scheduledLaps, Math.max(cursor, stop.pit_lap));
            if (pitLap > cursor) {
              segments.push({ start: cursor, end: pitLap, compound: curCompound, planned: false });
            }
            cursor = pitLap;
            curCompound = stop.compound;
          }
          if (scheduledLaps > cursor) {
            segments.push({
              start: cursor,
              end: scheduledLaps,
              compound: curCompound,
              planned: alt.initial_remaining_plan.length > 0,
            });
          }

          return (
            <g
              key={alt.alternative_id}
              style={{ cursor: onSelect ? "pointer" : "default" }}
              onClick={() => onSelect?.(alt.alternative_id)}
            >
              <rect
                x={2}
                y={y0 + 1}
                width={width - 4}
                height={rowH - 2}
                rx={4}
                fill={isSel ? "rgba(20, 216, 200, 0.12)" : "transparent"}
              />
              {isSel && (
                <rect x={2} y={y0 + 1} width={3} height={rowH - 2} fill="#14d8c8" />
              )}
              <text
                x={10}
                y={y0 + 18}
                fill={isRef ? "#ff4f5a" : isRob ? "#b370ff" : "#c5cedd"}
                fontSize={10}
                fontFamily="monospace"
                fontWeight={isSel || isRef ? 700 : 500}
              >
                {alt.alternative_id.length > 18
                  ? `${alt.alternative_id.slice(0, 17)}…`
                  : alt.alternative_id}
              </text>

              <rect
                x={labelW}
                y={barY}
                width={trackW}
                height={barH}
                rx={3}
                fill="#131722"
                stroke="#22293a"
                strokeWidth={1}
              />

              {completed > 0 && stintStart > 0 && (
                <rect
                  x={xLap(0)}
                  y={barY}
                  width={Math.max(2, xLap(stintStart) - xLap(0))}
                  height={barH}
                  rx={2}
                  fill="#293247"
                />
              )}

              {completed > 0 && (
                <>
                  <rect
                    x={xLap(stintStart)}
                    y={barY}
                    width={Math.max(2, xLap(completed) - xLap(stintStart))}
                    height={barH}
                    rx={2}
                    fill={obsStyle.hex}
                    opacity={0.9}
                  />
                  {xLap(completed) - xLap(stintStart) >= 24 && (
                    <text
                      x={xLap(stintStart) + (xLap(completed) - xLap(stintStart)) / 2}
                      y={barY + 11.5}
                      fill="#090b10"
                      fontSize={9}
                      fontFamily="monospace"
                      fontWeight={900}
                      textAnchor="middle"
                    >
                      {obsStyle.letter}
                      {obsAge !== null ? `·${obsAge}L` : ""}
                    </text>
                  )}
                </>
              )}

              {segments.map((seg, segIdx) => {
                const style = getCompoundStyle(seg.compound);
                const segW = Math.max(2, xLap(seg.end) - xLap(seg.start));
                return (
                  <g key={segIdx}>
                    <rect
                      x={xLap(seg.start)}
                      y={barY + 1}
                      width={segW}
                      height={barH - 2}
                      rx={2}
                      fill={style.hex}
                      fillOpacity={seg.planned ? 0.34 : 0.18}
                      stroke={style.hex}
                      strokeWidth={1}
                      strokeDasharray="3 2"
                    />
                    {segW >= 32 && (
                      <text
                        x={xLap(seg.start) + segW / 2}
                        y={barY + 11.5}
                        fill="#f4f7fb"
                        fontSize={9}
                        fontFamily="monospace"
                        fontWeight={700}
                        textAnchor="middle"
                      >
                        {seg.planned ? `${style.letter} PLAN` : `${style.letter} CONT`}
                      </text>
                    )}
                  </g>
                );
              })}

              {alt.initial_remaining_plan.map((stop, sIdx) => {
                const px = xLap(Math.min(scheduledLaps, stop.pit_lap));
                const style = getCompoundStyle(stop.compound);
                return (
                  <g key={sIdx}>
                    <line
                      x1={px}
                      y1={barY - 3}
                      x2={px}
                      y2={barY + barH + 3}
                      stroke={style.hex}
                      strokeWidth={2}
                    />
                    <circle
                      cx={px}
                      cy={barY + barH / 2}
                      r={4}
                      fill="#090b10"
                      stroke={style.hex}
                      strokeWidth={2}
                    >
                      <title>{`Planned stop Lap ${stop.pit_lap} → ${style.label} (${stop.tyre_set_id})`}</title>
                    </circle>
                  </g>
                );
              })}

              {alt.initial_remaining_plan.length === 0 && alt.outcomes.first_future_stop_lap && (
                <polygon
                  points={`${xLap(alt.outcomes.first_future_stop_lap.mean)},${barY + 2} ${xLap(alt.outcomes.first_future_stop_lap.mean) + 5},${barY + 8} ${xLap(alt.outcomes.first_future_stop_lap.mean)},${barY + 14} ${xLap(alt.outcomes.first_future_stop_lap.mean) - 5},${barY + 8}`}
                  fill="#f7c927"
                >
                  <title>{`Adaptive sampled first stop: mean Lap ${fmtNumber(alt.outcomes.first_future_stop_lap.mean, 1)}`}</title>
                </polygon>
              )}
            </g>
          );
        })}

        {completed > 0 && (
          <g>
            <line
              x1={xLap(completed)}
              y1={topPad - 2}
              x2={xLap(completed)}
              y2={height - botPad}
              stroke="#14d8c8"
              strokeWidth={1.5}
              strokeDasharray="4 3"
            />
            <text
              x={xLap(completed)}
              y={height - 5}
              fill="#14d8c8"
              fontSize={9}
              fontFamily="monospace"
              fontWeight={800}
              textAnchor="middle"
            >
              CUTOFF L{completed}
            </text>
          </g>
        )}
      </svg>
    </div>
  );
}
