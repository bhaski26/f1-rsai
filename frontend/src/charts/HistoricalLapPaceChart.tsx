import type * as echarts from "echarts";
import { useMemo } from "react";
import { useChartTheme } from "../hooks/useChartTheme";
import type { HistoricalDriver, HistoricalLap } from "../types/historical";
import { fmtLapTime } from "../utils/format";
import { EChartWrapper } from "./EChartWrapper";

const SERIES_COLORS = ["#e10600", "#14d8c8", "#f7c927", "#b370ff", "#16df78", "#38bdf8"];

interface HistoricalLapPaceChartProps {
  laps: HistoricalLap[];
  drivers: HistoricalDriver[];
  selectedDriverIds: string[];
  excludeInaccurate: boolean;
  excludePitLaps: boolean;
  height?: number;
}

export function HistoricalLapPaceChart({
  laps,
  drivers,
  selectedDriverIds,
  excludeInaccurate,
  excludePitLaps,
  height = 300,
}: HistoricalLapPaceChartProps) {
  const { tokens, showGrid, animate } = useChartTheme();

  const option = useMemo<echarts.EChartsCoreOption>(() => {
    const drvMap = new Map(drivers.map((d) => [d.driver_id, d]));

    const series = selectedDriverIds.map((driverId, idx) => {
      const info = drvMap.get(driverId);
      const label = info?.abbreviation
        ? `${info.abbreviation} (#${info.driver_number})`
        : driverId;

      const driverLaps = laps
        .filter((l) => l.driver_id === driverId && l.lap_time_seconds !== null)
        .filter((l) => (excludeInaccurate ? l.is_accurate !== false : true))
        .filter((l) =>
          excludePitLaps ? l.pit_in_seconds === null && l.pit_out_seconds === null : true,
        )
        .sort((a, b) => a.lap_number - b.lap_number);

      return {
        name: label,
        type: "line",
        smooth: false,
        symbolSize: 5,
        lineStyle: { width: 2, color: SERIES_COLORS[idx % SERIES_COLORS.length] },
        itemStyle: { color: SERIES_COLORS[idx % SERIES_COLORS.length] },
        data: driverLaps.map((l) => [l.lap_number, Number(l.lap_time_seconds!.toFixed(3)), l.compound]),
      };
    });

    return {
      backgroundColor: "transparent",
      animation: animate,
      animationDuration: animate ? 350 : 0,
      legend: {
        top: 4,
        left: 12,
        textStyle: { color: tokens.textPrimary, fontSize: 11, fontFamily: "monospace" },
      },
      dataZoom: [
        { type: "inside", xAxisIndex: 0 },
        {
          type: "slider",
          xAxisIndex: 0,
          height: 18,
          bottom: 4,
          borderColor: tokens.axisLine,
          textStyle: { color: tokens.textMuted, fontSize: 10 },
        },
      ],
      grid: { top: 58, right: 24, bottom: 64, left: 72 },
      tooltip: {
        trigger: "axis",
        backgroundColor: tokens.tooltipBg,
        borderColor: tokens.tooltipBorder,
        textStyle: { color: tokens.tooltipText, fontSize: 11, fontFamily: "monospace" },
        formatter: (params: unknown) => {
          const items = (Array.isArray(params) ? params : [params]) as Array<{
            seriesName?: string;
            value?: [number, number, string];
            color?: string;
          }>;
          const lapNum = items[0]?.value?.[0];
          const lines = [`<strong>Lap ${lapNum ?? "—"}</strong>`];
          for (const it of items) {
            if (!it.value) continue;
            lines.push(
              `<span style="color:${it.color}">●</span> ${it.seriesName}: <strong>${fmtLapTime(it.value[1])}</strong> (${String(it.value[2]).toUpperCase()})`,
            );
          }
          return lines.join("<br/>");
        },
      },
      xAxis: {
        type: "value",
        name: "Race Lap",
        minInterval: 1,
        nameLocation: "middle",
        nameGap: 20,
        nameTextStyle: { color: tokens.textMuted, fontSize: 10 },
        axisLabel: { color: tokens.textMuted, fontSize: 10, formatter: "L{value}" },
        splitLine: { show: showGrid, lineStyle: { color: tokens.gridLine } },
      },
      yAxis: {
        type: "value",
        scale: true,
        name: "Lap Time (s)",
        nameGap: 14,
        nameTextStyle: { color: tokens.textMuted, fontSize: 10 },
        axisLabel: {
          color: tokens.textMuted,
          fontSize: 10,
          formatter: (val: number) => fmtLapTime(val),
        },
        splitLine: { show: showGrid, lineStyle: { color: tokens.gridLine } },
      },
      series,
    };
  }, [laps, drivers, selectedDriverIds, excludeInaccurate, excludePitLaps, tokens, showGrid, animate]);

  return (
    <EChartWrapper
      option={option}
      height={height}
      title="Recorded Historical Lap-Time Progression"
      ariaLabel="Interactive historical lap-time progression chart across selected drivers"
    />
  );
}
