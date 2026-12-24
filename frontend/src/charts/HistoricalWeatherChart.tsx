import type * as echarts from "echarts";
import { useMemo } from "react";
import { useChartTheme } from "../hooks/useChartTheme";
import type { HistoricalWeatherPoint } from "../types/historical";
import { fmtClockMs } from "../utils/format";
import { EChartWrapper } from "./EChartWrapper";

export function HistoricalWeatherChart({
  weather,
  height = 240,
}: {
  weather: HistoricalWeatherPoint[];
  height?: number;
}) {
  const { tokens, showGrid, animate } = useChartTheme();

  const option = useMemo<echarts.EChartsCoreOption>(() => {
    const labels = weather.map((w) => fmtClockMs(Math.round(w.observation_seconds * 1000)));
    return {
      backgroundColor: "transparent",
      animation: animate,
      animationDuration: animate ? 340 : 0,
      legend: {
        top: 4,
        left: 12,
        textStyle: { color: tokens.textPrimary, fontSize: 10.5 },
      },
      grid: { top: 36, right: 54, bottom: 28, left: 52 },
      tooltip: {
        trigger: "axis",
        backgroundColor: tokens.tooltipBg,
        borderColor: tokens.tooltipBorder,
        textStyle: { color: tokens.tooltipText, fontSize: 11, fontFamily: "monospace" },
      },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: tokens.textMuted, fontSize: 9.5, fontFamily: "monospace" },
        axisLine: { lineStyle: { color: tokens.axisLine } },
      },
      yAxis: [
        {
          type: "value",
          name: "Temp (°C)",
          nameTextStyle: { color: tokens.textMuted, fontSize: 10 },
          axisLabel: { color: tokens.textMuted, fontSize: 10, formatter: "{value}°C" },
          splitLine: { show: showGrid, lineStyle: { color: tokens.gridLine } },
        },
        {
          type: "value",
          name: "Humidity (%)",
          min: 0,
          max: 100,
          nameTextStyle: { color: tokens.textMuted, fontSize: 10 },
          axisLabel: { color: tokens.textMuted, fontSize: 10, formatter: "{value}%" },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "Track Temp (°C)",
          type: "line",
          yAxisIndex: 0,
          showSymbol: false,
          lineStyle: { color: "#e10600", width: 2 },
          data: weather.map((w) => w.track_temperature_celsius),
        },
        {
          name: "Air Temp (°C)",
          type: "line",
          yAxisIndex: 0,
          showSymbol: false,
          lineStyle: { color: "#f7c927", width: 2 },
          data: weather.map((w) => w.air_temperature_celsius),
        },
        {
          name: "Humidity (%)",
          type: "line",
          yAxisIndex: 1,
          showSymbol: false,
          lineStyle: { color: "#0094ff", width: 1.5, type: "dashed" },
          data: weather.map((w) => w.humidity_percent),
        },
      ],
    };
  }, [weather, tokens, showGrid, animate]);

  return (
    <EChartWrapper
      option={option}
      height={height}
      title="Historical Session Weather Telemetry (Track Temp, Air Temp, Humidity)"
      ariaLabel="Historical weather telemetry time series"
    />
  );
}
