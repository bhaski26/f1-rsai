import type * as echarts from "echarts";
import { useMemo } from "react";
import { useChartTheme } from "../hooks/useChartTheme";
import type { FactorGain } from "../types/dashboard";
import { fmtPretty, fmtSigned } from "../utils/format";
import { EChartWrapper } from "./EChartWrapper";

interface ClockAttributionChartProps {
  factors: FactorGain[];
  showZeroFactors?: boolean;
  height?: number;
}

export function ClockAttributionChart({
  factors,
  showZeroFactors = false,
  height = 220,
}: ClockAttributionChartProps) {
  const { tokens, showGrid, animate } = useChartTheme();

  const ordered = useMemo(() => {
    const filtered = showZeroFactors
      ? factors
      : factors.filter((f) => Math.abs(f.seconds) > 1e-6);
    const list = filtered.length > 0 ? filtered : factors.slice(0, 6);
    return [...list].sort((a, b) => Math.abs(b.seconds) - Math.abs(a.seconds));
  }, [factors, showZeroFactors]);

  const option = useMemo<echarts.EChartsCoreOption>(() => {
    return {
      backgroundColor: "transparent",
      animation: animate,
      animationDuration: animate ? 340 : 0,
      grid: { top: 28, right: 64, bottom: 28, left: 136 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: tokens.tooltipBg,
        borderColor: tokens.tooltipBorder,
        textStyle: { color: tokens.tooltipText, fontSize: 11, fontFamily: "monospace" },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const item = ordered[first?.dataIndex ?? 0];
          if (!item) return "";
          const dir =
            item.seconds > 0
              ? "Shorter duration for alternative (gain)"
              : item.seconds < 0
                ? "Longer duration for alternative (cost)"
                : "No clock difference";
          return `<strong>${fmtPretty(item.factor)}</strong><br/>Baseline − Alternative: <strong>${fmtSigned(item.seconds, 4)} s</strong><br/><span style="color:${tokens.textMuted}">${dir} · Accounting, not causal proof</span>`;
        },
      },
      xAxis: {
        type: "value",
        name: "Baseline − Alternative (s)  [+ faster]",
        nameLocation: "middle",
        nameGap: 18,
        nameTextStyle: { color: tokens.textMuted, fontSize: 10 },
        axisLabel: { color: tokens.textMuted, fontSize: 10, formatter: "{value}s" },
        splitLine: { show: showGrid, lineStyle: { color: tokens.gridLine } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: ordered.map((f) => fmtPretty(f.factor)),
        axisLabel: { color: tokens.textPrimary, fontSize: 10.5, fontFamily: "monospace" },
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
      },
      series: [
        {
          name: "Clock Delta (s)",
          type: "bar",
          barMaxWidth: 16,
          data: ordered.map((f) => ({
            value: Number(f.seconds.toFixed(4)),
            itemStyle: {
              color: f.seconds >= 0 ? tokens.goodColor : tokens.badColor,
              borderRadius: f.seconds >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3],
            },
          })),
          label: {
            show: true,
            position: "right",
            color: tokens.textPrimary,
            fontSize: 10,
            fontFamily: "monospace",
            formatter: (p: { value: number }) => `${fmtSigned(p.value, 2)}s`,
          },
        },
      ],
    };
  }, [ordered, tokens, showGrid, animate]);

  return (
    <EChartWrapper
      option={option}
      height={Math.max(height, 68 + ordered.length * 26)}
      title="Paired Completed-Distance Clock Accounting (Baseline − Alternative)"
      ariaLabel="Signed horizontal bar chart of race-time clock components"
    />
  );
}
