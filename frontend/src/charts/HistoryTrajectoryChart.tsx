import type * as echarts from "echarts";
import { useMemo } from "react";
import { useChartTheme } from "../hooks/useChartTheme";
import type { DashboardFrame } from "../types/dashboard";
import { fmtClockMs, fmtNumber, fmtSigned } from "../utils/format";
import { EChartWrapper } from "./EChartWrapper";

interface HistoryTrajectoryChartProps {
  frames: DashboardFrame[];
  activeCutoffMs: number | null;
  height?: number;
  onSelectCutoff?: (index: number) => void;
}

export function HistoryTrajectoryChart({
  frames,
  activeCutoffMs,
  height = 230,
  onSelectCutoff,
}: HistoryTrajectoryChartProps) {
  const { tokens, showGrid, animate } = useChartTheme();

  const option = useMemo<echarts.EChartsCoreOption>(() => {
    const labels = frames.map(
      (f) => `#${f.record.sequence} (${fmtClockMs(f.decision_cutoff_ms)})`,
    );
    const meanPos = frames.map((f) => {
      const e = f.record.report.explanation;
      const best = e.alternatives.find(
        (a) => a.alternative_id === e.recommended_alternative_id,
      );
      return Number((best?.outcomes.position.mean ?? 0).toFixed(2));
    });
    const riskGain = frames.map((f) => {
      const e = f.record.report.explanation;
      const best = e.alternatives.find(
        (a) => a.alternative_id === e.recommended_alternative_id,
      );
      return Number((best?.risk_adjusted_gain ?? 0).toFixed(2));
    });

    return {
      backgroundColor: "transparent",
      animation: animate,
      animationDuration: animate ? 340 : 0,
      legend: {
        top: 4,
        right: 68,
        textStyle: { color: tokens.textMuted, fontSize: 10 },
      },
      grid: { top: 34, right: 54, bottom: 30, left: 52 },
      tooltip: {
        trigger: "axis",
        backgroundColor: tokens.tooltipBg,
        borderColor: tokens.tooltipBorder,
        textStyle: { color: tokens.tooltipText, fontSize: 11, fontFamily: "monospace" },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const f = frames[first?.dataIndex ?? 0];
          if (!f) return "";
          const e = f.record.report.explanation;
          const s = f.record.report.sensitivity;
          const best = e.alternatives.find(
            (a) => a.alternative_id === e.recommended_alternative_id,
          );
          return [
            `<strong>Decision #${f.record.sequence} · ${fmtClockMs(f.decision_cutoff_ms)}</strong>`,
            `Reference Call: ${e.recommended_alternative_id}`,
            `Robust Call: ${s ? s.robust_recommendation_id : "Not evaluated"}`,
            `Mean Pos: P${fmtNumber(best?.outcomes.position.mean)} · Risk-Adj Gain: ${fmtSigned(best?.risk_adjusted_gain)}`,
          ].join("<br/>");
        },
      },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: tokens.textMuted, fontSize: 10, fontFamily: "monospace" },
        axisLine: { lineStyle: { color: tokens.axisLine } },
      },
      yAxis: [
        {
          type: "value",
          name: "Mean Pos",
          inverse: true,
          min: 1,
          nameTextStyle: { color: tokens.goodColor, fontSize: 10 },
          axisLabel: { color: tokens.goodColor, fontSize: 10, formatter: "P{value}" },
          splitLine: { show: showGrid, lineStyle: { color: tokens.gridLine } },
        },
        {
          type: "value",
          name: "Risk-Adj Gain",
          nameTextStyle: { color: tokens.refColor, fontSize: 10 },
          axisLabel: { color: tokens.refColor, fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "Ref Mean Pos",
          type: "line",
          yAxisIndex: 0,
          smooth: false,
          symbolSize: 8,
          lineStyle: { color: tokens.goodColor, width: 2.5 },
          itemStyle: {
            color: (p: { dataIndex: number }) =>
              frames[p.dataIndex]?.decision_cutoff_ms === activeCutoffMs
                ? tokens.textPrimary
                : tokens.goodColor,
          },
          data: meanPos,
        },
        {
          name: "Ref Risk-Adj Gain",
          type: "bar",
          yAxisIndex: 1,
          barMaxWidth: 24,
          itemStyle: { color: tokens.refColor, opacity: 0.65, borderRadius: [3, 3, 0, 0] },
          data: riskGain,
        },
      ],
    };
  }, [frames, activeCutoffMs, tokens, showGrid, animate]);

  return (
    <EChartWrapper
      option={option}
      height={height}
      title="Decision History Trajectory (Mean Finishing Position & Risk-Adjusted Gain)"
      ariaLabel="Decision history trajectory across verified cutoffs"
      onItemClick={
        onSelectCutoff
          ? ({ dataIndex }) => {
              if (dataIndex !== undefined) onSelectCutoff(dataIndex);
            }
          : undefined
      }
    />
  );
}
