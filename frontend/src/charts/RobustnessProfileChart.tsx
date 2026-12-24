import type * as echarts from "echarts";
import { useMemo } from "react";
import { useChartTheme } from "../hooks/useChartTheme";
import type { RobustScoreReport } from "../types/dashboard";
import { fmtNumber, fmtPercent, fmtSigned } from "../utils/format";
import { EChartWrapper } from "./EChartWrapper";

interface RobustnessProfileChartProps {
  ranking: RobustScoreReport[];
  robustId: string;
  height?: number;
  onSelect?: (alternativeId: string) => void;
}

export function RobustnessProfileChart({
  ranking,
  robustId,
  height = 220,
  onSelect,
}: RobustnessProfileChartProps) {
  const shown = useMemo(() => ranking.slice(0, 10), [ranking]);
  const { tokens, showGrid, animate } = useChartTheme();

  const option = useMemo<echarts.EChartsCoreOption>(() => {
    const maxScen = Math.max(1, ...shown.map((r) => r.scenario_count));
    return {
      backgroundColor: "transparent",
      animation: animate,
      animationDuration: animate ? 340 : 0,
      legend: {
        top: 4,
        right: 68,
        textStyle: { color: tokens.textMuted, fontSize: 10 },
      },
      grid: { top: 32, right: 32, bottom: 26, left: 156 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: tokens.tooltipBg,
        borderColor: tokens.tooltipBorder,
        textStyle: { color: tokens.tooltipText, fontSize: 11, fontFamily: "monospace" },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const r = shown[first?.dataIndex ?? 0];
          if (!r) return "";
          return [
            `<strong>${r.alternative_id}</strong>${r.alternative_id === robustId ? ` <span style="color:${tokens.robColor}">(ROBUST PICK)</span>` : ""}`,
            `Eligible Cases: ${r.eligible_scenario_count} / ${r.scenario_count}`,
            `Ranked #1 Cases: ${r.winning_scenario_count} / ${r.scenario_count} (unweighted)`,
            `Worst Risk-Adj Gain: ${fmtSigned(r.minimum_risk_adjusted_gain)}`,
            `Pos Gain Range: ${fmtSigned(r.minimum_expected_position_gain)} to ${fmtSigned(r.maximum_expected_position_gain)}`,
            `Min Finish: ${fmtPercent(r.minimum_finish_probability)} · Max Deterioration: ${fmtPercent(r.maximum_deterioration_probability)}`,
            `Max Eligible Regret: ${fmtNumber(r.maximum_eligible_regret)}`,
          ].join("<br/>");
        },
      },
      xAxis: {
        type: "value",
        min: 0,
        max: maxScen,
        minInterval: 1,
        name: "Unweighted Stress-Case Count",
        nameLocation: "middle",
        nameGap: 18,
        nameTextStyle: { color: tokens.textMuted, fontSize: 10 },
        axisLabel: { color: tokens.textMuted, fontSize: 10 },
        splitLine: { show: showGrid, lineStyle: { color: tokens.gridLine } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: shown.map((r) => r.alternative_id),
        axisLabel: {
          color: (val: string) => (val === robustId ? tokens.robColor : tokens.textPrimary),
          fontSize: 10.5,
          fontFamily: "monospace",
          width: 142,
          overflow: "truncate",
        },
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
      },
      series: [
        {
          name: "Eligible Cases",
          type: "bar",
          barGap: "-100%",
          barMaxWidth: 16,
          data: shown.map((r) => r.eligible_scenario_count),
          itemStyle: { color: "rgba(20, 216, 200, 0.28)", borderRadius: 3 },
        },
        {
          name: "Ranked First",
          type: "bar",
          barMaxWidth: 16,
          data: shown.map((r) => ({
            value: r.winning_scenario_count,
            itemStyle: {
              color: r.alternative_id === robustId ? tokens.robColor : tokens.goodColor,
              borderRadius: 3,
            },
          })),
        },
      ],
    };
  }, [shown, robustId, tokens, showGrid, animate]);

  return (
    <EChartWrapper
      option={option}
      height={Math.max(height, 74 + shown.length * 28)}
      title="Robustness Profile Across Evaluated Stress Cases"
      ariaLabel="Robustness eligibility and rank-first stress case counts"
      onItemClick={
        onSelect
          ? ({ dataIndex }) => {
              if (dataIndex !== undefined && shown[dataIndex]) {
                onSelect(shown[dataIndex].alternative_id);
              }
            }
          : undefined
      }
    />
  );
}
