import type * as echarts from "echarts";
import { useMemo } from "react";
import { useChartTheme } from "../hooks/useChartTheme";
import type { ExplainedAlternative } from "../types/dashboard";
import { fmtPercent } from "../utils/format";
import { EChartWrapper } from "./EChartWrapper";

interface PairedOutcomeChartProps {
  alternatives: ExplainedAlternative[];
  height?: number;
  onSelect?: (alternativeId: string) => void;
}

export function PairedOutcomeChart({
  alternatives,
  height = 220,
  onSelect,
}: PairedOutcomeChartProps) {
  const { tokens, showGrid, animate } = useChartTheme();

  const pairedAlts = useMemo(
    () => alternatives.filter((a) => a.paired_positions !== null).slice(0, 12),
    [alternatives],
  );

  const option = useMemo<echarts.EChartsCoreOption>(() => {
    return {
      backgroundColor: "transparent",
      animation: animate,
      animationDuration: animate ? 340 : 0,
      legend: {
        top: 4,
        right: 68,
        textStyle: { color: tokens.textMuted, fontSize: 10 },
      },
      grid: { top: 32, right: 24, bottom: 26, left: 154 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: tokens.tooltipBg,
        borderColor: tokens.tooltipBorder,
        textStyle: { color: tokens.tooltipText, fontSize: 11, fontFamily: "monospace" },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const alt = pairedAlts[first?.dataIndex ?? 0];
          const p = alt?.paired_positions;
          if (!alt || !p) return "";
          return [
            `<strong>${alt.alternative_id}</strong> (${p.position_gain.sample_count} paired trials)`,
            `Improved: ${p.improved_count} (${fmtPercent(p.improvement_probability)})`,
            `Unchanged: ${p.unchanged_count} (${fmtPercent(p.unchanged_probability)})`,
            `Deteriorated: ${p.deteriorated_count} (${fmtPercent(p.deterioration_probability)})`,
          ].join("<br/>");
        },
      },
      xAxis: {
        type: "value",
        min: 0,
        max: 100,
        axisLabel: { color: tokens.textMuted, fontSize: 10, formatter: "{value}%" },
        splitLine: { show: showGrid, lineStyle: { color: tokens.gridLine } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: pairedAlts.map((a) => a.alternative_id),
        axisLabel: {
          color: tokens.textPrimary,
          fontSize: 10.5,
          fontFamily: "monospace",
          width: 140,
          overflow: "truncate",
        },
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
      },
      series: [
        {
          name: "Improved",
          type: "bar",
          stack: "paired",
          barMaxWidth: 16,
          itemStyle: { color: tokens.goodColor },
          data: pairedAlts.map((a) =>
            Number(((a.paired_positions?.improvement_probability ?? 0) * 100).toFixed(1)),
          ),
        },
        {
          name: "Unchanged",
          type: "bar",
          stack: "paired",
          barMaxWidth: 16,
          itemStyle: { color: tokens.neutralColor },
          data: pairedAlts.map((a) =>
            Number(((a.paired_positions?.unchanged_probability ?? 0) * 100).toFixed(1)),
          ),
        },
        {
          name: "Deteriorated",
          type: "bar",
          stack: "paired",
          barMaxWidth: 16,
          itemStyle: { color: tokens.badColor },
          data: pairedAlts.map((a) =>
            Number(((a.paired_positions?.deterioration_probability ?? 0) * 100).toFixed(1)),
          ),
        },
      ],
    };
  }, [pairedAlts, tokens, showGrid, animate]);

  if (pairedAlts.length === 0) {
    return (
      <div className="state-banner">
        <strong>Baseline-only evaluation</strong>
        <p className="text-muted">No non-baseline paired strategy comparisons were evaluated.</p>
      </div>
    );
  }

  return (
    <EChartWrapper
      option={option}
      height={Math.max(height, 74 + pairedAlts.length * 28)}
      title="Paired Strategy Outcome Frequencies vs. Baseline"
      ariaLabel="Stacked paired outcome chart comparing improved, unchanged, and deteriorated trials"
      onItemClick={
        onSelect
          ? ({ dataIndex }) => {
              if (dataIndex !== undefined && pairedAlts[dataIndex]) {
                onSelect(pairedAlts[dataIndex].alternative_id);
              }
            }
          : undefined
      }
    />
  );
}
