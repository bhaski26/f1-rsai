import type * as echarts from "echarts";
import { useMemo } from "react";
import { useChartTheme } from "../hooks/useChartTheme";
import type { CaseReport } from "../types/dashboard";
import { fmtPercent, fmtPretty, fmtSigned } from "../utils/format";
import { EChartWrapper } from "./EChartWrapper";

interface SensitivityMatrixChartProps {
  scenarios: CaseReport[];
  policies: CaseReport[];
  referenceRecommendationId: string;
  height?: number;
  onSelectCase?: (caseId: string) => void;
}

export function SensitivityMatrixChart({
  scenarios,
  policies,
  referenceRecommendationId,
  height = 240,
  onSelectCase,
}: SensitivityMatrixChartProps) {
  const { tokens, showGrid, animate } = useChartTheme();

  const combined = useMemo(
    () => [
      ...scenarios.map((c) => ({ ...c, kind: "SCEN" as const })),
      ...policies.map((c) => ({ ...c, kind: "POL" as const })),
    ],
    [scenarios, policies],
  );

  const option = useMemo<echarts.EChartsCoreOption>(() => {
    return {
      backgroundColor: "transparent",
      animation: animate,
      animationDuration: animate ? 340 : 0,
      grid: { top: 28, right: 86, bottom: 28, left: 168 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: tokens.tooltipBg,
        borderColor: tokens.tooltipBorder,
        textStyle: { color: tokens.tooltipText, fontSize: 11, fontFamily: "monospace" },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const item = combined[first?.dataIndex ?? 0];
          if (!item) return "";
          const flipped = item.recommendation_id !== referenceRecommendationId;
          const shifts = item.changes.length
            ? item.changes
                .map((ch) => `${fmtPretty(ch.parameter)}: ${ch.reference} → ${ch.case}`)
                .join("<br/>")
            : "Reference baseline configuration";
          return [
            `<strong>[${item.kind}] ${item.case_id}</strong>`,
            `Recommended: <strong>${item.recommendation_id}</strong>${flipped ? ` <span style="color:${tokens.warnColor}">(FLIP)</span>` : ""}`,
            `Ref Eligible: ${item.reference_eligible ? "PASS" : "FAIL"} · Ref Finish: ${fmtPercent(item.reference_finish_probability)}`,
            `Ref Pos Gain: ${fmtSigned(item.reference_position_gain)} · Risk-Adj Gain: ${fmtSigned(item.reference_risk_adjusted_gain)}`,
            `<span style="color:${tokens.textMuted}">${shifts}</span>`,
          ].join("<br/>");
        },
      },
      xAxis: {
        type: "value",
        name: "Original Reference Risk-Adjusted Gain",
        nameLocation: "middle",
        nameGap: 18,
        nameTextStyle: { color: tokens.textMuted, fontSize: 10 },
        axisLabel: { color: tokens.textMuted, fontSize: 10 },
        splitLine: { show: showGrid, lineStyle: { color: tokens.gridLine } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: combined.map((c) => `[${c.kind}] ${c.case_id}`),
        axisLabel: {
          color: tokens.textPrimary,
          fontSize: 10.5,
          fontFamily: "monospace",
          width: 154,
          overflow: "truncate",
        },
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
      },
      series: [
        {
          name: "Risk-Adjusted Gain",
          type: "bar",
          barMaxWidth: 16,
          data: combined.map((c) => ({
            value: Number(c.reference_risk_adjusted_gain.toFixed(3)),
            itemStyle: {
              color: c.reference_eligible ? tokens.goodColor : tokens.badColor,
              borderRadius: 3,
            },
          })),
          label: {
            show: true,
            position: "right",
            fontSize: 10,
            fontFamily: "monospace",
            formatter: (p: { dataIndex: number; value: number }) => {
              const item = combined[p.dataIndex];
              const flip =
                item && item.recommendation_id !== referenceRecommendationId ? " FLIP" : "";
              return `${fmtSigned(p.value, 2)}${flip}`;
            },
            color: (p: { dataIndex: number }) => {
              const item = combined[p.dataIndex];
              return item && item.recommendation_id !== referenceRecommendationId
                ? tokens.warnColor
                : tokens.textPrimary;
            },
          },
        },
      ],
    };
  }, [combined, referenceRecommendationId, tokens, showGrid, animate]);

  return (
    <EChartWrapper
      option={option}
      height={Math.max(height, 68 + combined.length * 30)}
      title="Scenario & Policy Stress Impact on Original Reference Call"
      ariaLabel="Scenario and policy sensitivity impact chart"
      onItemClick={
        onSelectCase
          ? ({ dataIndex }) => {
              if (dataIndex !== undefined && combined[dataIndex]) {
                onSelectCase(combined[dataIndex].case_id);
              }
            }
          : undefined
      }
    />
  );
}
