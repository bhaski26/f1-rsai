import type * as echarts from "echarts";
import { useMemo } from "react";
import { useChartTheme } from "../hooks/useChartTheme";
import type { ExplainedAlternative } from "../types/dashboard";
import { fmtNumber, fmtPercent, fmtSigned } from "../utils/format";
import { EChartWrapper } from "./EChartWrapper";

interface PositionRangeChartProps {
  alternatives: ExplainedAlternative[];
  referenceId: string;
  robustId: string | null;
  selectedId: string | null;
  fieldSize: number;
  height?: number;
  onSelect?: (alternativeId: string) => void;
}

export function PositionRangeChart({
  alternatives,
  referenceId,
  robustId,
  selectedId,
  fieldSize,
  height = 240,
  onSelect,
}: PositionRangeChartProps) {
  const shown = useMemo(() => alternatives.slice(0, 14), [alternatives]);
  const { tokens, showGrid, animate } = useChartTheme();

  const option = useMemo<echarts.EChartsCoreOption>(() => {
    const maxPos = Math.max(
      3,
      fieldSize,
      Math.ceil(Math.max(...shown.map((a) => a.outcomes.position.p95))),
    );

    const categories = shown.map((a) => `#${a.rank} ${a.alternative_id}`);
    const rangeData = shown.map((a, idx) => [
      idx,
      a.outcomes.position.p05,
      a.outcomes.position.p50,
      a.outcomes.position.p95,
      a.outcomes.position.mean,
      a.outcomes.position.standard_error ?? 0,
      a.alternative_id === referenceId
        ? 1
        : a.alternative_id === robustId
          ? 2
          : a.eligible
            ? 3
            : 4,
      a.alternative_id === selectedId ? 1 : 0,
    ]);

    return {
      backgroundColor: "transparent",
      animation: animate,
      animationDuration: animate ? 360 : 0,
      animationEasing: "cubicOut",
      grid: { top: 28, right: 32, bottom: 32, left: 168, containLabel: false },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: tokens.tooltipBg,
        borderColor: tokens.tooltipBorder,
        textStyle: { color: tokens.tooltipText, fontSize: 11, fontFamily: "monospace" },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const idx = first?.dataIndex ?? 0;
          const alt = shown[idx];
          if (!alt) return "";
          const p = alt.outcomes.position;
          return [
            `<strong>${alt.alternative_id}</strong> (Rank #${alt.rank})`,
            `Policy: ${alt.eligible ? "Eligible" : "Rejected"} · Risk-Adj: ${fmtSigned(alt.risk_adjusted_gain)}`,
            `Mean Pos: P${fmtNumber(p.mean)} (±${fmtNumber(p.standard_error, 3)} SE)`,
            `Empirical P05 / P50 / P95: P${fmtNumber(p.p05, 1)} / P${fmtNumber(p.p50, 1)} / P${fmtNumber(p.p95, 1)}`,
            `Win: ${fmtPercent(alt.outcomes.win_probability)} · Podium: ${fmtPercent(alt.outcomes.podium_probability)} · Finish: ${fmtPercent(alt.outcomes.finish_probability)}`,
            `<span style="color:${tokens.textMuted}">Empirical range (${p.sample_count} trials), not a calibrated interval</span>`,
          ].join("<br/>");
        },
      },
      xAxis: {
        type: "value",
        min: 1,
        max: maxPos,
        minInterval: 1,
        name: "Finishing Position (P1 = Better)",
        nameLocation: "middle",
        nameGap: 20,
        nameTextStyle: { color: tokens.textMuted, fontSize: 10 },
        axisLabel: { color: tokens.textMuted, fontSize: 10, formatter: "P{value}" },
        splitLine: { show: showGrid, lineStyle: { color: tokens.gridLine } },
        axisLine: { lineStyle: { color: tokens.axisLine } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: categories,
        axisLabel: {
          color: (val: string) =>
            selectedId && val.includes(selectedId) ? tokens.textPrimary : tokens.textMuted,
          fontSize: 10.5,
          fontFamily: "monospace",
          width: 152,
          overflow: "truncate",
        },
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
      },
      series: [
        {
          name: "Empirical P05–P95 Range",
          type: "custom",
          renderItem: (
            _params: unknown,
            api: {
              value: (idx: number) => number;
              coord: (val: [number, number]) => [number, number];
            },
          ) => {
            const idx = api.value(0);
            const p05 = api.value(1);
            const p50 = api.value(2);
            const p95 = api.value(3);
            const mean = api.value(4);
            const se = api.value(5);
            const role = api.value(6);
            const isSel = api.value(7) === 1;

            const c05 = api.coord([p05, idx]);
            const c50 = api.coord([p50, idx]);
            const c95 = api.coord([p95, idx]);
            const cMean = api.coord([mean, idx]);
            const cLo = api.coord([Math.max(1, mean - se), idx]);
            const cHi = api.coord([Math.min(maxPos, mean + se), idx]);

            const color =
              role === 1
                ? tokens.refColor
                : role === 2
                  ? tokens.robColor
                  : role === 3
                    ? tokens.goodColor
                    : tokens.neutralColor;

            const children: unknown[] = [];

            if (se > 0) {
              children.push({
                type: "rect",
                shape: {
                  x: cLo[0],
                  y: cMean[1] - 7,
                  width: Math.max(2, cHi[0] - cLo[0]),
                  height: 14,
                  r: 2,
                },
                style: { fill: "rgba(247, 201, 39, 0.25)" },
              });
            }

            if (Math.abs(c95[0] - c05[0]) >= 3) {
              children.push(
                {
                  type: "line",
                  shape: { x1: c05[0], y1: c50[1], x2: c95[0], y2: c50[1] },
                  style: { stroke: color, lineWidth: isSel ? 6 : 4.5, lineCap: "round" },
                },
                {
                  type: "line",
                  shape: { x1: c05[0], y1: c50[1] - 6, x2: c05[0], y2: c50[1] + 6 },
                  style: { stroke: color, lineWidth: 2 },
                },
                {
                  type: "line",
                  shape: { x1: c95[0], y1: c50[1] - 6, x2: c95[0], y2: c50[1] + 6 },
                  style: { stroke: color, lineWidth: 2 },
                },
              );
            } else {
              children.push({
                type: "circle",
                shape: { cx: c50[0], cy: c50[1], r: isSel ? 8 : 6.5 },
                style: { fill: "transparent", stroke: color, lineWidth: 2.5 },
              });
            }

            children.push(
              {
                type: "circle",
                shape: { cx: c50[0], cy: c50[1], r: 3.6 },
                style: { fill: tokens.isLight ? "#0f172a" : "#ffffff" },
              },
              {
                type: "polygon",
                shape: {
                  points: [
                    [cMean[0], cMean[1] - 4.5],
                    [cMean[0] + 4, cMean[1]],
                    [cMean[0], cMean[1] + 4.5],
                    [cMean[0] - 4, cMean[1]],
                  ],
                },
                style: { fill: tokens.warnColor },
              },
            );

            return { type: "group", children };
          },
          data: rangeData,
        },
      ],
    };
  }, [shown, referenceId, robustId, selectedId, fieldSize, tokens, showGrid, animate]);

  return (
    <EChartWrapper
      option={option}
      height={Math.max(height, 74 + shown.length * 28)}
      title="Empirical Finishing-Position Distribution (P05–P50–P95 & Mean)"
      ariaLabel="Empirical finishing position range chart"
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
