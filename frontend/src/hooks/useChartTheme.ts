import { useMemo } from "react";
import { useSettingsStore } from "../stores/useSettingsStore";
import { getChartThemeTokens } from "../themes/themes";

export function useChartTheme() {
  const resolvedTheme = useSettingsStore((s) => s.resolvedTheme);
  const chartPalette = useSettingsStore((s) => s.settings.chartPalette);
  const showChartGrid = useSettingsStore((s) => s.settings.showChartGrid);
  const animateCharts = useSettingsStore((s) => s.settings.animateCharts);
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);

  const tokens = useMemo(
    () => getChartThemeTokens(resolvedTheme, chartPalette),
    [resolvedTheme, chartPalette],
  );

  return {
    tokens,
    showGrid: showChartGrid,
    animate: animateCharts && !reducedMotion,
    resolvedTheme,
  };
}
