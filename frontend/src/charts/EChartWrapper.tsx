import * as echarts from "echarts";
import { Download, Maximize2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useNotificationStore } from "../stores/useNotificationStore";

interface EChartWrapperProps {
  option: echarts.EChartsCoreOption;
  height?: number;
  title?: string;
  ariaLabel?: string;
  allowFullscreen?: boolean;
  onItemClick?: (params: { name?: string; dataIndex?: number; seriesName?: string }) => void;
}

export function EChartWrapper({
  option,
  height = 240,
  title,
  ariaLabel = "Interactive strategy chart",
  allowFullscreen = true,
  onItemClick,
}: EChartWrapperProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartInstanceRef = useRef<echarts.ECharts | null>(null);
  const modalChartRef = useRef<HTMLDivElement | null>(null);
  const [expanded, setExpanded] = useState(false);
  const notify = useNotificationStore((s) => s.notify);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartInstanceRef.current = chart;
    chart.setOption(option, { notMerge: true });

    const clickHandler = (params: unknown) => {
      if (!onItemClick || typeof params !== "object" || params === null) return;
      const p = params as { name?: string; dataIndex?: number; seriesName?: string };
      onItemClick(p);
    };
    if (onItemClick) {
      chart.on("click", clickHandler);
    }

    const observer = new ResizeObserver(() => {
      chart.resize();
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      if (onItemClick) chart.off("click", clickHandler);
      chart.dispose();
      chartInstanceRef.current = null;
    };
  }, [option, onItemClick]);

  useEffect(() => {
    if (!expanded) return;
    const el = modalChartRef.current;
    if (!el) return;

    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chart.setOption(option, { notMerge: true });
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(el);

    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onEsc);

    return () => {
      window.removeEventListener("keydown", onEsc);
      observer.disconnect();
      chart.dispose();
    };
  }, [expanded, option]);

  const handleExportPng = () => {
    const instance = chartInstanceRef.current;
    if (!instance || typeof instance.getDataURL !== "function") return;
    const dataUrl = instance.getDataURL({ type: "png", pixelRatio: 2 });
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = `${(title ?? "f1-rsai-chart").toLowerCase().replace(/[^a-z0-9]+/g, "-")}.png`;
    document.body.append(a);
    a.click();
    a.remove();
    notify({
      severity: "success",
      title: "Chart image exported",
      detail: `Saved PNG snapshot for ${title ?? ariaLabel}.`,
    });
  };

  return (
    <>
      <div className="chart-container" role="img" aria-label={ariaLabel}>
        {allowFullscreen && (
          <div
            style={{
              position: "absolute",
              top: 6,
              right: 6,
              zIndex: 5,
              display: "flex",
              gap: 4,
            }}
          >
            <button
              type="button"
              onClick={handleExportPng}
              title="Export chart PNG"
              aria-label="Export chart PNG"
              style={{ padding: "4px 6px" }}
            >
              <Download size={12} />
            </button>
            <button
              type="button"
              onClick={() => setExpanded(true)}
              title="Expand chart fullscreen"
              aria-label="Expand chart fullscreen"
              style={{ padding: "4px 6px" }}
            >
              <Maximize2 size={12} />
            </button>
          </div>
        )}
        <div ref={containerRef} style={{ width: "100%", height }} />
      </div>

      {expanded && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label={title ?? ariaLabel}
          onClick={() => setExpanded(false)}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="panel-header" style={{ marginBottom: 0 }}>
              <div className="panel-title">{title ?? ariaLabel}</div>
              <div style={{ display: "flex", gap: 6 }}>
                <button type="button" onClick={handleExportPng}>
                  <Download size={13} /> Export PNG
                </button>
                <button type="button" onClick={() => setExpanded(false)}>
                  <X size={14} /> Close
                </button>
              </div>
            </div>
            <div ref={modalChartRef} style={{ flex: 1, width: "100%" }} />
          </div>
        </div>
      )}
    </>
  );
}
