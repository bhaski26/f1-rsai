import { useMemo } from "react";
import { CompoundBadge } from "../../components/CompoundBadge";
import { Panel } from "../../components/Panel";
import { StatusPill } from "../../components/StatusPill";
import type { DashboardDriverRow } from "../../types/dashboard";
import { fmtLapTime, fmtNumber, fmtPretty, getStatusTone } from "../../utils/format";

interface TimingTowerProps {
  drivers: DashboardDriverRow[];
  scheduledLaps: number;
  selectedDriverId: string | null;
  availableDriverIds: Set<string>;
  onSelectDriver: (driverId: string) => void;
}

export function TimingTower({
  drivers,
  scheduledLaps,
  selectedDriverId,
  availableDriverIds,
  onSelectDriver,
}: TimingTowerProps) {
  const sorted = useMemo(() => {
    return [...drivers].sort((a, b) => {
      const pa = a.position ?? 9999;
      const pb = b.position ?? 9999;
      if (pa !== pb) return pa - pb;
      return a.driver_id.localeCompare(b.driver_id);
    });
  }, [drivers]);

  const leaderLap = useMemo(
    () => Math.max(0, ...drivers.map((d) => d.completed_laps ?? 0)),
    [drivers],
  );

  const focused = drivers.find((d) => d.driver_id === selectedDriverId);

  return (
    <Panel
      title="Live Timing Tower"
      subtitle={
        focused && focused.completed_laps !== null
          ? `Focus L${focused.completed_laps}/${scheduledLaps} · Leader L${leaderLap}/${scheduledLaps}`
          : `Leader L${leaderLap}/${scheduledLaps} · Decision cutoff state`
      }
      actions={<StatusPill variant="cyan">OBSERVED</StatusPill>}
      accent="red"
    >
      <div className="timing-header" aria-hidden="true">
        <span>POS</span>
        <span>CAR</span>
        <span>TYRE</span>
        <span style={{ textAlign: "center" }}>LAP</span>
        <span style={{ textAlign: "right" }}>GAP</span>
        <span style={{ textAlign: "right" }}>LAST</span>
        <span />
      </div>
      <div className="timing-list" role="listbox" aria-label="Race timing tower">
        {sorted.map((d) => {
          const isSelected = d.driver_id === selectedDriverId;
          const canSelect = availableDriverIds.has(d.driver_id);
          const posCls =
            d.position === 1
              ? "pos-cell p1"
              : d.position === 2
                ? "pos-cell p2"
                : d.position === 3
                  ? "pos-cell p3"
                  : "pos-cell";

          let gapText = "—";
          if (d.retired) {
            gapText = "OUT";
          } else if (d.laps_down !== null && d.laps_down > 0) {
            gapText = `+${d.laps_down}L`;
          } else if (d.position === 1 && d.completed_laps !== null) {
            gapText = "LDR";
          } else if (d.gap_to_leader_seconds !== null) {
            gapText = `+${fmtNumber(d.gap_to_leader_seconds, 3)}s`;
          }

          const worstStatus =
            d.timing_status !== "current" ? d.timing_status : d.tyre_status;
          const dotTone = getStatusTone(worstStatus);

          return (
            <button
              key={d.driver_id}
              type="button"
              role="option"
              aria-selected={isSelected}
              disabled={!canSelect}
              className={`timing-row ${isSelected ? "selected" : ""} ${d.retired ? "retired" : ""}`}
              onClick={() => canSelect && onSelectDriver(d.driver_id)}
              title={`${d.driver_id} · Timing: ${fmtPretty(d.timing_status)} · Tyre: ${fmtPretty(d.tyre_status)}${d.tyre_set_id ? ` (${d.tyre_set_id})` : ""}`}
            >
              <span className={posCls}>{d.position ?? "—"}</span>
              <span style={{ display: "flex", flexDirection: "column", lineHeight: 1.1 }}>
                <strong style={{ color: "var(--text-primary)" }}>{d.driver_id}</strong>
                {(d.in_pit_lane || d.retired) && (
                  <span className="text-warn" style={{ fontSize: "9px" }}>
                    {[d.in_pit_lane ? "PIT" : "", d.retired ? "RET" : ""]
                      .filter(Boolean)
                      .join(" ")}
                  </span>
                )}
              </span>
              <CompoundBadge
                compound={d.compound}
                ageLaps={d.tyre_age_laps}
                setId={d.tyre_set_id}
              />
              <span className="text-muted" style={{ textAlign: "center" }}>
                {d.completed_laps !== null ? `${d.completed_laps}/${scheduledLaps}` : "—"}
              </span>
              <span style={{ textAlign: "right", color: "var(--text-primary)", fontWeight: 700 }}>
                {gapText}
              </span>
              <span className="text-muted" style={{ textAlign: "right", fontSize: "10px" }}>
                {fmtLapTime(d.last_lap_time_seconds)}
              </span>
              <span
                className={`status-dot ${dotTone}`}
                title={`Timing: ${fmtPretty(d.timing_status)} / Tyre: ${fmtPretty(d.tyre_status)}`}
              />
            </button>
          );
        })}
      </div>
    </Panel>
  );
}
