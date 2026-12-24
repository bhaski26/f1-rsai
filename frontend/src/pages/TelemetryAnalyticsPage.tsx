import { motion } from "framer-motion";
import { useState } from "react";
import { useStrategy } from "../app/StrategyContext";
import { CompoundBadge } from "../components/CompoundBadge";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useSettingsStore } from "../stores/useSettingsStore";
import type { ObservationStatus } from "../types/dashboard";
import {
  fmtBool,
  fmtClockMs,
  fmtLapTime,
  fmtNumber,
  fmtPretty,
  fmtTrackCondition,
  getStatusTone,
} from "../utils/format";

export function TelemetryAnalyticsPage() {
  const { frame, frameLoading, frameError, refetchFrame, selectDriver } = useStrategy();
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);
  const [statusFilter, setStatusFilter] = useState<"all" | ObservationStatus>("all");

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load telemetry analytics"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if ((frameLoading && !frame) || !frame) {
    return <WorkstationSkeleton />;
  }

  const obs = frame.observations;
  const fullWeather = frame.record.report.explanation.features.observed.weather;
  const driverFeatures = frame.record.report.explanation.features.drivers;
  const focusedFeatures = driverFeatures.find((d) => d.driver_id === frame.driver_id);

  const weatherChannels: Array<{
    name: string;
    value: string;
    status: ObservationStatus;
    evidenceCount: number;
  }> = [
    {
      name: "Track Surface",
      value: fmtPretty(fullWeather.surface.value).toUpperCase(),
      status: fullWeather.surface.status,
      evidenceCount: fullWeather.surface.evidence.length,
    },
    {
      name: "Rainfall",
      value: fmtBool(fullWeather.rainfall.value, "ACTIVE", "NONE"),
      status: fullWeather.rainfall.status,
      evidenceCount: fullWeather.rainfall.evidence.length,
    },
    {
      name: "Track Temperature",
      value:
        fullWeather.track_temperature_celsius.value !== null
          ? `${fmtNumber(fullWeather.track_temperature_celsius.value, 1)} °C`
          : "Unavailable",
      status: fullWeather.track_temperature_celsius.status,
      evidenceCount: fullWeather.track_temperature_celsius.evidence.length,
    },
    {
      name: "Air Temperature",
      value:
        fullWeather.air_temperature_celsius.value !== null
          ? `${fmtNumber(fullWeather.air_temperature_celsius.value, 1)} °C`
          : "Unavailable",
      status: fullWeather.air_temperature_celsius.status,
      evidenceCount: fullWeather.air_temperature_celsius.evidence.length,
    },
    {
      name: "Humidity",
      value:
        fullWeather.humidity_percent.value !== null
          ? `${fmtNumber(fullWeather.humidity_percent.value, 0)}%`
          : "Unavailable",
      status: fullWeather.humidity_percent.status,
      evidenceCount: fullWeather.humidity_percent.evidence.length,
    },
    {
      name: "Wind Speed",
      value:
        fullWeather.wind_speed_mps.value !== null
          ? `${fmtNumber(fullWeather.wind_speed_mps.value, 1)} m/s`
          : "Unavailable",
      status: fullWeather.wind_speed_mps.status,
      evidenceCount: fullWeather.wind_speed_mps.evidence.length,
    },
    {
      name: "Barometric Pressure",
      value:
        fullWeather.pressure_hpa.value !== null
          ? `${fmtNumber(fullWeather.pressure_hpa.value, 1)} hPa`
          : "Unavailable",
      status: fullWeather.pressure_hpa.status,
      evidenceCount: fullWeather.pressure_hpa.evidence.length,
    },
  ];

  const filteredWeather = weatherChannels.filter((w) =>
    statusFilter === "all" ? true : w.status === statusFilter,
  );

  const filteredDrivers = obs.drivers.filter((d) =>
    statusFilter === "all"
      ? true
      : d.timing_status === statusFilter || d.tyre_status === statusFilter,
  );

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Observed Telemetry Analytics</h1>
          <p className="page-desc">
            Strictly observed telemetry reconstructed at cutoff {fmtClockMs(obs.cutoff_ms)} (
            {obs.cutoff_ms} ms). Missing or stale channels are explicitly flagged and never replaced
            with simulated values.
          </p>
        </div>
        <div className="filter-bar">
          <div className="tab-group" role="tablist" aria-label="Filter by observation status">
            {(["all", "current", "stale", "missing"] as const).map((st) => (
              <button
                key={st}
                type="button"
                role="tab"
                aria-selected={statusFilter === st}
                className={`tab-pill ${statusFilter === st ? "active" : ""}`}
                onClick={() => setStatusFilter(st)}
              >
                {st.toUpperCase()}
              </button>
            ))}
          </div>
          <StatusPill variant="amber">
            SOURCE: {obs.evidence_source_modes.map(fmtPretty).join(", ").toUpperCase()}
          </StatusPill>
        </div>
      </div>

      <div className="metric-grid-4">
        <MetricTile
          label="Race Control Condition"
          value={fmtTrackCondition(obs.conditions.condition)}
          sub={`Status: ${obs.conditions.control_status}`}
          tone={obs.conditions.condition === "green" ? "good" : "warn"}
        />
        <MetricTile
          label="Pit Lane State"
          value={fmtBool(obs.conditions.pit_lane_closed, "CLOSED", "OPEN")}
          sub={`Status: ${obs.conditions.pit_lane_status}`}
        />
        <MetricTile
          label="Observed Drivers"
          value={`${obs.drivers.length} Cars`}
          sub={`Scheduled distance: ${obs.scheduled_laps} laps`}
        />
        <MetricTile
          label="Car Telemetry Channels"
          value="NOT RECEIVED"
          sub="Speed/throttle/brake/gear unavailable"
        />
      </div>

      <Panel
        title="Driver Timing & Tyre Telemetry Matrix"
        subtitle="Click any row to focus that driver · Shows observation freshness per subsystem"
        accent="cyan"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Driver</th>
                <th>Pos</th>
                <th>Completed / Sched</th>
                <th>Last Lap</th>
                <th>Gap / Deficit</th>
                <th>Pit Lane</th>
                <th>Compound &amp; Age</th>
                <th>Timing Status</th>
                <th>Tyre Status</th>
                <th>Retirement</th>
              </tr>
            </thead>
            <tbody>
              {filteredDrivers.map((d) => (
                <tr
                  key={d.driver_id}
                  className={`clickable ${d.driver_id === frame.driver_id ? "row-selected" : ""}`}
                  onClick={() => selectDriver(d.driver_id)}
                >
                  <td>
                    <strong>{d.driver_id}</strong>
                  </td>
                  <td>{d.position ?? "—"}</td>
                  <td>
                    {d.completed_laps ?? "—"} / {obs.scheduled_laps}
                  </td>
                  <td>{fmtLapTime(d.last_lap_time_seconds)}</td>
                  <td>
                    {d.laps_down && d.laps_down > 0
                      ? `+${d.laps_down} lap(s)`
                      : d.gap_to_leader_seconds !== null
                        ? `+${fmtNumber(d.gap_to_leader_seconds, 3)} s`
                        : d.position === 1
                          ? "LEADER"
                          : "Unavailable"}
                  </td>
                  <td>{fmtBool(d.in_pit_lane, "IN PIT", "ON TRACK")}</td>
                  <td>
                    <CompoundBadge
                      compound={d.compound}
                      ageLaps={d.tyre_age_laps}
                      setId={d.tyre_set_id}
                    />
                  </td>
                  <td>
                    <span className={`status-dot ${getStatusTone(d.timing_status)}`} />{" "}
                    {d.timing_status}
                  </td>
                  <td>
                    <span className={`status-dot ${getStatusTone(d.tyre_status)}`} />{" "}
                    {d.tyre_status}
                  </td>
                  <td>
                    {fmtBool(d.retired, "RETIRED", "RUNNING")} ({d.retirement_status})
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <div className="grid-2col">
        <Panel
          title="Observed Weather Sensor Channels"
          subtitle="Direct evidence-bearing weather reconstruction at decision cutoff"
          accent="red"
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Channel</th>
                  <th>Observed Value</th>
                  <th>Freshness</th>
                  <th>Evidence Refs</th>
                </tr>
              </thead>
              <tbody>
                {filteredWeather.map((w) => (
                  <tr key={w.name}>
                    <td>{w.name}</td>
                    <td>
                      <strong>{w.value}</strong>
                    </td>
                    <td>
                      <span className={`status-dot ${getStatusTone(w.status)}`} /> {w.status}
                    </td>
                    <td>{w.evidenceCount}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel
          title={`Reported Lap Samples (${frame.driver_id}) & Car Channel Boundary`}
          subtitle="Genuine lap-time evidence within the live pace window"
        >
          {focusedFeatures && focusedFeatures.reported_laps.length > 0 ? (
            <div className="table-wrap" style={{ marginBottom: 12 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Lap</th>
                    <th>Lap Time</th>
                    <th>Source</th>
                    <th>Quality</th>
                  </tr>
                </thead>
                <tbody>
                  {focusedFeatures.reported_laps.map((lap) => (
                    <tr key={lap.completed_lap}>
                      <td>L{lap.completed_lap}</td>
                      <td>{fmtLapTime(lap.lap_time_seconds)}</td>
                      <td>{lap.evidence[0]?.source ?? "—"}</td>
                      <td>{lap.evidence[0]?.quality_flag ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-muted" style={{ marginBottom: 12 }}>
              No completed lap-time samples reported in the telemetry window at this cutoff.
            </p>
          )}

          <div className="state-banner">
            <strong>High-Frequency Car Telemetry Channels Unavailable</strong>
            <p className="text-muted" style={{ fontSize: "11.5px" }}>
              Speed, RPM, gear, throttle, brake, and DRS channels have status{" "}
              <span className="mono">missing</span> in the current telemetry view. F1-RSAI Studio
              never fabricates synthetic car traces when raw samples are absent.
            </p>
          </div>
        </Panel>
      </div>
    </motion.div>
  );
}
