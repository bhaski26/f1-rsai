import { motion } from "framer-motion";
import {
  ChevronLeft,
  ChevronRight,
  CloudRain,
  Database,
  Flag,
  FlaskConical,
  Pause,
  Play,
  Trophy,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { HistoricalLapPaceChart } from "../charts/HistoricalLapPaceChart";
import { HistoricalStintGantt } from "../charts/HistoricalStintGantt";
import { HistoricalWeatherChart } from "../charts/HistoricalWeatherChart";
import { PositionRangeChart } from "../charts/PositionRangeChart";
import { CompoundBadge } from "../components/CompoundBadge";
import { Disclosure } from "../components/Disclosure";
import { GateCard } from "../components/GateCard";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { EmptyStateBox, ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import {
  useHistoricalCatalog,
  useHistoricalCounterfactual,
  useHistoricalReplayFrame,
  useHistoricalSession,
} from "../services/historicalApi";
import { useSettingsStore } from "../stores/useSettingsStore";
import {
  fmtBool,
  fmtClockMs,
  fmtLapTime,
  fmtNumber,
  fmtPercent,
  fmtPretty,
  fmtShortHash,
  fmtSigned,
} from "../utils/format";

type HistoricalTab =
  | "overview"
  | "pace"
  | "tyres"
  | "weather"
  | "replay"
  | "counterfactual"
  | "library";

export function HistoricalExplorerPage() {
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);
  const catalogQuery = useHistoricalCatalog();
  const catalog = catalogQuery.data;

  const [selectedSeason, setSelectedSeason] = useState<number | "all">("all");
  const [selectedDigest, setSelectedDigest] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<HistoricalTab>("overview");
  const [selectedDriverId, setSelectedDriverId] = useState<string | null>(null);
  const [compareDriverIds, setCompareDriverIds] = useState<string[]>([]);
  const [excludeInaccurate, setExcludeInaccurate] = useState(true);
  const [excludePitLaps, setExcludePitLaps] = useState(true);
  const [rcFilter, setRcFilter] = useState("all");
  const [replayLap, setReplayLap] = useState<number>(15);
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [cfLap, setCfLap] = useState<number>(15);
  const [runCounterfactual, setRunCounterfactual] = useState(false);
  const [searchEvent, setSearchEvent] = useState("");

  // Auto-select first validated canonical race
  useEffect(() => {
    if (!catalog || selectedDigest !== null) return;
    if (catalog.sessions[0]) {
      setSelectedDigest(catalog.sessions[0].digest);
    }
  }, [catalog, selectedDigest]);

  const sessionQuery = useHistoricalSession(selectedDigest);
  const session = sessionQuery.data;

  // Auto-select winner + P2/P3 for pace comparison when session loads
  useEffect(() => {
    if (!session) return;
    const topIds = session.results.slice(0, 4).map((r) => r.driver_id);
    if (!selectedDriverId || !session.drivers.some((d) => d.driver_id === selectedDriverId)) {
      setSelectedDriverId(topIds[0] ?? session.drivers[0]?.driver_id ?? null);
    }
    if (compareDriverIds.length === 0 && topIds.length > 0) {
      setCompareDriverIds(topIds);
    }
  }, [session, selectedDriverId, compareDriverIds.length]);

  const maxLap = session?.metadata.scheduled_laps ?? 53;

  const replayQuery = useHistoricalReplayFrame(
    activeTab === "replay" ? selectedDigest : null,
    activeTab === "replay" ? replayLap : null,
  );

  const cfQuery = useHistoricalCounterfactual({
    digest: selectedDigest,
    driverId: selectedDriverId,
    lap: cfLap,
    enabled: activeTab === "counterfactual" && runCounterfactual,
  });

  // Replay timer
  useEffect(() => {
    if (!replayPlaying || activeTab !== "replay") return;
    const id = window.setInterval(() => {
      setReplayLap((prev) => {
        if (prev >= maxLap) {
          setReplayPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 1400);
    return () => window.clearInterval(id);
  }, [replayPlaying, activeTab, maxLap]);

  const filteredSessions = useMemo(() => {
    if (!catalog) return [];
    const q = searchEvent.trim().toLowerCase();
    return catalog.sessions.filter((s) => {
      if (selectedSeason !== "all" && s.season !== selectedSeason) return false;
      if (
        q &&
        !s.event_name.toLowerCase().includes(q) &&
        !(s.country?.toLowerCase().includes(q) ?? false) &&
        !String(s.season).includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [catalog, selectedSeason, searchEvent]);

  if (catalogQuery.error) {
    return (
      <ErrorStateBanner
        title="Unable to load historical race catalog"
        message={catalogQuery.error.message}
        onRetry={() => void catalogQuery.refetch()}
      />
    );
  }

  if (catalogQuery.isLoading || !catalog) {
    return <WorkstationSkeleton />;
  }

  const drvMap = new Map((session?.drivers ?? []).map((d) => [d.driver_id, d]));

  const toggleCompareDriver = (id: string) => {
    setCompareDriverIds((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((x) => x !== id)
          : prev
        : [...prev, id].slice(0, 6),
    );
  };

  // Compute genuine recorded driver comparison stats (strictly from historical laps/results)
  const comparisonRows = compareDriverIds.map((did) => {
    const drv = drvMap.get(did);
    const res = session?.results.find((r) => r.driver_id === did);
    const drvLaps = (session?.laps ?? []).filter(
      (l) => l.driver_id === did && l.lap_time_seconds !== null && l.is_accurate !== false,
    );
    const times = drvLaps.map((l) => l.lap_time_seconds!).sort((a, b) => a - b);
    const bestLap = times[0] ?? null;
    const medianLap = times.length > 0 ? times[Math.floor(times.length / 2)]! : null;
    const bestS1 = Math.min(
      ...drvLaps.map((l) => l.sector_1_seconds ?? Infinity),
    );
    const bestS2 = Math.min(
      ...drvLaps.map((l) => l.sector_2_seconds ?? Infinity),
    );
    const bestS3 = Math.min(
      ...drvLaps.map((l) => l.sector_3_seconds ?? Infinity),
    );
    const stints = (session?.tyre_stints ?? []).filter((s) => s.driver_id === did);
    const stops = (session?.pit_stops ?? []).filter((p) => p.driver_id === did);

    return {
      driver_id: did,
      abbr: drv?.abbreviation ?? did,
      team: drv?.constructor_name ?? "—",
      grid: res?.grid_position ?? null,
      finish: res?.finishing_position ?? null,
      status: res?.status ?? "—",
      bestLap,
      medianLap,
      bestS1: Number.isFinite(bestS1) ? bestS1 : null,
      bestS2: Number.isFinite(bestS2) ? bestS2 : null,
      bestS3: Number.isFinite(bestS3) ? bestS3 : null,
      stints: stints.length,
      stops: stops.length,
    };
  });

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      {/* Top Explorer Header + Dynamic Season / GP / Driver Selectors */}
      <div className="page-header">
        <div>
          <h1 className="page-title">Historical Race Explorer</h1>
          <p className="page-desc">
            Validated Formula 1 canonical race archives, causal replay, tyre stint timelines,
            multi-driver pace analysis, and counterfactual strategy research.
          </p>
        </div>
        <div className="filter-bar">
          <select
            aria-label="Filter historical season"
            value={selectedSeason}
            onChange={(e) =>
              setSelectedSeason(e.target.value === "all" ? "all" : Number(e.target.value))
            }
          >
            <option value="all">All Seasons ({catalog.seasons.join(", ") || "None"})</option>
            {catalog.seasons.map((yr) => (
              <option key={yr} value={yr}>
                {yr} Season
              </option>
            ))}
          </select>

          <select
            aria-label="Select historical Grand Prix session"
            value={selectedDigest ?? ""}
            onChange={(e) => {
              setSelectedDigest(e.target.value);
              setSelectedDriverId(null);
              setCompareDriverIds([]);
              setRunCounterfactual(false);
            }}
          >
            {filteredSessions.map((s) => (
              <option key={s.digest} value={s.digest}>
                {s.season} R{String(s.round_number).padStart(2, "0")} · {s.event_name} ({s.session_type.toUpperCase()})
              </option>
            ))}
          </select>

          {session && (
            <select
              aria-label="Select participating F1 driver"
              value={selectedDriverId ?? ""}
              onChange={(e) => {
                setSelectedDriverId(e.target.value);
                setRunCounterfactual(false);
              }}
            >
              {session.drivers.map((d) => (
                <option key={d.driver_id} value={d.driver_id}>
                  #{d.driver_number} {d.abbreviation ?? d.driver_id} · {d.first_name} {d.last_name} ({d.constructor_name})
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      {/* Spacious 5-Segment Primary Sub-Navigation + Secondary Archive Library Button */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          flexWrap: "wrap",
        }}
      >
        <div
          className="tab-group"
          role="tablist"
          aria-label="Historical race workspaces"
          style={{ flexWrap: "wrap" }}
        >
          {(
            [
              ["overview", "Classification"],
              ["pace", "Lap Pace"],
              ["tyres", "Tyre Stints"],
              ["replay", "Replay & Events"],
              ["counterfactual", "Counterfactuals"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={activeTab === id || (id === "replay" && activeTab === "weather")}
              className={`tab-pill ${activeTab === id || (id === "replay" && activeTab === "weather") ? "active" : ""}`}
              onClick={() => setActiveTab(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className={activeTab === "library" ? "tab-pill active" : ""}
          onClick={() => setActiveTab(activeTab === "library" ? "overview" : "library")}
        >
          <Database size={14} /> Archive Library ({catalog.sessions.length})
        </button>
      </div>

      {catalog.sessions.length === 0 && (
        <EmptyStateBox
          title="No validated schema-v3 canonical historical races found"
          detail="Run the FastF1 acquisition pipeline to populate data/processed/fastf1/canonical/ with validated historical races."
        />
      )}

      {sessionQuery.isLoading && <WorkstationSkeleton />}
      {sessionQuery.error && (
        <ErrorStateBanner
          title="Unable to load historical session"
          message={sessionQuery.error.message}
          onRetry={() => void sessionQuery.refetch()}
        />
      )}

      {session && activeTab === "overview" && (
        <div className="stack">
          <div className="metric-grid-4">
            <MetricTile
              label="Grand Prix Event"
              value={`${session.metadata.season} ${session.metadata.event_name}`}
              sub={`Round ${session.metadata.round_number} · ${session.metadata.session_name} · Source: ${session.metadata.source.toUpperCase()} ${session.metadata.provider_version ?? ""}`}
              tone="cyan"
            />
            <MetricTile
              label="Distance & Field"
              value={`${session.metadata.scheduled_laps} Laps · ${session.drivers.length} Cars`}
              sub={`${session.laps.length} recorded laps · ${session.pit_stops.length} pit stops`}
            />
            <MetricTile
              label="Weather & Race Control"
              value={`${session.weather.length} Wx · ${session.race_control.length} FIA`}
              sub={`Tyre stints: ${session.tyre_stints.length} derived canonical stints`}
            />
            <MetricTile
              label="High-Freq Car / Track Map"
              value={session.metadata.car_telemetry_available ? "AVAILABLE" : "UNAVAILABLE"}
              sub="Not stored in canonical lap snapshot (never fabricated)"
              tone="warn"
            />
          </div>

          <Panel
            title={
              <>
                <Trophy size={14} /> Official Historical Race Classification
              </>
            }
            subtitle={`Canonical v3 digest: ${fmtShortHash(session.digest, 18)} · Click any driver to focus`}
            accent="red"
          >
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Pos</th>
                    <th>No.</th>
                    <th>Driver</th>
                    <th>Constructor</th>
                    <th>Grid</th>
                    <th>Δ Grid</th>
                    <th>Laps</th>
                    <th>Race Time / Gap</th>
                    <th>Points</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {session.results.map((r) => {
                    const drv = drvMap.get(r.driver_id);
                    const delta =
                      r.grid_position !== null && r.finishing_position !== null
                        ? r.grid_position - r.finishing_position
                        : null;
                    return (
                      <tr
                        key={r.driver_id}
                        className={`clickable ${r.driver_id === selectedDriverId ? "row-selected" : ""}`}
                        onClick={() => setSelectedDriverId(r.driver_id)}
                      >
                        <td>
                          <strong>{r.classified_position ?? r.finishing_position ?? "—"}</strong>
                        </td>
                        <td>#{drv?.driver_number ?? r.driver_number ?? "—"}</td>
                        <td>
                          <strong>{drv?.abbreviation ?? r.driver_id}</strong>{" "}
                          <span className="text-muted">
                            {drv?.first_name} {drv?.last_name}
                          </span>
                        </td>
                        <td>{drv?.constructor_name ?? "—"}</td>
                        <td>{r.grid_position ?? "—"}</td>
                        <td
                          className={
                            delta !== null && delta > 0
                              ? "text-good"
                              : delta !== null && delta < 0
                                ? "text-bad"
                                : "text-muted"
                          }
                        >
                          {delta !== null ? (delta > 0 ? `+${delta}` : String(delta)) : "—"}
                        </td>
                        <td>{r.completed_laps ?? "—"}</td>
                        <td>
                          {r.finishing_position === 1 && r.race_time_seconds !== null
                            ? fmtClockMs(Math.round(r.race_time_seconds * 1000))
                            : r.gap_to_winner_seconds !== null
                              ? `+${fmtNumber(r.gap_to_winner_seconds, 3)}s`
                              : r.status ?? "—"}
                        </td>
                        <td>{r.points !== null ? r.points : "—"}</td>
                        <td>{r.status ?? "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
      )}

      {session && activeTab === "pace" && (
        <div className="stack">
          <Panel
            title="Multi-Driver Recorded Lap-Time Progression & Pace Filtering"
            subtitle="Select up to 6 drivers to compare recorded lap times · Explicit filter controls preserve raw telemetry integrity"
            actions={
              <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                <label style={{ display: "inline-flex", gap: 5, alignItems: "center", fontSize: "11px" }}>
                  <input
                    type="checkbox"
                    checked={excludeInaccurate}
                    onChange={(e) => setExcludeInaccurate(e.target.checked)}
                  />
                  Exclude inaccurate/SC laps
                </label>
                <label style={{ display: "inline-flex", gap: 5, alignItems: "center", fontSize: "11px" }}>
                  <input
                    type="checkbox"
                    checked={excludePitLaps}
                    onChange={(e) => setExcludePitLaps(e.target.checked)}
                  />
                  Exclude pit in/out laps
                </label>
              </div>
            }
            accent="cyan"
          >
            <div style={{ display: "flex", gap: 5, flexWrap: "wrap", marginBottom: 10 }}>
              {session.results.map((r) => {
                const drv = drvMap.get(r.driver_id);
                const on = compareDriverIds.includes(r.driver_id);
                return (
                  <button
                    key={r.driver_id}
                    type="button"
                    className={`tab-pill ${on ? "active" : ""}`}
                    onClick={() => toggleCompareDriver(r.driver_id)}
                  >
                    P{r.finishing_position ?? "—"} {drv?.abbreviation ?? r.driver_id}
                  </button>
                );
              })}
            </div>

            <HistoricalLapPaceChart
              laps={session.laps}
              drivers={session.drivers}
              selectedDriverIds={compareDriverIds}
              excludeInaccurate={excludeInaccurate}
              excludePitLaps={excludePitLaps}
              height={380}
            />
          </Panel>

          <Panel
            title="Driver Comparison Summary (Recorded Pace, Sectors & Stints)"
            subtitle="Derived strictly from accurate recorded laps · Different constructors represent different machinery"
          >
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Driver</th>
                    <th>Constructor</th>
                    <th>Grid → Fin</th>
                    <th>Fastest Lap</th>
                    <th>Median Accurate</th>
                    <th>Best S1</th>
                    <th>Best S2</th>
                    <th>Best S3</th>
                    <th>Stints / Stops</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {comparisonRows.map((row) => (
                    <tr key={row.driver_id}>
                      <td>
                        <strong>{row.abbr}</strong>
                      </td>
                      <td>{row.team}</td>
                      <td>
                        P{row.grid ?? "—"} → P{row.finish ?? "—"}
                      </td>
                      <td className="text-purple">{fmtLapTime(row.bestLap)}</td>
                      <td>{fmtLapTime(row.medianLap)}</td>
                      <td>{fmtLapTime(row.bestS1)}</td>
                      <td>{fmtLapTime(row.bestS2)}</td>
                      <td>{fmtLapTime(row.bestS3)}</td>
                      <td>
                        {row.stints} / {row.stops}
                      </td>
                      <td>{row.status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
      )}

      {session && activeTab === "tyres" && (
        <div className="stack">
          <Panel
            title="Full-Field Historical Tyre Strategy Timeline"
            subtitle="Actual canonical tyre stint records ordered by finishing classification · Hover bars for stint details"
            accent="red"
          >
            <HistoricalStintGantt
              drivers={session.drivers}
              results={session.results}
              stints={session.tyre_stints}
              scheduledLaps={session.metadata.scheduled_laps}
              selectedDriverId={selectedDriverId}
              onSelectDriver={setSelectedDriverId}
            />
          </Panel>

          <Panel
            title={`Historical Pit-Stop Log (${session.pit_stops.length} Recorded Stops)`}
            subtitle="Actual pit-in lap, pit-lane duration, and compound transitions"
          >
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Driver</th>
                    <th>Stop #</th>
                    <th>Pit In Lap</th>
                    <th>Pit Out Lap</th>
                    <th>Pit Lane Time</th>
                    <th>Compound Transition</th>
                  </tr>
                </thead>
                <tbody>
                  {session.pit_stops
                    .filter((ps) =>
                      selectedDriverId ? ps.driver_id === selectedDriverId || true : true,
                    )
                    .sort((a, b) => a.pit_in_lap - b.pit_in_lap)
                    .slice(0, 60)
                    .map((ps) => {
                      const drv = drvMap.get(ps.driver_id);
                      return (
                        <tr
                          key={`${ps.driver_id}-${ps.stop_number}`}
                          className={ps.driver_id === selectedDriverId ? "row-selected" : ""}
                          onClick={() => setSelectedDriverId(ps.driver_id)}
                        >
                          <td>
                            <strong>{drv?.abbreviation ?? ps.driver_id}</strong>
                          </td>
                          <td>#{ps.stop_number}</td>
                          <td>Lap {ps.pit_in_lap}</td>
                          <td>{ps.pit_out_lap ? `Lap ${ps.pit_out_lap}` : "—"}</td>
                          <td>
                            {ps.pit_duration_seconds !== null
                              ? `${fmtNumber(ps.pit_duration_seconds, 2)} s`
                              : "—"}
                          </td>
                          <td>
                            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                              <CompoundBadge compound={ps.incoming_compound} /> →{" "}
                              <CompoundBadge compound={ps.outgoing_compound} showLabel />
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
      )}

      {session && activeTab === "replay" && (
        <div className="stack">
          <Panel
            title="Causal Availability-Aware Historical Race Replay"
            subtitle="Reconstructed via build_canonical_replay() with explicit hypothetical latency delays (never measured live feed delay; zero future leakage)"
            actions={
              <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <button
                  type="button"
                  onClick={() => setReplayLap((l) => Math.max(1, l - 1))}
                  disabled={replayLap <= 1}
                >
                  <ChevronLeft size={14} /> Prev Lap
                </button>
                <button
                  type="button"
                  className={replayPlaying ? "tab-pill active" : ""}
                  onClick={() => setReplayPlaying((v) => !v)}
                >
                  {replayPlaying ? <Pause size={13} /> : <Play size={13} />}
                  {replayPlaying ? "Pause" : "Play"}
                </button>
                <button
                  type="button"
                  onClick={() => setReplayLap((l) => Math.min(maxLap, l + 1))}
                  disabled={replayLap >= maxLap}
                >
                  Next Lap <ChevronRight size={14} />
                </button>
              </div>
            }
            accent="red"
          >
            <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 12 }}>
              <span className="mono" style={{ fontWeight: 800 }}>
                LAP {replayLap} / {maxLap}
              </span>
              <input
                type="range"
                min={1}
                max={maxLap}
                value={replayLap}
                aria-label="Historical replay lap scrubber"
                onChange={(e) => {
                  setReplayPlaying(false);
                  setReplayLap(Number(e.target.value));
                }}
                style={{ flex: 1 }}
              />
              {replayQuery.data && (
                <StatusPill variant="amber">
                  CUTOFF {fmtClockMs(replayQuery.data.cutoff_ms)} · DELAY POLICY APPLIED
                </StatusPill>
              )}
            </div>

            {replayQuery.data && (
              <div className="grid-asym">
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Pos</th>
                        <th>Car</th>
                        <th>Constructor</th>
                        <th>Lap</th>
                        <th>Last Lap</th>
                        <th>Compound &amp; Age</th>
                        <th>Freshness</th>
                      </tr>
                    </thead>
                    <tbody>
                      {replayQuery.data.drivers.map((d) => (
                        <tr
                          key={d.driver_id}
                          className={d.driver_id === selectedDriverId ? "row-selected" : ""}
                          onClick={() => setSelectedDriverId(d.driver_id)}
                        >
                          <td>
                            <strong>{d.position ?? "—"}</strong>
                          </td>
                          <td>
                            <strong>{d.abbreviation ?? d.driver_id}</strong> #{d.driver_number}
                          </td>
                          <td>{d.constructor_name ?? "—"}</td>
                          <td>{d.completed_laps ?? "—"}</td>
                          <td>{fmtLapTime(d.last_lap_time_seconds)}</td>
                          <td>
                            <CompoundBadge compound={d.compound} ageLaps={d.tyre_age_laps} />
                          </td>
                          <td>
                            {d.timing_status} / {d.tyre_status}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="stack">
                  <div className="metric-grid-2">
                    <MetricTile
                      label="Track Temp"
                      value={
                        replayQuery.data.conditions.track_temperature_celsius !== null
                          ? `${fmtNumber(replayQuery.data.conditions.track_temperature_celsius, 1)} °C`
                          : "Unavailable"
                      }
                    />
                    <MetricTile
                      label="Air Temp"
                      value={
                        replayQuery.data.conditions.air_temperature_celsius !== null
                          ? `${fmtNumber(replayQuery.data.conditions.air_temperature_celsius, 1)} °C`
                          : "Unavailable"
                      }
                    />
                    <MetricTile
                      label="Rainfall"
                      value={fmtBool(replayQuery.data.conditions.rainfall, "RAIN", "DRY")}
                    />
                    <MetricTile
                      label="Measured Feed Delay"
                      value="FALSE (Assumed)"
                      sub={`Lap +${replayQuery.data.replay_policy.lap_delay_ms}ms`}
                    />
                  </div>

                  <Panel title="Race Control Events Available ≤ Cutoff">
                    {replayQuery.data.recent_race_control.length === 0 ? (
                      <p className="text-muted">No race control events available by this cutoff.</p>
                    ) : (
                      <div className="kv-list">
                        {replayQuery.data.recent_race_control.map((ev) => (
                          <div key={ev.event_id} className="kv-row">
                            <span className="mono text-muted">L{ev.lap_number ?? "—"}</span>
                            <span style={{ textAlign: "right" }}>{ev.message}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </Panel>
                </div>
              </div>
            )}
          </Panel>

          <Disclosure
            title={
              <>
                <CloudRain size={15} /> Session Weather Telemetry ({session.weather.length} Samples)
              </>
            }
            summary="Recorded track temperature, air temperature, and relative humidity across the race"
            defaultOpen={false}
          >
            <HistoricalWeatherChart weather={session.weather} height={320} />
          </Disclosure>

          <Disclosure
            title={
              <>
                <Flag size={15} /> Full FIA Race-Control Event Log ({session.race_control.length} Events)
              </>
            }
            summary="Filter flags, safety cars, and incidents — click any event to jump replay to that lap"
            defaultOpen={false}
          >
            <div style={{ marginBottom: 12 }}>
              <div className="tab-group">
                {["all", "flag", "safety_car", "track_status", "incident"].map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    className={`tab-pill ${rcFilter === cat ? "active" : ""}`}
                    onClick={() => setRcFilter(cat)}
                  >
                    {cat.replace("_", " ").toUpperCase()}
                  </button>
                ))}
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Lap</th>
                    <th>Category</th>
                    <th>Flag</th>
                    <th>Message</th>
                    <th>Replay</th>
                  </tr>
                </thead>
                <tbody>
                  {session.race_control
                    .filter((rc) => (rcFilter === "all" ? true : rc.category === rcFilter))
                    .map((rc) => (
                      <tr key={rc.event_id}>
                        <td>{rc.lap_number ? `L${rc.lap_number}` : "—"}</td>
                        <td>{fmtPretty(rc.category)}</td>
                        <td>
                          {rc.flag ? (
                            <StatusPill
                              variant={
                                rc.flag === "RED"
                                  ? "danger"
                                  : rc.flag === "YELLOW" || rc.flag === "DOUBLE YELLOW"
                                    ? "amber"
                                    : rc.flag === "GREEN" || rc.flag === "CLEAR"
                                      ? "green"
                                      : "default"
                              }
                            >
                              {rc.flag}
                            </StatusPill>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td style={{ fontFamily: "var(--font-sans)" }}>{rc.message}</td>
                        <td>
                          {rc.lap_number && rc.lap_number >= 1 && (
                            <button
                              type="button"
                              onClick={() => {
                                setReplayLap(rc.lap_number!);
                                setActiveTab("replay");
                              }}
                            >
                              Jump L{rc.lap_number}
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </Disclosure>
        </div>
      )}

      {session && activeTab === "counterfactual" && (
        <div className="stack">
          <Panel
            title={
              <>
                <FlaskConical size={14} /> Historical Counterfactual Strategy Research (Actual vs.
                Simulated)
              </>
            }
            subtitle="Evaluates remaining-race alternatives using ONLY causal laps ≤ cutoff through TimedRaceEngine & MidRaceMonteCarloSimulator"
            actions={
              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <span className="text-muted" style={{ fontSize: "11px" }}>
                    Decision Lap Cutoff:
                  </span>
                  <input
                    type="number"
                    min={2}
                    max={Math.max(3, maxLap - 2)}
                    value={cfLap}
                    onChange={(e) => {
                      setCfLap(Number(e.target.value));
                      setRunCounterfactual(false);
                    }}
                    style={{ width: 68 }}
                  />
                </label>
                <button
                  type="button"
                  className="tab-pill active"
                  onClick={() => setRunCounterfactual(true)}
                  disabled={cfQuery.isFetching}
                >
                  {cfQuery.isFetching ? "Simulating..." : "Run Bounded Counterfactual"}
                </button>
              </div>
            }
            accent="purple"
          >
            {!runCounterfactual && (
              <p className="text-muted">
                Select any participating driver (currently{" "}
                <strong>{drvMap.get(selectedDriverId ?? "")?.abbreviation ?? selectedDriverId}</strong>)
                and decision lap cutoff, then click &ldquo;Run Bounded Counterfactual&rdquo; to
                compare the Actual Historical Result separately against the Simulated Baseline and
                Simulated Alternatives.
              </p>
            )}

            {cfQuery.error && (
              <ErrorStateBanner
                title="Counterfactual evaluation failed"
                message={cfQuery.error.message}
              />
            )}

            {cfQuery.data && !cfQuery.data.eligible && (
              <EmptyStateBox
                title="Counterfactual checkpoint unavailable at this lap"
                detail={cfQuery.data.reason ?? "Insufficient historical state."}
              />
            )}

            {cfQuery.data && cfQuery.data.eligible && cfQuery.data.report && cfQuery.data.actual_historical_result && (
              <div className="stack">
                <div className="metric-grid-3">
                  {/* 1. ACTUAL HISTORICAL RESULT */}
                  <Panel
                    title="1. Actual Historical Result"
                    subtitle="Recorded race outcome (post-hoc reference only; excluded from simulation)"
                    accent="cyan"
                  >
                    <div className="kv-list">
                      <div className="kv-row">
                        <span className="kv-key">Recorded Finish</span>
                        <span className="kv-val">
                          P{cfQuery.data.actual_historical_result.finishing_position ?? "—"} (
                          {cfQuery.data.actual_historical_result.status ?? "—"})
                        </span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-key">Grid Position</span>
                        <span className="kv-val">
                          P{cfQuery.data.actual_historical_result.grid_position ?? "—"}
                        </span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-key">Actual Pit Stops</span>
                        <span className="kv-val">
                          {cfQuery.data.actual_historical_result.actual_pit_stops
                            .map((p) => `L${p.pit_in_lap}→${p.outgoing_compound[0]?.toUpperCase()}`)
                            .join(", ") || "None"}
                        </span>
                      </div>
                    </div>
                  </Panel>

                  {/* 2. SIMULATED BASELINE */}
                  {(() => {
                    const base = cfQuery.data.report.explanation.alternatives.find(
                      (a) => a.alternative_id === "baseline",
                    );
                    return (
                      <Panel
                        title="2. Simulated Baseline"
                        subtitle={`Conditional ${cfQuery.data.simulated_horizon_laps}-lap continuation from Lap ${cfQuery.data.cutoff_lap}`}
                      >
                        <div className="kv-list">
                          <div className="kv-row">
                            <span className="kv-key">Simulated Mean Pos</span>
                            <span className="kv-val">
                              P{fmtNumber(base?.outcomes.position.mean)}
                            </span>
                          </div>
                          <div className="kv-row">
                            <span className="kv-key">Empirical P05 / P50 / P95</span>
                            <span className="kv-val">
                              {fmtNumber(base?.outcomes.position.p05, 1)} /{" "}
                              {fmtNumber(base?.outcomes.position.p50, 1)} /{" "}
                              {fmtNumber(base?.outcomes.position.p95, 1)}
                            </span>
                          </div>
                          <div className="kv-row">
                            <span className="kv-key">Finish Probability</span>
                            <span className="kv-val">
                              {fmtPercent(base?.outcomes.finish_probability, 0)}
                            </span>
                          </div>
                        </div>
                      </Panel>
                    );
                  })()}

                  {/* 3. SIMULATED ALTERNATIVES */}
                  {(() => {
                    const e = cfQuery.data.report.explanation;
                    const best = e.alternatives[0];
                    const s = cfQuery.data.report.sensitivity;
                    return (
                      <Panel
                        title="3. Simulated Recommendation"
                        subtitle={fmtPretty(e.selection_reason)}
                        accent="red"
                      >
                        <div className="kv-list">
                          <div className="kv-row">
                            <span className="kv-key">Reference Pick</span>
                            <span className="kv-val">{e.recommended_alternative_id}</span>
                          </div>
                          <div className="kv-row">
                            <span className="kv-key">Robust Pick</span>
                            <span className="kv-val">
                              {s?.robust_recommendation_id ?? "—"}
                            </span>
                          </div>
                          <div className="kv-row">
                            <span className="kv-key">Risk-Adj Gain</span>
                            <span className="kv-val text-good">
                              {fmtSigned(best?.risk_adjusted_gain)}
                            </span>
                          </div>
                        </div>
                      </Panel>
                    );
                  })()}
                </div>

                <PositionRangeChart
                  alternatives={cfQuery.data.report.explanation.alternatives}
                  referenceId={cfQuery.data.report.explanation.recommended_alternative_id}
                  robustId={cfQuery.data.report.sensitivity?.robust_recommendation_id ?? null}
                  selectedId={cfQuery.data.report.explanation.recommended_alternative_id}
                  fieldSize={cfQuery.data.simulated_field_drivers?.length ?? 8}
                  height={280}
                />

                {cfQuery.data.report.explanation.alternatives[0]?.policy_gates.length ? (
                  <div className="metric-grid-4">
                    {cfQuery.data.report.explanation.alternatives[0].policy_gates.map((g) => (
                      <GateCard key={g.code} gate={g} />
                    ))}
                  </div>
                ) : null}

                <Panel title="Explicit Counterfactual Assumptions" actions={<StatusPill variant="amber">UNCALIBRATED</StatusPill>}>
                  <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-secondary)", fontSize: "12px" }}>
                    {(cfQuery.data.explicit_assumptions ?? []).map((a) => (
                      <li key={a} style={{ marginBottom: 4 }}>
                        {a}
                      </li>
                    ))}
                  </ul>
                </Panel>
              </div>
            )}
          </Panel>
        </div>
      )}

      {activeTab === "library" && (
        <div className="stack">
          <Panel
            title={
              <>
                <Database size={14} /> Local Validated Historical Race Library
              </>
            }
            subtitle={`Offline-accessible canonical v${catalog.canonical_schema_version} archives in data/processed/fastf1/${catalog.canonical_dir}`}
            actions={
              <input
                type="search"
                placeholder="Search cached races..."
                value={searchEvent}
                onChange={(e) => setSearchEvent(e.target.value)}
              />
            }
            accent="cyan"
          >
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Season / Rd</th>
                    <th>Event</th>
                    <th>Session</th>
                    <th>Source</th>
                    <th>Coverage</th>
                    <th>Size</th>
                    <th>Digest</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredSessions.map((s) => (
                    <tr
                      key={s.digest}
                      className={s.digest === selectedDigest ? "row-selected" : ""}
                    >
                      <td>
                        {s.season} R{String(s.round_number).padStart(2, "0")}
                      </td>
                      <td>
                        <strong>{s.event_name}</strong>
                      </td>
                      <td>{s.session_type.toUpperCase()}</td>
                      <td>
                        {s.source} {s.provider_version ?? ""}
                      </td>
                      <td>
                        {s.counts.drivers} drv · {s.counts.laps} laps · {s.counts.tyre_stints} stints ·{" "}
                        {s.counts.pit_stops} pits
                      </td>
                      <td>{(s.file_bytes / 1024).toFixed(0)} KB</td>
                      <td>{fmtShortHash(s.digest, 14)}</td>
                      <td>
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedDigest(s.digest);
                            setActiveTab("overview");
                          }}
                        >
                          Open Race
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>

          {catalog.rejected_artifacts.length > 0 && (
            <Panel
              title="Skipped Legacy / Incompatible Cache Artifacts"
              subtitle="Strict schema-v3 validation rejects older or malformed files rather than loading partial data silently"
              actions={<StatusPill variant="amber">{catalog.rejected_artifacts.length} SKIPPED</StatusPill>}
            >
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>File</th>
                      <th>Rejection Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {catalog.rejected_artifacts.map((r) => (
                      <tr key={r.file}>
                        <td>{r.file}</td>
                        <td className="text-muted">{r.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}
        </div>
      )}
    </motion.div>
  );
}
