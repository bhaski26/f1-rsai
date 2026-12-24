import { motion } from "framer-motion";
import { useStrategy } from "../app/StrategyContext";
import { PairedOutcomeChart } from "../charts/PairedOutcomeChart";
import { PositionRangeChart } from "../charts/PositionRangeChart";
import { MetricTile } from "../components/MetricTile";
import { Panel } from "../components/Panel";
import { ErrorStateBanner, WorkstationSkeleton } from "../components/Skeletons";
import { StatusPill } from "../components/StatusPill";
import { useSettingsStore } from "../stores/useSettingsStore";
import { fmtNumber, fmtPercent, fmtSigned } from "../utils/format";

export function RaceSimulationPage() {
  const { frame, frameLoading, frameError, refetchFrame, selectedAlternative, selectAlternative } =
    useStrategy();
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);

  if (frameError) {
    return (
      <ErrorStateBanner
        title="Unable to load simulation analysis"
        message={frameError.message}
        onRetry={refetchFrame}
      />
    );
  }

  if ((frameLoading && !frame) || !frame || !selectedAlternative) {
    return <WorkstationSkeleton />;
  }

  const e = frame.record.report.explanation;
  const s = frame.record.report.sensitivity;
  const selOutcomes = selectedAlternative.outcomes;

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Race Simulation &amp; Probabilistic Uncertainty</h1>
          <p className="page-desc">
            Empirical Monte Carlo summary statistics across {e.trial_count} paired trials for car{" "}
            {frame.driver_id}. Summary quantiles are displayed honestly without fabricating unseen
            sample histograms.
          </p>
        </div>
        <div className="filter-bar">
          <StatusPill variant="cyan">{e.trial_count} PAIRED TRIALS</StatusPill>
          <StatusPill variant="amber">EMPIRICAL · NOT CALIBRATED</StatusPill>
        </div>
      </div>

      <div className="metric-grid-4">
        <MetricTile
          label="Selected Strategy Mean Pos"
          value={`P${fmtNumber(selOutcomes.position.mean)}`}
          sub={`Median P50: P${fmtNumber(selOutcomes.position.p50, 1)}`}
          tone="cyan"
        />
        <MetricTile
          label="Sampling Standard Error"
          value={`±${fmtNumber(selOutcomes.position.standard_error, 3)}`}
          sub={`n=${selOutcomes.position.sample_count} trials`}
        />
        <MetricTile
          label="Nonfinish / Retirement Rate"
          value={fmtPercent(1 - selOutcomes.finish_probability)}
          sub={`Finish: ${fmtPercent(selOutcomes.finish_probability)} · Class: ${fmtPercent(selOutcomes.classified_probability)}`}
        />
        <MetricTile
          label="Simulated Future Stops"
          value={`${e.trial_count - selOutcomes.no_future_stop_count} / ${e.trial_count}`}
          sub={
            selOutcomes.first_future_stop_lap
              ? `Mean first stop: L${fmtNumber(selOutcomes.first_future_stop_lap.mean, 1)} (P05–P95: L${fmtNumber(selOutcomes.first_future_stop_lap.p05, 1)}–L${fmtNumber(selOutcomes.first_future_stop_lap.p95, 1)})`
              : "No future stops sampled"
          }
        />
      </div>

      <div className="grid-2col">
        <Panel
          title="Empirical Finishing-Position Ranges (P05 · P50 · P95 · Mean ± SE)"
          subtitle="Click any strategy to inspect detailed sampling statistics"
          accent="cyan"
        >
          <PositionRangeChart
            alternatives={e.alternatives}
            referenceId={e.recommended_alternative_id}
            robustId={s?.robust_recommendation_id ?? null}
            selectedId={selectedAlternative.alternative_id}
            fieldSize={frame.observations.drivers.length}
            height={260}
            onSelect={selectAlternative}
          />
        </Panel>

        <Panel
          title="Paired Strategy Outcome Frequencies vs. Baseline"
          subtitle="Proportion of paired trials with improved, unchanged, or deteriorated finishing position"
          accent="red"
        >
          <PairedOutcomeChart
            alternatives={e.alternatives}
            height={260}
            onSelect={selectAlternative}
          />
        </Panel>
      </div>

      <Panel
        title="Simulated Stop Timing & Sampling Uncertainty Table"
        subtitle="Complete backend summary statistics for every evaluated candidate"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Trials (n)</th>
                <th>Mean Pos</th>
                <th>Std Error</th>
                <th>P05 / P50 / P95</th>
                <th>Paired Pos Gain (P05/50/95)</th>
                <th>Future Stop Trials</th>
                <th>First Stop Lap (Mean / Range)</th>
                <th>Finish / Nonfinish</th>
              </tr>
            </thead>
            <tbody>
              {e.alternatives.map((a) => {
                const p = a.outcomes.position;
                const stopLap = a.outcomes.first_future_stop_lap;
                const stopCount = e.trial_count - a.outcomes.no_future_stop_count;
                const pg = a.paired_positions?.position_gain;
                return (
                  <tr
                    key={a.alternative_id}
                    className={`clickable ${a.alternative_id === selectedAlternative.alternative_id ? "row-selected" : ""}`}
                    onClick={() => selectAlternative(a.alternative_id)}
                  >
                    <td>
                      <strong>{a.alternative_id}</strong>
                    </td>
                    <td>{p.sample_count}</td>
                    <td>P{fmtNumber(p.mean)}</td>
                    <td>±{fmtNumber(p.standard_error, 3)}</td>
                    <td>
                      {fmtNumber(p.p05, 1)} / {fmtNumber(p.p50, 1)} / {fmtNumber(p.p95, 1)}
                    </td>
                    <td>
                      {pg
                        ? `${fmtSigned(pg.mean)} (${fmtSigned(pg.p05, 1)}..${fmtSigned(pg.p95, 1)})`
                        : "Baseline"}
                    </td>
                    <td>
                      {stopCount}/{e.trial_count}
                    </td>
                    <td>
                      {stopLap
                        ? `L${fmtNumber(stopLap.mean, 1)} (L${fmtNumber(stopLap.p05, 1)}–L${fmtNumber(stopLap.p95, 1)})`
                        : "None"}
                    </td>
                    <td>
                      {fmtPercent(a.outcomes.finish_probability, 0)} /{" "}
                      {fmtPercent(1 - a.outcomes.finish_probability, 0)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Panel>
    </motion.div>
  );
}
