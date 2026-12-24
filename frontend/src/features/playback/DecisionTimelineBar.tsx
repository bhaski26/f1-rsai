import {
  ChevronLeft,
  ChevronRight,
  FastForward,
  Pause,
  Play,
  SkipBack,
  SkipForward,
} from "lucide-react";
import { useStrategy } from "../../app/StrategyContext";
import { useSettingsStore } from "../../stores/useSettingsStore";
import { fmtClockMs } from "../../utils/format";

const SPEED_OPTIONS = [
  { label: "0.5×", ms: 3200 },
  { label: "1×", ms: 1800 },
  { label: "2×", ms: 900 },
];

export function DecisionTimelineBar() {
  const {
    decisions,
    decisionIndex,
    frame,
    isPlaying,
    stepPrev,
    stepNext,
    jumpStart,
    jumpLatest,
    togglePlay,
    selectDecisionIndex,
  } = useStrategy();

  const playbackSpeedMs = useSettingsStore((s) => s.settings.playbackSpeedMs);
  const timeFormat = useSettingsStore((s) => s.settings.timeFormat);
  const updateSetting = useSettingsStore((s) => s.update);

  if (decisions.length === 0) return null;

  const atStart = decisionIndex <= 0;
  const atEnd = decisionIndex >= decisions.length - 1;

  const formatCutoff = (ms: number) =>
    timeFormat === "ms" ? `${ms}ms` : fmtClockMs(ms);

  return (
    <footer className="timeline-dock" aria-label="Decision history timeline">
      <div className="timeline-transport">
        <button
          type="button"
          onClick={jumpStart}
          disabled={atStart}
          title="Jump to first decision"
          aria-label="Jump to first decision"
        >
          <SkipBack size={14} />
        </button>
        <button
          type="button"
          onClick={stepPrev}
          disabled={atStart}
          title="Previous decision (Left Arrow)"
          aria-label="Previous decision"
        >
          <ChevronLeft size={15} />
        </button>
        <button
          type="button"
          className={isPlaying ? "btn-primary-play" : ""}
          onClick={togglePlay}
          disabled={decisions.length < 2}
          title={isPlaying ? "Pause replay (Space)" : "Play history (Space)"}
          aria-label={isPlaying ? "Pause replay" : "Play history"}
        >
          {isPlaying ? <Pause size={14} /> : <Play size={14} />}
          <span>{isPlaying ? "Pause" : "Play"}</span>
        </button>
        <button
          type="button"
          onClick={stepNext}
          disabled={atEnd}
          title="Next decision (Right Arrow)"
          aria-label="Next decision"
        >
          <ChevronRight size={15} />
        </button>
        <button
          type="button"
          onClick={jumpLatest}
          disabled={atEnd}
          title="Jump to latest decision (End)"
          aria-label="Jump to latest decision"
        >
          <SkipForward size={14} />
          <span>Latest</span>
        </button>
        <button
          type="button"
          onClick={() => {
            const idx = SPEED_OPTIONS.findIndex((o) => o.ms === playbackSpeedMs);
            const next = SPEED_OPTIONS[(idx + 1) % SPEED_OPTIONS.length]!;
            updateSetting("playbackSpeedMs", next.ms);
          }}
          title="Toggle playback speed"
          aria-label="Toggle playback speed"
        >
          <FastForward size={13} />
          <span className="mono">
            {SPEED_OPTIONS.find((o) => o.ms === playbackSpeedMs)?.label ?? "1×"}
          </span>
        </button>
      </div>

      <div className="timeline-scrubber" role="group" aria-label="Verified decision cutoffs">
        {decisions.map((pt, idx) => {
          const active = idx === decisionIndex;
          const prev = idx > 0 ? decisions[idx - 1] : undefined;
          const changed = Boolean(
            prev && prev.reference_recommendation_id !== pt.reference_recommendation_id,
          );
          const divergent = Boolean(
            pt.robust_recommendation_id &&
              pt.robust_recommendation_id !== pt.reference_recommendation_id,
          );
          const tip = [
            `Decision #${pt.sequence} · Cutoff ${formatCutoff(pt.cutoff_ms)}`,
            `Reference: ${pt.reference_recommendation_id}`,
            pt.robust_recommendation_id ? `Robust: ${pt.robust_recommendation_id}` : null,
            changed ? "Recommendation changed from prior cutoff" : null,
          ]
            .filter(Boolean)
            .join(" · ");

          return (
            <button
              key={pt.sequence}
              type="button"
              className={`timeline-node ${active ? "active" : ""}`}
              onClick={() => selectDecisionIndex(idx)}
              title={tip}
            >
              <span
                className={`timeline-node-dot ${divergent ? "divergent" : ""} ${changed ? "changed" : ""}`}
              />
              <span>
                #{pt.sequence} · {formatCutoff(pt.cutoff_ms)}
              </span>
              <span className="text-muted" style={{ fontSize: "10px" }}>
                {pt.reference_recommendation_id}
              </span>
            </button>
          );
        })}
      </div>

      <div className="timeline-meta">
        <span>
          Step {decisionIndex + 1}/{decisions.length}
        </span>
        {frame && <span>Age: {frame.decision_age_ms} ms</span>}
      </div>
    </footer>
  );
}
