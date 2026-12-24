"""Packaged browser assets; no external scripts, fonts or CDN dependencies."""

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F1-RSAI | Live Race Strategy Desk</title>
<link rel="stylesheet" href="/dashboard.css">
<script defer src="/dashboard.js"></script>
</head>
<body>
<div class="f1-top-stripe" aria-hidden="true"></div>

<header class="topbar">
  <div class="brand-group">
    <div class="f1-emblem" aria-hidden="true">
      <span class="f1-blade blade-1"></span>
      <span class="f1-blade blade-2"></span>
    </div>
    <div class="brand-text">
      <h1>F1<span>RSAI</span></h1>
      <span class="subtitle">Race Strategy Pit Wall</span>
    </div>
    <div class="session-chip" id="session">Loading session evidence...</div>
  </div>

  <div class="header-telemetry" id="header-conditions"
    aria-label="Track status summary"></div>

  <div class="compliance-group">
    <span class="badge badge-source" id="source-badge">DATA: PENDING</span>
    <span class="badge badge-research">RESEARCH · READ ONLY</span>
  </div>
</header>

<section class="playback-bar" aria-label="Driver and decision history playback">
  <div class="control-cluster driver-cluster">
    <label for="driver">Focus Car</label>
    <div class="driver-select-wrap">
      <select id="driver" class="sr-select" aria-label="Focus driver"></select>
      <div class="driver-pills" id="driver-pills" role="group"
        aria-label="Quick driver switch"></div>
    </div>
  </div>

  <div class="control-cluster timeline-cluster">
    <div class="timeline-head">
      <label for="decision">Decision History Replay</label>
      <span class="meta-inline" id="decision-age-inline">Age: —</span>
    </div>
    <div class="timeline-controls">
      <select id="decision" class="decision-select"></select>
      <div class="timeline-track" id="timeline-track" role="group"
        aria-label="Decision cutoff timeline"></div>
    </div>
  </div>

  <div class="control-cluster transport-cluster">
    <div class="transport-meta">
      <span class="live-led" id="live-led" aria-hidden="true"></span>
      <span id="status" class="status-pill" role="status" aria-live="polite">
        Initializing...
      </span>
    </div>
    <div class="buttons">
      <button id="previous" type="button" disabled title="Previous decision">Prev</button>
      <button id="play" type="button" disabled title="Play or pause history">Play</button>
      <button id="next" type="button" disabled title="Next decision">Next</button>
      <button id="latest" type="button" disabled title="Jump to latest">Latest</button>
    </div>
  </div>
</section>

<div class="notice-strip" role="note">
  <span class="notice-tag">SYNTHETIC / RESEARCH</span>
  <p id="notice">Waiting for verified dashboard evidence.</p>
  <button id="jump-provenance" type="button" class="link-btn">
    Provenance &amp; Digests
  </button>
</div>

<main id="content" hidden>
  <div class="workstation-grid">
    <aside class="left-rail" aria-label="Race timing and track conditions">
      <section class="panel panel-f1-accent reveal-1 tower-panel">
        <div class="panel-head">
          <div>
            <h2>Live Timing Tower</h2>
            <span class="panel-sub" id="lap-progress">Lap — / —</span>
          </div>
          <span class="pill pill-obs">OBSERVED</span>
        </div>
        <div class="tower-legend">
          <span>Click any car to focus</span>
          <span class="freshness-key">
            <i class="dot dot-current"></i>Cur
            <i class="dot dot-stale"></i>Stale
            <i class="dot dot-missing"></i>Miss
          </span>
        </div>
        <div id="timing" class="tower-body"></div>
      </section>

      <section class="panel reveal-2 conditions-panel">
        <div class="panel-head">
          <h2>Weather &amp; Race Control</h2>
          <span class="pill pill-obs">FIA / TRACK</span>
        </div>
        <div id="flag-banner" class="flag-banner flag-unknown"></div>
        <div id="conditions" class="conditions-grid"></div>
      </section>

      <section class="panel reveal-3 uncertainty-panel">
        <div class="panel-head">
          <h2>Uncertainty &amp; Governance</h2>
          <span class="pill pill-warn">UNCALIBRATED</span>
        </div>
        <div id="uncertainty-summary" class="uncertainty-list"></div>
      </section>
    </aside>

    <div class="main-deck">
      <section class="command-deck reveal-1" aria-label="Strategy recommendation and comparison">
        <div class="panel panel-f1-hero rec-panel">
          <div class="panel-head">
            <div>
              <h2>Reference Strategy Call</h2>
              <span class="panel-sub" id="rec-reason-sub"></span>
            </div>
            <span class="pill pill-red">SIMULATED CALL</span>
          </div>
          <div id="recommendation" class="rec-body"></div>
        </div>

        <div class="panel panel-f1-purple compare-panel">
          <div class="panel-head">
            <div>
              <h2>Reference vs. Robust Comparison</h2>
              <span class="panel-sub" id="robust-sub">Across supplied stress cases</span>
            </div>
            <span id="alignment-badge" class="pill pill-neutral">PENDING</span>
          </div>
          <div id="comparison" class="compare-body"></div>
        </div>
      </section>

      <section class="charts-deck reveal-2" aria-label="Distribution and pit timelines">
        <div class="panel chart-panel">
          <div class="panel-head">
            <div>
              <h2>Finishing-Position Distribution</h2>
              <span class="panel-sub">
                Empirical P05–P95 range · P50 median · Mean (lower is better; not calibrated)
              </span>
            </div>
            <span class="pill pill-sim" id="dist-trials-pill">0 TRIALS</span>
          </div>
          <div class="chart-legend">
            <span><i class="swatch swatch-ref"></i>Reference</span>
            <span><i class="swatch swatch-rob"></i>Robust</span>
            <span><i class="swatch swatch-elig"></i>Eligible</span>
            <span><i class="swatch swatch-rej"></i>Rejected</span>
            <span><i class="swatch swatch-med"></i>P50</span>
            <span><i class="swatch swatch-mean"></i>Mean</span>
          </div>
          <div class="canvas-wrap">
            <canvas id="position-chart" width="640" height="220"
              aria-label="Empirical finishing position ranges"
              role="img"></canvas>
          </div>
        </div>

        <div class="panel timeline-panel">
          <div class="panel-head">
            <div>
              <h2>Pit-Stop Strategy Timelines</h2>
              <span class="panel-sub" id="pit-timeline-sub">
                Observed stint history vs. initial planned stops
              </span>
            </div>
            <span class="pill pill-obs" id="pit-cutoff-pill">CUTOFF L—</span>
          </div>
          <div class="chart-legend">
            <span><i class="swatch swatch-tyre-s"></i>Soft</span>
            <span><i class="swatch swatch-tyre-m"></i>Med</span>
            <span><i class="swatch swatch-tyre-h"></i>Hard</span>
            <span><i class="swatch swatch-tyre-i"></i>Inter</span>
            <span><i class="swatch swatch-tyre-w"></i>Wet</span>
            <span><i class="swatch swatch-plan"></i>Planned</span>
          </div>
          <div id="pit-timelines" class="pit-timelines"></div>
        </div>
      </section>

      <section class="panel sensitivity-panel reveal-3"
        aria-label="Scenario and policy sensitivity">
        <div class="panel-head">
          <div>
            <h2>Scenario &amp; Policy Sensitivity</h2>
            <span class="panel-sub" id="sensitivity-note">
              Unweighted stress-case results.
            </span>
          </div>
          <div class="tab-bar" role="tablist" aria-label="Sensitivity views">
            <button type="button" class="tab-btn active" data-sens-tab="scenarios"
              role="tab" aria-selected="true">Scenarios</button>
            <button type="button" class="tab-btn" data-sens-tab="robust"
              role="tab" aria-selected="false">Robust Ranking</button>
            <button type="button" class="tab-btn" data-sens-tab="policies"
              role="tab" aria-selected="false">Policy What-Ifs</button>
          </div>
        </div>

        <div class="sensitivity-grid">
          <div class="sens-visual-col">
            <div class="canvas-wrap">
              <canvas id="sensitivity-chart" width="540" height="220"
                aria-label="Scenario and policy sensitivity impact"
                role="img"></canvas>
            </div>
          </div>
          <div class="sens-table-col">
            <div id="sensitivity" class="scroll pane-animate"></div>
          </div>
        </div>
      </section>

      <section class="workbench-deck reveal-4" aria-label="Alternatives and deep-dive inspector">
        <div class="panel alternatives-panel">
          <div class="panel-head">
            <div>
              <h2>Ranked Strategy Alternatives</h2>
              <span class="panel-sub">Click any row to inspect gates &amp; clock accounting</span>
            </div>
            <span class="pill pill-sim" id="alt-count-pill">0 OPTIONS</span>
          </div>
          <div id="alternatives" class="scroll"></div>
        </div>

        <div class="panel inspector-panel">
          <div class="panel-head inspector-head">
            <div>
              <h2>Strategy Evidence Inspector</h2>
              <span class="panel-sub" id="inspector-sub">Policy gates &amp; paired accounting</span>
            </div>
            <div class="inspector-select-wrap">
              <label for="alternative" class="sr-only">Inspect strategy</label>
              <select id="alternative"></select>
            </div>
          </div>

          <div id="selected" class="mini-kpi-grid"></div>

          <div class="tab-bar inspector-tabs" role="tablist" aria-label="Inspector sections">
            <button type="button" class="tab-btn active" data-insp-tab="gates"
              role="tab" aria-selected="true">Eligibility &amp; Plan</button>
            <button type="button" class="tab-btn" data-insp-tab="clock"
              role="tab" aria-selected="false">Clock Accounting</button>
          </div>

          <div id="insp-pane-gates" class="insp-pane pane-animate">
            <div id="paired-bar" class="paired-bar-wrap"></div>
            <div id="gates" class="gates-grid"></div>
            <h3>Initial Remaining Pit Plan</h3>
            <div id="plan" class="scroll"></div>
          </div>

          <div id="insp-pane-clock" class="insp-pane pane-animate" hidden>
            <p id="clock-note" class="muted"></p>
            <div class="canvas-wrap">
              <canvas id="clock-chart" width="560" height="190"
                role="img" aria-label="Signed clock component gains"></canvas>
            </div>
            <div id="factors" class="scroll"></div>
          </div>
        </div>
      </section>

      <details id="provenance-drawer" class="panel provenance-panel reveal-4">
        <summary class="provenance-summary">
          <span>Evidence Provenance, Cryptographic Digests &amp; Model Assumptions</span>
          <span class="provenance-preview" id="provenance-preview"></span>
        </summary>
        <div id="provenance" class="provenance-body"></div>
      </details>
    </div>
  </div>
</main>

<footer>
  <span class="footer-brand">F1-RSAI</span>
  <span class="sep">·</span>
  <span>Research Decision Support System</span>
  <span class="sep">·</span>
  <span>Read-only observational &amp; simulated analysis</span>
  <span class="sep">·</span>
  <span>Historical calibration not established</span>
  <span class="sep">·</span>
  <span>No production deployment authorization</span>
</footer>
</body>
</html>
"""

CSS = """
:root {
  color-scheme: dark;
  --f1-red: #e10600;
  --f1-red-bright: #ff241d;
  --f1-red-bg: rgba(225, 6, 0, 0.14);
  --f1-red-bd: rgba(225, 6, 0, 0.55);
  --bg: #0a0a0f;
  --bg-elev: #111118;
  --panel: #15151f;
  --panel-2: #1c1c29;
  --panel-3: #242434;
  --border: #282838;
  --border-hi: #3f3f57;
  --fg: #ffffff;
  --fg-dim: #d4d4e0;
  --muted: #8b8ba0;
  --green: #00e572;
  --green-bg: rgba(0, 229, 114, 0.12);
  --green-bd: rgba(0, 229, 114, 0.42);
  --purple: #b86bff;
  --purple-bg: rgba(184, 107, 255, 0.13);
  --purple-bd: rgba(184, 107, 255, 0.48);
  --yellow: #ffd100;
  --yellow-bg: rgba(255, 209, 0, 0.13);
  --yellow-bd: rgba(255, 209, 0, 0.45);
  --red: #ff4d4f;
  --red-bg: rgba(255, 77, 79, 0.14);
  --red-bd: rgba(255, 77, 79, 0.45);
  --tyre-soft: #ff1e1e;
  --tyre-medium: #ffd100;
  --tyre-hard: #f4f4f6;
  --tyre-inter: #39b54a;
  --tyre-wet: #0090ff;
  --tyre-unknown: #7e7e94;
  --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
  --mono: 'Cascadia Mono', 'Consolas', ui-monospace, SFMono-Regular, monospace;
  --sans: 'Segoe UI', system-ui, -apple-system, Roboto, sans-serif;
}

* { box-sizing: border-box; }

html, body {
  margin: 0;
  padding: 0;
  min-height: 100%;
  background-color: var(--bg);
  background-image:
    radial-gradient(ellipse 75% 32% at 50% -8%, rgba(225, 6, 0, 0.13), transparent 70%),
    radial-gradient(ellipse 45% 28% at 90% 10%, rgba(184, 107, 255, 0.06), transparent 65%);
  color: var(--fg);
  font: 13px/1.45 var(--sans);
  -webkit-font-smoothing: antialiased;
}

h1, h2, h3, p { margin: 0; }

h1 {
  font-size: 20px;
  font-weight: 900;
  font-style: italic;
  letter-spacing: 0.04em;
  line-height: 1;
  color: #ffffff;
}

h1 span {
  color: var(--f1-red);
  margin-left: 3px;
}

h2 {
  font-size: 11.5px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--fg);
}

h3 {
  font-size: 10.5px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: var(--muted);
  margin: 14px 0 8px;
}

.sr-only, .sr-select {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
}

/* Emergent Motion Keyframes */
@keyframes speedSweep {
  0% { background-position: 0% 50%; }
  100% { background-position: 200% 50%; }
}

@keyframes f1Reveal {
  0% {
    opacity: 0;
    transform: translateY(14px) scale(0.992);
  }
  100% {
    opacity: 1;
    transform: translateY(0) scale(1);
  }
}

@keyframes paneFade {
  0% {
    opacity: 0;
    transform: translateY(6px);
  }
  100% {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes dataRefresh {
  0% {
    opacity: 0.55;
    transform: translateY(3px);
  }
  100% {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes ledPulse {
  0%, 100% {
    opacity: 1;
    box-shadow: 0 0 0 0 rgba(225, 6, 0, 0.7), 0 0 8px var(--f1-red);
  }
  50% {
    opacity: 0.72;
    box-shadow: 0 0 0 5px rgba(225, 6, 0, 0), 0 0 4px var(--f1-red);
  }
}

@keyframes warnGlow {
  0%, 100% { box-shadow: 0 0 0 0 rgba(255, 209, 0, 0.35); }
  50% { box-shadow: 0 0 0 4px rgba(255, 209, 0, 0); }
}

@keyframes stintGrow {
  0% {
    opacity: 0;
    transform: scaleX(0.25);
  }
  100% {
    opacity: 1;
    transform: scaleX(1);
  }
}

.reveal-1 { animation: f1Reveal 0.48s var(--ease-out) both; }
.reveal-2 { animation: f1Reveal 0.56s var(--ease-out) 0.06s both; }
.reveal-3 { animation: f1Reveal 0.62s var(--ease-out) 0.12s both; }
.reveal-4 { animation: f1Reveal 0.68s var(--ease-out) 0.18s both; }
.pane-animate { animation: paneFade 0.28s var(--ease-out) both; }
.data-flash { animation: dataRefresh 0.32s var(--ease-out) both; }

/* Official F1 Top Racing Stripe */
.f1-top-stripe {
  height: 3px;
  width: 100%;
  background: linear-gradient(
    90deg,
    #b80500 0%,
    #e10600 32%,
    #ff4c40 50%,
    #e10600 68%,
    #b80500 100%
  );
  background-size: 200% 100%;
  animation: speedSweep 5.5s linear infinite;
}

/* Top Broadcast Bar */
.topbar {
  position: sticky;
  top: 0;
  z-index: 30;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  padding: 10px 20px;
  background: rgba(18, 18, 27, 0.92);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.45);
}

.brand-group {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.f1-emblem {
  display: flex;
  align-items: center;
  gap: 3px;
  padding-right: 2px;
}

.f1-blade {
  display: block;
  height: 24px;
  transform: skewX(-20deg);
  border-radius: 1px;
  transition: transform 0.25s var(--ease-out);
}

.brand-group:hover .blade-1 { transform: skewX(-20deg) translateX(1px); }
.brand-group:hover .blade-2 { transform: skewX(-20deg) translateX(2px); }

.blade-1 { width: 7px; background: var(--f1-red); }
.blade-2 { width: 4px; background: #ffffff; }

.brand-text {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.subtitle {
  font-size: 9px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.13em;
  color: var(--muted);
}

.session-chip {
  padding: 5px 12px;
  background: #0e0e15;
  border: 1px solid var(--border);
  border-left: 3px solid var(--f1-red);
  border-radius: 4px;
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 700;
  color: var(--fg);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 420px;
}

.header-telemetry {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
}

.ht-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 9px;
  border-radius: 4px;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: 0.05em;
  border: 1px solid var(--border);
  background: #0e0e15;
  color: var(--fg-dim);
  transition: border-color 0.2s var(--ease-out), background-color 0.2s var(--ease-out);
}

.ht-chip.ht-green { border-color: var(--green-bd); background: var(--green-bg); color: var(--green); }
.ht-chip.ht-yellow { border-color: var(--yellow-bd); background: var(--yellow-bg); color: var(--yellow); }
.ht-chip.ht-red { border-color: var(--f1-red-bd); background: var(--f1-red-bg); color: var(--f1-red-bright); }
.ht-chip.ht-wet { border-color: rgba(0, 144, 255, 0.45); background: rgba(0, 144, 255, 0.13); color: #4db3ff; }

.compliance-group {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-shrink: 0;
}

.badge {
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: 0.06em;
  padding: 4px 9px;
  border-radius: 4px;
  white-space: nowrap;
}

.badge-source {
  color: var(--yellow);
  background: var(--yellow-bg);
  border: 1px solid var(--yellow-bd);
}

.badge-research {
  color: #ffffff;
  background: var(--f1-red);
  border: 1px solid var(--f1-red-bright);
}

/* Playback Control Strip */
.playback-bar {
  display: grid;
  grid-template-columns: auto minmax(280px, 1fr) auto;
  gap: 18px;
  align-items: center;
  padding: 10px 20px;
  background: var(--bg-elev);
  border-bottom: 1px solid var(--border);
}

.control-cluster {
  display: flex;
  flex-direction: column;
  gap: 5px;
  min-width: 0;
}

.control-cluster label {
  font-size: 10px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--muted);
}

.driver-select-wrap {
  display: flex;
  align-items: center;
  gap: 6px;
  position: relative;
}

.driver-pills {
  display: flex;
  gap: 5px;
  flex-wrap: wrap;
}

.drv-pill {
  padding: 5px 12px;
  border-radius: 4px;
  border: 1px solid var(--border);
  background: var(--panel);
  color: var(--fg-dim);
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 800;
  cursor: pointer;
  min-height: 30px;
  transition: all 0.2s var(--ease-out);
}

.drv-pill:hover {
  border-color: var(--border-hi);
  color: #ffffff;
  transform: translateY(-1px);
}

.drv-pill.active {
  background: var(--f1-red);
  border-color: var(--f1-red-bright);
  color: #ffffff;
  box-shadow: 0 3px 12px rgba(225, 6, 0, 0.35);
}

.drv-pill.divergent {
  box-shadow: inset 0 -2px 0 var(--yellow);
}

.drv-pill.active.divergent {
  box-shadow: inset 0 -2px 0 var(--yellow), 0 3px 12px rgba(225, 6, 0, 0.35);
}

.timeline-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}

.meta-inline {
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
}

.timeline-controls {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}

.decision-select {
  width: 245px;
  flex-shrink: 0;
}

.timeline-track {
  display: flex;
  align-items: center;
  gap: 8px;
  overflow-x: auto;
  padding: 2px 0;
  flex: 1;
}

.step-node {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 11px;
  border-radius: 4px;
  border: 1px solid var(--border);
  background: var(--panel);
  color: var(--fg-dim);
  font-family: var(--mono);
  font-size: 11px;
  cursor: pointer;
  white-space: nowrap;
  min-height: 30px;
  transition: all 0.2s var(--ease-out);
}

.step-node:hover {
  border-color: var(--border-hi);
  color: #ffffff;
  transform: translateY(-1px);
}

.step-node.active {
  border-color: var(--f1-red);
  background: var(--f1-red-bg);
  color: #ffffff;
  box-shadow: 0 0 0 1px rgba(225, 6, 0, 0.3);
}

.step-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--green);
  flex-shrink: 0;
}

.step-dot.div { background: var(--yellow); }

.transport-cluster {
  align-items: flex-end;
}

.transport-meta {
  display: flex;
  align-items: center;
  gap: 7px;
}

.live-led {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--f1-red);
  animation: ledPulse 2.4s ease-in-out infinite;
}

.status-pill {
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 700;
  color: var(--fg);
}

.buttons {
  display: flex;
  gap: 6px;
}

select, button {
  font: 12px/1.2 var(--sans);
  background: var(--panel-2);
  color: var(--fg);
  border: 1px solid var(--border-hi);
  padding: 5px 11px;
  border-radius: 4px;
  min-height: 30px;
  transition: all 0.18s var(--ease-out);
}

select {
  font-family: var(--mono);
  font-size: 11px;
  max-width: 100%;
}

button {
  cursor: pointer;
  font-weight: 700;
}

button:hover:not(:disabled) {
  border-color: var(--f1-red);
  color: #ffffff;
  background: var(--panel-3);
  transform: translateY(-1px);
}

button:active:not(:disabled) {
  transform: scale(0.97);
}

button.playing {
  background: var(--f1-red);
  border-color: var(--f1-red-bright);
  color: #ffffff;
  box-shadow: 0 3px 12px rgba(225, 6, 0, 0.35);
}

button:disabled { opacity: 0.35; cursor: default; transform: none; }

:focus-visible {
  outline: 2px solid var(--f1-red);
  outline-offset: 2px;
}

/* Notice strip */
.notice-strip {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 20px;
  background: rgba(255, 209, 0, 0.06);
  border-bottom: 1px solid rgba(255, 209, 0, 0.22);
  color: #f7df8d;
  font-size: 12px;
}

.notice-tag {
  font-family: var(--mono);
  font-size: 9px;
  font-weight: 900;
  letter-spacing: 0.08em;
  padding: 2px 6px;
  border-radius: 3px;
  background: var(--yellow);
  color: #0a0a0f;
  flex-shrink: 0;
}

.notice-strip p { flex: 1; }

.link-btn {
  background: transparent;
  border: 1px solid rgba(255, 209, 0, 0.42);
  color: #ffe58f;
  font-size: 11px;
  padding: 3px 10px;
  min-height: 24px;
}

.link-btn:hover {
  border-color: var(--yellow);
  color: #ffffff;
  background: rgba(255, 209, 0, 0.14);
}

/* Main workstation grid */
main {
  max-width: 1840px;
  margin: 0 auto;
  padding: 16px 20px 20px;
}

.workstation-grid {
  display: grid;
  grid-template-columns: 350px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}

.left-rail {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
}

.main-deck {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
}

/* Official F1 Panels & Signature Corner-Notch Frames */
.panel {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px 12px 6px 6px;
  padding: 14px 16px;
  min-width: 0;
  transition: border-color 0.24s var(--ease-out), box-shadow 0.24s var(--ease-out);
}

.panel:hover {
  border-color: var(--border-hi);
}

.panel-f1-accent {
  border-top: 2px solid var(--f1-red);
  border-right: 2px solid var(--f1-red);
  border-top-right-radius: 16px;
}

.panel-f1-accent:hover {
  border-top-color: var(--f1-red-bright);
  border-right-color: var(--f1-red-bright);
}

.panel-f1-hero {
  border-top: 3px solid var(--f1-red);
  border-right: 3px solid var(--f1-red);
  border-top-right-radius: 18px;
  background: linear-gradient(155deg, rgba(225, 6, 0, 0.14) 0%, var(--panel) 54%);
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.32);
}

.panel-f1-hero:hover {
  border-top-color: var(--f1-red-bright);
  border-right-color: var(--f1-red-bright);
  box-shadow: 0 10px 32px rgba(225, 6, 0, 0.14);
}

.panel-f1-purple {
  border-top: 3px solid var(--purple);
  border-right: 3px solid var(--purple);
  border-top-right-radius: 18px;
  background: linear-gradient(155deg, rgba(184, 107, 255, 0.12) 0%, var(--panel) 54%);
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.32);
}

.panel-f1-purple:hover {
  border-top-color: #cb8cff;
  border-right-color: #cb8cff;
}

.panel-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px;
  padding-bottom: 10px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--border);
}

.panel-sub {
  display: block;
  font-size: 11px;
  color: var(--muted);
  margin-top: 2px;
}

.pill {
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: 0.06em;
  padding: 3px 8px;
  border-radius: 4px;
  white-space: nowrap;
  flex-shrink: 0;
}

.pill-red { color: #ffffff; background: var(--f1-red); border: 1px solid var(--f1-red-bright); }
.pill-obs { color: var(--fg-dim); background: var(--panel-2); border: 1px solid var(--border-hi); }
.pill-sim { color: var(--green); background: var(--green-bg); border: 1px solid var(--green-bd); }
.pill-purple { color: var(--purple); background: var(--purple-bg); border: 1px solid var(--purple-bd); }
.pill-warn { color: var(--yellow); background: var(--yellow-bg); border: 1px solid var(--yellow-bd); }
.pill-warn-pulse { animation: warnGlow 2.4s ease-in-out infinite; }
.pill-bad { color: var(--red); background: var(--red-bg); border: 1px solid var(--red-bd); }
.pill-neutral { color: var(--fg-dim); background: var(--panel-2); border: 1px solid var(--border); }

/* Official F1 TV Live Timing Tower */
.tower-legend {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 10px;
  color: var(--muted);
  margin-bottom: 8px;
}

.freshness-key {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
}

.dot-current { background: var(--green); }
.dot-stale { background: var(--yellow); }
.dot-missing { background: #66667a; }
.dot-conflict { background: var(--f1-red-bright); }

.tower-body {
  display: flex;
  flex-direction: column;
  gap: 5px;
  max-height: 460px;
  overflow-y: auto;
}

.tower-hdr, .tower-row {
  display: grid;
  grid-template-columns: 30px 54px 62px 42px 1fr 48px 14px;
  align-items: center;
  gap: 6px;
  padding: 6px 8px;
  font-variant-numeric: tabular-nums;
}

.tower-hdr {
  font-size: 10px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  border-bottom: 1px solid var(--border);
  padding-top: 2px;
  padding-bottom: 6px;
}

.tower-row {
  background: #0f0f17;
  border: 1px solid var(--border);
  border-left: 3px solid #35354a;
  border-radius: 4px;
  font-family: var(--mono);
  font-size: 11px;
  cursor: pointer;
  transition: all 0.2s var(--ease-out);
}

.tower-row:hover {
  border-color: var(--border-hi);
  border-left-color: var(--f1-red);
  background: var(--panel-2);
  transform: translateX(2px);
}

.tower-row.focused {
  background: rgba(225, 6, 0, 0.14);
  border-color: var(--f1-red-bd);
  border-left: 4px solid var(--f1-red);
}

.tower-row.retired { opacity: 0.48; }

.pos-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 21px;
  border-radius: 3px;
  font-weight: 900;
  font-size: 11px;
  background: #232332;
  color: #ffffff;
}

.pos-1 { background: #ffffff; color: #0a0a0f; }
.pos-2 { background: #c9c9d6; color: #0a0a0f; }
.pos-3 { background: #d68b52; color: #0a0a0f; }

.drv-cell {
  display: flex;
  flex-direction: column;
  line-height: 1.1;
}

.drv-code { font-weight: 900; color: #ffffff; letter-spacing: 0.04em; }
.drv-flags { font-size: 9px; color: var(--yellow); font-weight: 800; }

.tyre-cell {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.tyre-ring {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  border-radius: 50%;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 900;
  border: 2.5px solid var(--tyre-unknown);
  color: #ffffff;
  background: #08080d;
  flex-shrink: 0;
  transition: transform 0.2s var(--ease-out);
}

.tower-row:hover .tyre-ring { transform: scale(1.08); }

.tyre-soft { border-color: var(--tyre-soft); color: #ff6b6b; }
.tyre-medium { border-color: var(--tyre-medium); color: var(--tyre-medium); }
.tyre-hard { border-color: var(--tyre-hard); color: #ffffff; }
.tyre-intermediate { border-color: var(--tyre-inter); color: #4ee466; }
.tyre-wet { border-color: var(--tyre-wet); color: #4db3ff; }
.tyre-unknown { border-color: var(--tyre-unknown); color: var(--muted); }

.tyre-age { font-size: 10px; color: var(--fg-dim); font-weight: 700; }
.gap-cell { color: #ffffff; font-weight: 700; text-align: right; }
.lap-cell { color: var(--muted); text-align: center; }
.last-cell { color: var(--muted); font-size: 10px; text-align: right; }

/* FIA Weather & Race Control */
.flag-banner {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px 11px;
  border-radius: 4px;
  margin-bottom: 10px;
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 900;
  letter-spacing: 0.08em;
  border: 1px solid var(--border);
}

.flag-green { background: var(--green-bg); border-color: var(--green-bd); color: var(--green); }
.flag-yellow, .flag-safety_car, .flag-virtual_safety_car {
  background: var(--yellow-bg);
  border-color: var(--yellow-bd);
  color: var(--yellow);
}
.flag-red { background: var(--f1-red); border-color: var(--f1-red-bright); color: #ffffff; }
.flag-unknown { background: var(--panel-2); border-color: var(--border); color: var(--muted); }

.flag-status-tag {
  font-size: 10px;
  font-weight: 700;
  opacity: 0.9;
}

.conditions-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}

.cond-cell {
  background: #0f0f17;
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 8px 10px;
}

.cond-label {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  margin-bottom: 4px;
}

.cond-val {
  font-family: var(--mono);
  font-size: 13px;
  font-weight: 800;
  color: var(--fg);
}

.cond-val.val-wet { color: #4db3ff; }
.cond-val.val-warn { color: var(--yellow); }
.cond-val.val-missing { color: var(--muted); font-weight: 500; }

/* Clean Uncertainty & Governance List */
.uncertainty-list {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.unc-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 6px 2px;
  border-bottom: 1px solid rgba(40, 40, 56, 0.7);
  font-size: 11.5px;
}

.unc-row:last-child { border-bottom: 0; padding-bottom: 0; }
.unc-row span { color: var(--muted); }
.unc-row strong {
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 700;
  color: var(--fg);
}

/* Command Deck (Row 1) */
.command-deck {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr);
  gap: 16px;
}

.rec-hero {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 12px;
}

.rec-title {
  font-family: var(--mono);
  font-size: 22px;
  font-weight: 900;
  color: #ffffff;
  letter-spacing: 0.02em;
  overflow-wrap: anywhere;
}

.rec-action-pills {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.plan-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 4px;
  background: #0d0d14;
  border: 1px solid var(--f1-red-bd);
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 800;
  color: #ffffff;
}

.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
}

.kpi-box {
  background: rgba(12, 12, 18, 0.72);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 8px 10px;
  transition: border-color 0.2s var(--ease-out);
}

.kpi-box:hover { border-color: var(--border-hi); }

.kpi-box small {
  display: block;
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}

.kpi-box strong {
  display: block;
  font-family: var(--mono);
  font-size: 16px;
  font-weight: 800;
  color: #ffffff;
  margin-top: 3px;
}

.kpi-box em {
  display: block;
  font-style: normal;
  font-size: 10px;
  color: var(--muted);
  margin-top: 2px;
}

/* Reference vs Robust Comparison */
.compare-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

.cmp-card {
  background: rgba(13, 13, 20, 0.78);
  border: 1px solid var(--border);
  border-radius: 5px 10px 5px 5px;
  padding: 10px 12px;
  transition: border-color 0.2s var(--ease-out), transform 0.2s var(--ease-out);
}

.cmp-card:hover { transform: translateY(-1px); border-color: var(--border-hi); }
.cmp-card.cmp-ref { border-top: 2px solid var(--f1-red); }
.cmp-card.cmp-rob { border-top: 2px solid var(--purple); }

.cmp-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  margin-bottom: 5px;
}

.cmp-role {
  font-size: 10px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
}

.cmp-id {
  font-family: var(--mono);
  font-size: 13.5px;
  font-weight: 900;
  color: #ffffff;
  margin-bottom: 8px;
  overflow-wrap: anywhere;
}

.cmp-metrics {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 5px 10px;
  font-family: var(--mono);
  font-size: 11px;
}

.cmp-row {
  display: flex;
  justify-content: space-between;
  gap: 4px;
  border-bottom: 1px solid rgba(40, 40, 56, 0.7);
  padding-bottom: 3px;
}

.cmp-row span:first-child { color: var(--muted); font-family: var(--sans); font-size: 10px; }

.mini-btn {
  padding: 2px 8px;
  font-size: 10px;
  min-height: 22px;
  border-radius: 3px;
}

/* Charts Deck (Row 2) */
.charts-deck {
  display: grid;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
  gap: 16px;
}

.chart-legend {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  font-size: 11px;
  color: var(--muted);
  margin-bottom: 8px;
}

.chart-legend span {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.swatch {
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 2px;
}

.swatch-ref { background: var(--f1-red); }
.swatch-rob { background: var(--purple); }
.swatch-elig { background: var(--green); }
.swatch-rej { background: #6b6b80; }
.swatch-med { background: #ffffff; border-radius: 50%; }
.swatch-mean { background: var(--yellow); transform: rotate(45deg); width: 7px; height: 7px; }
.swatch-tyre-s { background: var(--tyre-soft); border-radius: 50%; }
.swatch-tyre-m { background: var(--tyre-medium); border-radius: 50%; }
.swatch-tyre-h { background: var(--tyre-hard); border-radius: 50%; }
.swatch-tyre-i { background: var(--tyre-inter); border-radius: 50%; }
.swatch-tyre-w { background: var(--tyre-wet); border-radius: 50%; }
.swatch-plan { background: transparent; border: 1px dashed var(--fg-dim); }

.canvas-wrap {
  width: 100%;
  background: #0f0f17;
  border: 1px solid var(--border);
  border-radius: 5px;
  overflow: hidden;
}

canvas {
  display: block;
  width: 100%;
  height: auto;
  cursor: pointer;
}

.pit-timelines {
  background: #0f0f17;
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 8px;
  overflow-x: auto;
}

.pit-svg {
  display: block;
  width: 100%;
  height: auto;
}

.pit-row-hit { cursor: pointer; }
.pit-row-hit rect.pit-row-bg { transition: fill 0.2s var(--ease-out); }
.pit-row-hit:hover rect.pit-row-bg { fill: #202030; }

.stint-bar {
  transform-box: fill-box;
  transform-origin: left center;
  animation: stintGrow 0.45s var(--ease-out) both;
}

/* Sensitivity Panel (Row 3) */
.sensitivity-grid {
  display: grid;
  grid-template-columns: minmax(0, 0.95fr) minmax(0, 1.05fr);
  gap: 16px;
  align-items: start;
}

.tab-bar {
  display: flex;
  gap: 5px;
  flex-wrap: wrap;
}

.tab-btn {
  padding: 4px 11px;
  font-size: 11px;
  font-weight: 700;
  min-height: 26px;
  border-radius: 4px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  color: var(--muted);
}

.tab-btn.active {
  background: var(--f1-red);
  border-color: var(--f1-red-bright);
  color: #ffffff;
  box-shadow: 0 2px 10px rgba(225, 6, 0, 0.32);
}

/* Workbench Deck (Row 4) */
.workbench-deck {
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr);
  gap: 16px;
  align-items: start;
}

.inspector-head {
  align-items: center;
}

.inspector-select-wrap {
  min-width: 180px;
}

.mini-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 10px;
}

.inspector-tabs {
  margin-bottom: 10px;
}

.paired-bar-wrap {
  margin-bottom: 10px;
}

.gates-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 10px;
}

.gate-card {
  background: #0f0f17;
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 8px 10px;
  transition: border-color 0.2s var(--ease-out);
}

.gate-card.gate-pass { border-left: 3px solid var(--green); }
.gate-card.gate-fail { border-left: 3px solid var(--f1-red); }

.gate-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  margin-bottom: 4px;
}

.gate-name {
  font-size: 10px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--fg-dim);
}

.gate-vals {
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
}

.gate-vals strong { color: #ffffff; }

/* Tables */
.scroll { overflow-x: auto; }

table {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
  font-size: 12px;
}

th {
  font-size: 10px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--muted);
  background: #0f0f17;
  text-align: left;
  white-space: nowrap;
}

th, td {
  padding: 7px 9px;
  border-bottom: 1px solid var(--border);
  vertical-align: middle;
}

td {
  font-family: var(--mono);
  font-size: 11px;
  color: var(--fg-dim);
  transition: background-color 0.16s var(--ease-out);
}

tbody tr:last-child td { border-bottom: 0; }

tbody tr.clickable { cursor: pointer; }
tbody tr.clickable:hover td { background: var(--panel-3); color: #ffffff; }

tr.focus-row td { background: rgba(225, 6, 0, 0.14); color: #ffffff; }
tr.focus-row td:first-child { box-shadow: inset 3px 0 0 var(--f1-red); }

tr.robust-row td:first-child { box-shadow: inset 3px 0 0 var(--purple); }

.good { color: var(--green); font-weight: 800; }
.bad { color: var(--red); font-weight: 800; }
.warn { color: var(--yellow); font-weight: 800; }

.tag-inline {
  display: inline-block;
  font-family: var(--mono);
  font-size: 9px;
  font-weight: 900;
  padding: 1px 5px;
  border-radius: 3px;
  margin-left: 5px;
  vertical-align: middle;
}

.tag-ref { background: var(--f1-red); color: #ffffff; }
.tag-rob { background: var(--purple-bg); color: var(--purple); border: 1px solid var(--purple-bd); }
.tag-flip { background: var(--yellow-bg); color: var(--yellow); border: 1px solid var(--yellow-bd); }

.muted {
  color: var(--muted);
  font-size: 12px;
  margin: 4px 0 8px;
}

/* Provenance drawer */
.provenance-summary {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  cursor: pointer;
  font-size: 11px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--fg-dim);
  list-style: none;
}

.provenance-summary::-webkit-details-marker { display: none; }

.provenance-preview {
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 600;
  color: var(--muted);
  text-transform: none;
  letter-spacing: 0;
}

.provenance-body {
  margin-top: 12px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  display: grid;
  grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr);
  gap: 18px;
  animation: paneFade 0.25s var(--ease-out) both;
}

dl {
  display: grid;
  grid-template-columns: 150px minmax(0, 1fr);
  gap: 5px 12px;
  margin: 0;
}

dt {
  font-size: 11px;
  color: var(--muted);
}

dd {
  margin: 0;
  font-family: var(--mono);
  font-size: 11px;
  color: var(--fg-dim);
  overflow-wrap: anywhere;
}

ul.assumptions-list {
  margin: 6px 0;
  padding-left: 18px;
  color: var(--fg-dim);
  font-size: 12px;
}

ul.assumptions-list li { margin-bottom: 4px; }

footer {
  display: flex;
  justify-content: center;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  padding: 12px 20px;
  border-top: 2px solid var(--f1-red);
  background: #12121b;
  color: var(--muted);
  font-size: 11px;
}

.footer-brand {
  font-weight: 900;
  font-style: italic;
  color: #ffffff;
  letter-spacing: 0.06em;
}

.sep { opacity: 0.4; }

[hidden] { display: none !important; }

/* Respect user motion preferences */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}

/* Responsive breakpoints */
@media (max-width: 1260px) {
  .workstation-grid { grid-template-columns: 310px minmax(0, 1fr); }
  .command-deck, .charts-deck, .sensitivity-grid, .workbench-deck {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 960px) {
  .workstation-grid { grid-template-columns: 1fr; }
  .playback-bar { grid-template-columns: 1fr; gap: 10px; }
  .transport-cluster { align-items: flex-start; }
  .provenance-body { grid-template-columns: 1fr; }
}

@media (max-width: 640px) {
  .topbar { padding: 8px 12px; }
  .playback-bar { padding: 8px 12px; }
  main { padding: 10px 12px; }
  .kpi-strip, .mini-kpi-grid, .compare-grid, .gates-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .decision-select { width: 100%; }
  .timeline-controls { flex-direction: column; align-items: stretch; }
  dl { grid-template-columns: 1fr; }
}
"""

JS = """
"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const REDUCED_MOTION = window.matchMedia
  && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const byId = id => document.getElementById(id);
const clear = node => node.replaceChildren();
const missing = value => value === null || value === undefined;

const text = value => missing(value) ? "—" : String(value);

const number = (value, digits = 2) => missing(value)
  ? "—"
  : Number(value).toFixed(digits);

const signed = (value, digits = 2) => {
  if (missing(value)) return "—";
  const num = Number(value);
  return (num > 0 ? "+" : "") + num.toFixed(digits);
};

const percent = value => missing(value)
  ? "—"
  : (100 * value).toFixed(1) + "%";

const pretty = value => missing(value)
  ? "Unavailable"
  : String(value).replaceAll("_", " ");

const boolLabel = (value, yes = "Yes", no = "No") => missing(value)
  ? "Unavailable"
  : value ? yes : no;

const create = (tag, value, cls) => {
  const node = document.createElement(tag);
  if (!missing(value)) node.textContent = String(value);
  if (cls) node.className = cls;
  return node;
};

const svgEl = (tag, attrs = {}, textVal = null) => {
  const node = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, String(v)));
  if (!missing(textVal)) node.textContent = String(textVal);
  return node;
};

function pulseNode(node) {
  if (!node || REDUCED_MOTION) return;
  node.classList.remove("data-flash");
  void node.offsetWidth;
  node.classList.add("data-flash");
}

const activeAnims = new Map();

function animateCanvas(key, durationMs, drawFn) {
  const prev = activeAnims.get(key);
  if (prev) cancelAnimationFrame(prev);
  if (REDUCED_MOTION || durationMs <= 0) {
    drawFn(1);
    return;
  }
  const start = performance.now();
  function tick(now) {
    const raw = Math.min(1, (now - start) / durationMs);
    const eased = 1 - Math.pow(1 - raw, 3);
    drawFn(eased);
    if (raw < 1) {
      activeAnims.set(key, requestAnimationFrame(tick));
    } else {
      activeAnims.delete(key);
    }
  }
  activeAnims.set(key, requestAnimationFrame(tick));
}

const COMPOUND_META = {
  soft: { letter: "S", label: "Soft", color: "#ff1e1e", cls: "tyre-soft" },
  medium: { letter: "M", label: "Medium", color: "#ffd100", cls: "tyre-medium" },
  hard: { letter: "H", label: "Hard", color: "#f4f4f6", cls: "tyre-hard" },
  intermediate: { letter: "I", label: "Inter", color: "#39b54a", cls: "tyre-intermediate" },
  wet: { letter: "W", label: "Wet", color: "#0090ff", cls: "tyre-wet" },
  unknown: { letter: "?", label: "Unknown", color: "#7e7e94", cls: "tyre-unknown" }
};

function compoundInfo(compound) {
  const key = missing(compound) ? "unknown" : String(compound).toLowerCase();
  return COMPOUND_META[key] || COMPOUND_META.unknown;
}

function tyreRing(compound, titleText) {
  const meta = compoundInfo(compound);
  const el = create("span", meta.letter, "tyre-ring " + meta.cls);
  el.title = titleText || meta.label;
  return el;
}

function formatLapTime(seconds) {
  if (missing(seconds)) return "—";
  const s = Number(seconds);
  if (s >= 60) {
    const mins = Math.floor(s / 60);
    const rem = (s - mins * 60).toFixed(3).padStart(6, "0");
    return mins + ":" + rem;
  }
  return s.toFixed(3) + "s";
}

function timeLabel(ms) {
  const totalSec = ms / 1000;
  const mins = Math.floor(totalSec / 60);
  const secs = Math.floor(totalSec % 60);
  const tenths = Math.floor((ms % 1000) / 100);
  return String(mins).padStart(2, "0")
    + ":" + String(secs).padStart(2, "0")
    + "." + tenths;
}

function shortHash(hash) {
  return hash ? hash.slice(0, 10) + "…" : "—";
}

function shortLabel(value, maxLen = 22) {
  return value.length > maxLen ? value.slice(0, maxLen - 1) + "…" : value;
}

function statusDotClass(status) {
  if (status === "current") return "dot dot-current";
  if (status === "stale") return "dot dot-stale";
  if (status === "conflict" || status === "unusable") return "dot dot-conflict";
  return "dot dot-missing";
}

function flagClass(condition) {
  if (condition === "green") return "flag-green";
  if (condition === "yellow") return "flag-yellow";
  if (condition === "safety_car") return "flag-safety_car";
  if (condition === "virtual_safety_car") return "flag-virtual_safety_car";
  if (condition === "red") return "flag-red";
  return "flag-unknown";
}

function flagText(condition) {
  if (missing(condition)) return "CONTROL UNAVAILABLE";
  const map = {
    green: "GREEN FLAG · TRACK CLEAR",
    yellow: "YELLOW FLAG · CAUTION",
    safety_car: "SAFETY CAR DEPLOYED",
    virtual_safety_car: "VIRTUAL SAFETY CAR",
    red: "RED FLAG · SESSION SUSPENDED",
    unknown: "TRACK CONDITION UNKNOWN"
  };
  return map[condition] || pretty(condition).toUpperCase();
}

let catalog = null;
let frame = null;
let requestToken = 0;
let controller = null;
let timer = null;
let hasLoadedOnce = false;
let activeSensTab = "scenarios";
let activeInspTab = "gates";
let positionChartHits = [];

const driverSelect = byId("driver");
const decisionSelect = byId("decision");
const alternativeSelect = byId("alternative");

async function getJSON(path, signal) {
  const response = await fetch(path, { cache: "no-store", signal });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Request failed.");
  }
  return payload;
}

function currentDriver() {
  return catalog.drivers.find(item => item.driver_id === driverSelect.value);
}

function refreshControls() {
  const index = decisionSelect.selectedIndex;
  byId("previous").disabled = index <= 0;
  byId("next").disabled = index < 0 || index >= decisionSelect.options.length - 1;
  byId("latest").disabled = byId("next").disabled;
  byId("play").disabled = decisionSelect.options.length < 2;
  renderTimelineTrack();
  renderDriverPills();
}

function stopPlayback() {
  if (timer !== null) clearInterval(timer);
  timer = null;
  const playBtn = byId("play");
  playBtn.textContent = "Play";
  playBtn.classList.remove("playing");
}

function renderDriverPills() {
  const container = byId("driver-pills");
  clear(container);
  if (!catalog) return;

  catalog.drivers.forEach(d => {
    const last = d.decisions[d.decisions.length - 1];
    const divergent = last.robust_recommendation_id
      && last.robust_recommendation_id !== last.reference_recommendation_id;
    const cls = "drv-pill"
      + (d.driver_id === driverSelect.value ? " active" : "")
      + (divergent ? " divergent" : "");
    const btn = create("button", d.driver_id, cls);
    btn.type = "button";
    btn.title = divergent
      ? d.driver_id + " (Ref vs Robust divergence at latest cutoff)"
      : d.driver_id;
    btn.addEventListener("click", () => selectDriver(d.driver_id));
    container.append(btn);
  });
}

function renderTimelineTrack() {
  const track = byId("timeline-track");
  clear(track);
  if (!catalog) return;

  const drv = currentDriver();
  if (!drv) return;

  drv.decisions.forEach((pt, idx) => {
    const div = pt.robust_recommendation_id
      && pt.robust_recommendation_id !== pt.reference_recommendation_id;
    const active = idx === decisionSelect.selectedIndex;
    const btn = create("button", null, "step-node" + (active ? " active" : ""));
    btn.type = "button";
    btn.title = "#" + pt.sequence + " · " + timeLabel(pt.cutoff_ms)
      + " · Ref: " + pt.reference_recommendation_id
      + (pt.robust_recommendation_id ? " · Robust: " + pt.robust_recommendation_id : "");

    const dot = create("span", null, "step-dot" + (div ? " div" : ""));
    const lbl = create("span", "#" + pt.sequence + " " + timeLabel(pt.cutoff_ms));
    btn.append(dot, lbl);
    btn.addEventListener("click", () => {
      stopPlayback();
      decisionSelect.selectedIndex = idx;
      refreshControls();
      void loadFrame();
    });
    track.append(btn);
  });
}

function populateDecisions() {
  clear(decisionSelect);
  const points = currentDriver().decisions;

  points.forEach(point => decisionSelect.add(
    new Option(
      "#" + point.sequence
        + " | " + timeLabel(point.cutoff_ms)
        + " | " + point.reference_recommendation_id,
      String(point.cutoff_ms)
    )
  ));

  decisionSelect.selectedIndex = points.length - 1;
  refreshControls();
}

function selectDriver(driverId) {
  if (!catalog) return;
  const exists = catalog.drivers.some(d => d.driver_id === driverId);
  if (!exists || driverSelect.value === driverId) return;
  stopPlayback();
  driverSelect.value = driverId;
  populateDecisions();
  void loadFrame();
}

function selectAlternative(altId) {
  if (!frame) return;
  const exists = frame.record.report.explanation.alternatives.some(
    a => a.alternative_id === altId
  );
  if (!exists) return;
  alternativeSelect.value = altId;
  renderAlternative();
  renderAlternativesTable();
  renderPositionChart(frame.record.report.explanation.alternatives, false);
  renderPitTimelines(false);
}

async function loadFrame() {
  const token = ++requestToken;
  if (controller) controller.abort();
  controller = new AbortController();

  byId("status").textContent = "Loading...";
  if (!hasLoadedOnce) {
    byId("content").hidden = true;
    byId("notice").textContent = "Loading verified historical decision evidence...";
  }

  try {
    const query = new URLSearchParams({
      driver_id: driverSelect.value,
      cutoff_ms: decisionSelect.value
    });

    const payload = await getJSON(
      "/api/frame?" + query.toString(),
      controller.signal
    );

    if (token !== requestToken) return;

    if (payload.dataset_fingerprint !== catalog.dataset_fingerprint) {
      throw new Error("Dataset changed. Reload the dashboard.");
    }

    frame = payload;
    hasLoadedOnce = true;
    byId("content").hidden = false;

    renderFrame();

    byId("status").textContent =
      "Step " + frame.record.sequence + " / " + frame.history_record_count
      + " · " + timeLabel(frame.decision_cutoff_ms);

  } catch (error) {
    if (token !== requestToken || error.name === "AbortError") return;
    stopPlayback();
    byId("status").textContent = "Load error";
    byId("notice").textContent = error.message;
  }
}

/* HiDPI Canvas helper */
function setupCanvas(id, logicalHeight) {
  const canvas = byId(id);
  const parent = canvas.parentElement;
  const cssWidth = Math.max(320, Math.floor(parent ? parent.clientWidth : 640));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(logicalHeight * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0f0f17";
  ctx.fillRect(0, 0, cssWidth, logicalHeight);
  return { canvas, ctx, width: cssWidth, height: logicalHeight };
}

function renderHeaderTelemetry(o, c) {
  const container = byId("header-conditions");
  clear(container);

  const condCls = c.condition === "green"
    ? "ht-green"
    : c.condition === "red"
      ? "ht-red"
      : (c.condition === "yellow" || c.condition === "safety_car"
        || c.condition === "virtual_safety_car")
        ? "ht-yellow"
        : "";

  const chips = [
    ["FLAG: " + (missing(c.condition) ? "N/A" : pretty(c.condition).toUpperCase()), condCls],
    ["SURFACE: " + (missing(c.surface) ? "N/A" : pretty(c.surface).toUpperCase()),
      c.surface === "wet" ? "ht-wet" : ""],
    ["RAIN: " + boolLabel(c.rainfall, "ACTIVE", "NONE"), c.rainfall ? "ht-wet" : ""],
    ["PIT: " + boolLabel(c.pit_lane_closed, "CLOSED", "OPEN"),
      c.pit_lane_closed ? "ht-red" : ""],
    ["TRACK: " + (missing(c.track_temperature_celsius)
      ? "N/A"
      : number(c.track_temperature_celsius, 1) + "°C"), ""]
  ];

  chips.forEach(([label, extraCls]) => {
    container.append(create("span", label, "ht-chip" + (extraCls ? " " + extraCls : "")));
  });

  const sources = o.evidence_source_modes.map(m => pretty(m).toUpperCase()).join(", ");
  byId("source-badge").textContent = "DATA: " + (sources || "UNKNOWN");
}

function renderTimingTower(o) {
  const container = byId("timing");
  clear(container);

  const focused = o.drivers.find(d => d.driver_id === frame.driver_id);
  const leaderLap = Math.max(
    0,
    ...o.drivers.map(d => missing(d.completed_laps) ? 0 : d.completed_laps)
  );
  const lapText = focused && !missing(focused.completed_laps)
    ? "Focus L" + focused.completed_laps + " / " + o.scheduled_laps
      + " · Leader L" + leaderLap
    : "Leader L" + leaderLap + " / " + o.scheduled_laps;
  byId("lap-progress").textContent = lapText;

  const hdr = create("div", null, "tower-hdr");
  ["POS", "CAR", "TYRE", "LAP", "GAP", "LAST", ""].forEach(h => {
    hdr.append(create("span", h));
  });
  container.append(hdr);

  const sorted = [...o.drivers].sort((a, b) => {
    const pa = missing(a.position) ? 9999 : a.position;
    const pb = missing(b.position) ? 9999 : b.position;
    if (pa !== pb) return pa - pb;
    return a.driver_id.localeCompare(b.driver_id);
  });

  const catalogIds = new Set(catalog.drivers.map(d => d.driver_id));

  sorted.forEach(d => {
    const isFocus = d.driver_id === frame.driver_id;
    const cls = "tower-row"
      + (isFocus ? " focused" : "")
      + (d.retired ? " retired" : "");
    const row = create("div", null, cls);

    if (catalogIds.has(d.driver_id)) {
      row.setAttribute("role", "button");
      row.tabIndex = 0;
      row.title = "Focus driver " + d.driver_id
        + " | Timing: " + d.timing_status + " | Tyre: " + d.tyre_status;
      row.addEventListener("click", () => selectDriver(d.driver_id));
      row.addEventListener("keydown", ev => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectDriver(d.driver_id);
        }
      });
    }

    const posCls = d.position === 1
      ? "pos-badge pos-1"
      : d.position === 2
        ? "pos-badge pos-2"
        : d.position === 3
          ? "pos-badge pos-3"
          : "pos-badge";
    row.append(create("span", missing(d.position) ? "—" : String(d.position), posCls));

    const drvCell = create("div", null, "drv-cell");
    drvCell.append(create("span", d.driver_id, "drv-code"));
    const flags = [];
    if (d.in_pit_lane) flags.push("PIT");
    if (d.retired) flags.push("OUT");
    if (flags.length) drvCell.append(create("span", flags.join(" "), "drv-flags"));
    row.append(drvCell);

    const tyreCell = create("div", null, "tyre-cell");
    const tyreTitle = pretty(d.compound)
      + (d.tyre_set_id ? " (" + d.tyre_set_id + ")" : "")
      + " · status: " + d.tyre_status;
    tyreCell.append(
      tyreRing(d.compound, tyreTitle),
      create("span", missing(d.tyre_age_laps) ? "—" : d.tyre_age_laps + "L", "tyre-age")
    );
    row.append(tyreCell);

    row.append(create(
      "span",
      missing(d.completed_laps) ? "—" : d.completed_laps + "/" + o.scheduled_laps,
      "lap-cell"
    ));

    let gapStr = "—";
    if (d.retired) {
      gapStr = "OUT";
    } else if (d.laps_down > 0) {
      gapStr = "+" + d.laps_down + "L";
    } else if (d.position === 1 && !missing(d.completed_laps)) {
      gapStr = "LDR";
    } else if (!missing(d.gap_to_leader_seconds)) {
      gapStr = "+" + number(d.gap_to_leader_seconds, 3) + "s";
    }
    row.append(create("span", gapStr, "gap-cell"));

    row.append(create("span", formatLapTime(d.last_lap_time_seconds), "last-cell"));

    const worstStatus = d.timing_status !== "current"
      ? d.timing_status
      : d.tyre_status;
    const dot = create("span", null, statusDotClass(worstStatus));
    dot.title = "Timing: " + pretty(d.timing_status)
      + " / Tyre: " + pretty(d.tyre_status)
      + " / Ret: " + pretty(d.retirement_status);
    row.append(dot);

    container.append(row);
  });
}

function renderConditionsPanel(c) {
  const banner = byId("flag-banner");
  clear(banner);
  banner.className = "flag-banner " + flagClass(c.condition);
  banner.append(
    create("span", flagText(c.condition)),
    create("span", pretty(c.control_status).toUpperCase(), "flag-status-tag")
  );

  const grid = byId("conditions");
  clear(grid);

  const items = [
    ["Surface", pretty(c.surface).toUpperCase(), c.surface_status,
      c.surface === "wet" ? "val-wet" : missing(c.surface) ? "val-missing" : ""],
    ["Rainfall", boolLabel(c.rainfall, "RAINING", "DRY"), c.rainfall_status,
      c.rainfall ? "val-wet" : missing(c.rainfall) ? "val-missing" : ""],
    ["Pit Lane", boolLabel(c.pit_lane_closed, "CLOSED", "OPEN"), c.pit_lane_status,
      c.pit_lane_closed ? "val-warn" : missing(c.pit_lane_closed) ? "val-missing" : ""],
    ["Track Temp", missing(c.track_temperature_celsius)
      ? "Unavailable"
      : number(c.track_temperature_celsius, 1) + " °C",
      c.track_temperature_status,
      missing(c.track_temperature_celsius) ? "val-missing" : ""]
  ];

  items.forEach(([label, val, status, valCls]) => {
    const cell = create("div", null, "cond-cell");
    const lbl = create("div", null, "cond-label");
    const dot = create("span", null, statusDotClass(status));
    dot.title = "Observation status: " + pretty(status);
    lbl.append(create("span", label), dot);
    cell.append(lbl, create("div", val, "cond-val" + (valCls ? " " + valCls : "")));
    grid.append(cell);
  });
}

function renderUncertaintySummary(e, o) {
  const list = byId("uncertainty-summary");
  clear(list);

  const rows = [
    ["Monte Carlo Trials", e.trial_count + " paired"],
    ["Historical Calibration", e.historically_calibrated ? "Established" : "Not established"],
    ["Deployment Auth", frame.deployment_authorized ? "Authorized" : "Disabled (Research)"],
    ["Search Truncated", boolLabel(e.candidate_search_truncated)],
    ["Rejected Candidates", String(e.rejected_candidate_count)],
    ["Evidence Source", o.evidence_source_modes.map(pretty).join(", ") || "Unknown"]
  ];

  rows.forEach(([k, v]) => {
    const row = create("div", null, "unc-row");
    row.append(create("span", k), create("strong", v));
    list.append(row);
  });
}

function renderRecommendationDeck(e, s) {
  const best = e.alternatives.find(
    a => a.alternative_id === e.recommended_alternative_id
  );
  byId("rec-reason-sub").textContent = "Selection: " + pretty(e.selection_reason);

  const rec = byId("recommendation");
  clear(rec);

  const hero = create("div", null, "rec-hero");
  hero.append(create("div", best.alternative_id, "rec-title"));

  const pills = create("div", null, "rec-action-pills");
  if (best.initial_remaining_plan.length) {
    best.initial_remaining_plan.forEach(step => {
      const chip = create("span", null, "plan-chip");
      chip.append(
        create("span", "BOX L" + step.pit_lap),
        tyreRing(step.compound),
        create("span", pretty(step.compound).toUpperCase())
      );
      pills.append(chip);
    });
  } else {
    pills.append(create("span", "STAY OUT · NO INITIAL STOP", "plan-chip"));
  }
  hero.append(pills);
  rec.append(hero);

  const strip = create("div", null, "kpi-strip");
  const kpis = [
    ["Mean Pos", number(best.outcomes.position.mean),
      "P05–P95: " + number(best.outcomes.position.p05, 1)
      + "–" + number(best.outcomes.position.p95, 1)],
    ["Risk-Adj Gain", signed(best.risk_adjusted_gain),
      "SE ±" + number(best.outcomes.position.standard_error, 3)],
    ["Win / Podium", percent(best.outcomes.win_probability),
      "Podium: " + percent(best.outcomes.podium_probability)],
    ["Finish Prob", percent(best.outcomes.finish_probability),
      e.trial_count + " paired trials"]
  ];

  kpis.forEach(([label, val, sub]) => {
    const box = create("div", null, "kpi-box");
    box.append(create("small", label), create("strong", val), create("em", sub));
    strip.append(box);
  });
  rec.append(strip);
  pulseNode(rec);

  /* Reference vs Robust Comparison */
  const cmp = byId("comparison");
  clear(cmp);
  const badge = byId("alignment-badge");

  if (!s) {
    badge.className = "pill pill-neutral";
    badge.textContent = "NOT EVALUATED";
    cmp.append(create("p", "Sensitivity stress cases were not evaluated for this decision.", "muted"));
    return;
  }

  const aligned = s.reference_recommendation_id === s.robust_recommendation_id;
  badge.className = aligned ? "pill pill-sim" : "pill pill-warn pill-warn-pulse";
  badge.textContent = aligned ? "ALIGNED" : "DIVERGENCE";
  byId("robust-sub").textContent = aligned
    ? "Reference call holds top robust rank across " + s.scenarios.length + " scenarios"
    : "Stress scenarios favor " + s.robust_recommendation_id
      + " over " + s.reference_recommendation_id;

  const refAlt = e.alternatives.find(a => a.alternative_id === s.reference_recommendation_id);
  const robAlt = e.alternatives.find(a => a.alternative_id === s.robust_recommendation_id);
  const refRob = s.robust_ranking.find(r => r.alternative_id === s.reference_recommendation_id);
  const robRob = s.robust_ranking.find(r => r.alternative_id === s.robust_recommendation_id);

  const grid = create("div", null, "compare-grid");

  function buildCmpCard(roleLabel, cls, alt, robScore) {
    const card = create("div", null, "cmp-card " + cls);
    const head = create("div", null, "cmp-head");
    head.append(create("span", roleLabel, "cmp-role"));
    const btn = create("button", "Inspect", "mini-btn");
    btn.type = "button";
    btn.addEventListener("click", () => selectAlternative(alt.alternative_id));
    head.append(btn);
    card.append(head, create("div", alt.alternative_id, "cmp-id"));

    const m = create("div", null, "cmp-metrics");
    const pairs = [
      ["Mean Pos", number(alt.outcomes.position.mean)],
      ["Ref Gain", signed(alt.risk_adjusted_gain)],
      ["Elig Cases", robScore ? robScore.eligible_scenario_count + "/" + robScore.scenario_count : "—"],
      ["Rank #1", robScore ? robScore.winning_scenario_count + "/" + robScore.scenario_count : "—"],
      ["Worst Gain", robScore ? signed(robScore.minimum_risk_adjusted_gain) : "—"],
      ["Max Regret", robScore ? number(robScore.maximum_eligible_regret) : "—"]
    ];
    pairs.forEach(([k, v]) => {
      const row = create("div", null, "cmp-row");
      row.append(create("span", k), create("span", v));
      m.append(row);
    });
    card.append(m);
    return card;
  }

  grid.append(
    buildCmpCard("Reference Call", "cmp-ref", refAlt, refRob),
    buildCmpCard("Robust Call", "cmp-rob", robAlt, robRob)
  );
  cmp.append(grid);
  pulseNode(cmp);
}

/* Finishing-Position Distribution Canvas (Animated) */
function renderPositionChart(items, animate = true) {
  const shown = items.slice(0, 16);
  const e = frame.record.report.explanation;
  const s = frame.record.report.sensitivity;
  const refId = e.recommended_alternative_id;
  const robId = s ? s.robust_recommendation_id : null;
  const selId = alternativeSelect.value;

  byId("dist-trials-pill").textContent = e.trial_count + " PAIRED TRIALS";

  const rowH = 32;
  const topPad = 24;
  const botPad = 26;
  const logicalH = Math.max(150, topPad + shown.length * rowH + botPad);

  const maxPos = Math.max(
    3,
    frame.observations.drivers.length,
    Math.ceil(Math.max(...shown.map(a => a.outcomes.position.p95)))
  );

  animateCanvas("position-chart", animate ? 380 : 0, progress => {
    const { ctx, width, height } = setupCanvas("position-chart", logicalH);

    const leftCol = Math.min(185, Math.max(125, width * 0.28));
    const rightCol = 100;
    const plotW = Math.max(120, width - leftCol - rightCol);
    const xOf = pos => leftCol + ((pos - 1) / Math.max(1, maxPos - 1)) * plotW;

    ctx.font = "700 10px 'Cascadia Mono', Consolas, monospace";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#8b8ba0";
    ctx.fillText("P1 (BETTER)", leftCol, 11);
    const rightLbl = "P" + maxPos;
    ctx.fillText(rightLbl, leftCol + plotW - ctx.measureText(rightLbl).width, 11);

    const tickStep = Math.max(1, Math.ceil(maxPos / 8));
    for (let t = 1; t <= maxPos; t += tickStep) {
      const tx = xOf(t);
      ctx.strokeStyle = "#242434";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(tx, topPad);
      ctx.lineTo(tx, height - botPad);
      ctx.stroke();

      ctx.fillStyle = "#8b8ba0";
      const lbl = "P" + t;
      ctx.fillText(lbl, tx - ctx.measureText(lbl).width / 2, height - 11);
    }
    if ((maxPos - 1) % tickStep !== 0) {
      const tx = xOf(maxPos);
      ctx.strokeStyle = "#242434";
      ctx.beginPath();
      ctx.moveTo(tx, topPad);
      ctx.lineTo(tx, height - botPad);
      ctx.stroke();
      ctx.fillStyle = "#8b8ba0";
      const lbl = "P" + maxPos;
      ctx.fillText(lbl, tx - ctx.measureText(lbl).width / 2, height - 11);
    }

    positionChartHits = [];

    shown.forEach((item, idx) => {
      const y = topPad + idx * rowH + rowH / 2;
      const p = item.outcomes.position;
      const isRef = item.alternative_id === refId;
      const isRob = item.alternative_id === robId;
      const isSel = item.alternative_id === selId;

      positionChartHits.push({
        y0: topPad + idx * rowH,
        y1: topPad + (idx + 1) * rowH,
        id: item.alternative_id
      });

      if (isSel) {
        ctx.fillStyle = "rgba(225, 6, 0, 0.14)";
        ctx.fillRect(4, topPad + idx * rowH + 1, width - 8, rowH - 2);
        ctx.fillStyle = "#e10600";
        ctx.fillRect(4, topPad + idx * rowH + 1, 3, rowH - 2);
      }

      ctx.strokeStyle = "#1d1d2b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(leftCol, y);
      ctx.lineTo(leftCol + plotW, y);
      ctx.stroke();

      ctx.font = isSel
        ? "700 11px 'Cascadia Mono', Consolas, monospace"
        : "500 11px 'Cascadia Mono', Consolas, monospace";
      ctx.fillStyle = isSel ? "#ffffff" : "#d4d4e0";
      ctx.fillText("#" + item.rank + " " + shortLabel(item.alternative_id, 19), 12, y);

      const barColor = isRef
        ? "#e10600"
        : isRob
          ? "#b86bff"
          : item.eligible
            ? "#00e572"
            : "#6b6b80";

      const lerpX = target => leftCol + (target - leftCol) * progress;
      const x05 = lerpX(xOf(p.p05));
      const x50 = lerpX(xOf(p.p50));
      const x95 = lerpX(xOf(p.p95));
      const xMean = lerpX(xOf(p.mean));

      if (!missing(p.standard_error) && p.standard_error > 0) {
        const xLo = lerpX(xOf(Math.max(1, p.mean - p.standard_error)));
        const xHi = lerpX(xOf(Math.min(maxPos, p.mean + p.standard_error)));
        ctx.fillStyle = "rgba(255, 209, 0, 0.28)";
        ctx.fillRect(xLo, y - 6, Math.max(2, xHi - xLo), 12);
      }

      if (Math.abs(x95 - x05) >= 2) {
        ctx.strokeStyle = barColor;
        ctx.lineWidth = 5;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(x05, y);
        ctx.lineTo(x95, y);
        ctx.stroke();

        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x05, y - 6);
        ctx.lineTo(x05, y + 6);
        ctx.moveTo(x95, y - 6);
        ctx.lineTo(x95, y + 6);
        ctx.stroke();
      } else {
        ctx.strokeStyle = barColor;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(x50, y, 7 * Math.max(0.4, progress), 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(x50, y, 3.8, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#ffd100";
      ctx.beginPath();
      ctx.moveTo(xMean, y - 4.5);
      ctx.lineTo(xMean + 4, y);
      ctx.lineTo(xMean, y + 4.5);
      ctx.lineTo(xMean - 4, y);
      ctx.closePath();
      ctx.fill();

      ctx.font = "600 10px 'Cascadia Mono', Consolas, monospace";
      ctx.fillStyle = "#d4d4e0";
      const stat = "μ" + number(p.mean, 2) + " · " + percent(item.outcomes.win_probability);
      ctx.fillText(stat, leftCol + plotW + 10, y);
    });
  });
}

/* Pit-Stop Strategy Timelines (SVG, 100% CSP-safe) */
function renderPitTimelines(animate = true) {
  const container = byId("pit-timelines");
  clear(container);

  const o = frame.observations;
  const e = frame.record.report.explanation;
  const s = frame.record.report.sensitivity;
  const refId = e.recommended_alternative_id;
  const robId = s ? s.robust_recommendation_id : null;
  const selId = alternativeSelect.value;

  const drv = o.drivers.find(d => d.driver_id === frame.driver_id);
  const totalLaps = o.scheduled_laps;
  const completed = drv && !missing(drv.completed_laps) ? drv.completed_laps : 0;
  const obsCompound = drv ? drv.compound : null;
  const obsAge = drv && !missing(drv.tyre_age_laps) ? drv.tyre_age_laps : null;

  byId("pit-cutoff-pill").textContent = drv && !missing(drv.completed_laps)
    ? "CUTOFF L" + completed + " / " + totalLaps
    : "CUTOFF L— / " + totalLaps;

  const shown = e.alternatives.slice(0, 12);
  const width = 560;
  const labelW = 148;
  const rightPad = 14;
  const trackW = width - labelW - rightPad;
  const topPad = 24;
  const rowH = 32;
  const botPad = 18;
  const height = Math.max(120, topPad + shown.length * rowH + botPad);

  const xLap = lap => labelW + (lap / Math.max(1, totalLaps)) * trackW;

  const svg = svgEl("svg", {
    viewBox: "0 0 " + width + " " + height,
    class: "pit-svg",
    role: "img",
    "aria-label": "Pit stop strategy stint timelines"
  });

  const step = totalLaps <= 12 ? 1 : totalLaps <= 30 ? 5 : 10;
  for (let lap = 0; lap <= totalLaps; lap += step) {
    const x = xLap(lap);
    svg.append(svgEl("line", {
      x1: x, y1: topPad - 4, x2: x, y2: height - botPad,
      stroke: "#242434", "stroke-width": 1
    }));
    svg.append(svgEl("text", {
      x: x, y: topPad - 8,
      fill: "#8b8ba0", "font-size": 9, "font-family": "monospace",
      "text-anchor": "middle"
    }, "L" + lap));
  }
  if (totalLaps % step !== 0) {
    const x = xLap(totalLaps);
    svg.append(svgEl("line", {
      x1: x, y1: topPad - 4, x2: x, y2: height - botPad,
      stroke: "#242434", "stroke-width": 1
    }));
    svg.append(svgEl("text", {
      x: x, y: topPad - 8,
      fill: "#8b8ba0", "font-size": 9, "font-family": "monospace",
      "text-anchor": "middle"
    }, "L" + totalLaps));
  }

  const barCls = animate ? "stint-bar" : "";

  shown.forEach((alt, idx) => {
    const y0 = topPad + idx * rowH;
    const barY = y0 + 8;
    const barH = 16;
    const isSel = alt.alternative_id === selId;
    const isRef = alt.alternative_id === refId;
    const isRob = alt.alternative_id === robId;

    const g = svgEl("g", { class: "pit-row-hit" });
    g.addEventListener("click", () => selectAlternative(alt.alternative_id));

    g.append(svgEl("rect", {
      class: "pit-row-bg",
      x: 2, y: y0 + 1, width: width - 4, height: rowH - 2, rx: 4,
      fill: isSel ? "#251318" : "transparent"
    }));

    if (isSel) {
      g.append(svgEl("rect", {
        x: 2, y: y0 + 1, width: 3, height: rowH - 2, fill: "#e10600"
      }));
    }

    const labelFill = isRef ? "#ff524f" : isRob ? "#b86bff" : "#d4d4e0";
    g.append(svgEl("text", {
      x: 10, y: y0 + 19,
      fill: labelFill, "font-size": 10, "font-family": "monospace",
      "font-weight": isSel || isRef ? "700" : "500"
    }, shortLabel(alt.alternative_id, 18)));

    g.append(svgEl("rect", {
      x: labelW, y: barY, width: trackW, height: barH, rx: 3,
      fill: "#161622", stroke: "#282838", "stroke-width": 1
    }));

    if (completed > 0) {
      const stintStart = !missing(obsAge) ? Math.max(0, completed - obsAge) : 0;
      if (stintStart > 0) {
        g.append(svgEl("rect", {
          x: xLap(0), y: barY, width: Math.max(2, xLap(stintStart) - xLap(0)),
          height: barH, rx: 2, fill: "#2e2e40"
        }));
      }
      const cMeta = compoundInfo(obsCompound);
      const obsW = Math.max(2, xLap(completed) - xLap(stintStart));
      g.append(svgEl("rect", {
        class: barCls,
        x: xLap(stintStart), y: barY, width: obsW, height: barH, rx: 2,
        fill: cMeta.color, opacity: "0.9"
      }));
      if (obsW >= 24) {
        g.append(svgEl("text", {
          x: xLap(stintStart) + obsW / 2, y: barY + 11.5,
          fill: "#0a0a0f", "font-size": 9, "font-family": "monospace",
          "font-weight": "900", "text-anchor": "middle"
        }, cMeta.letter + (missing(obsAge) ? "" : "·" + obsAge + "L")));
      }
    }

    let cursor = completed;
    let curCompound = obsCompound;
    const plan = alt.initial_remaining_plan || [];

    plan.forEach(stop => {
      const pitLap = Math.min(totalLaps, Math.max(cursor, stop.pit_lap));
      if (pitLap > cursor) {
        const segW = Math.max(1, xLap(pitLap) - xLap(cursor));
        const cm = compoundInfo(curCompound);
        g.append(svgEl("rect", {
          class: barCls,
          x: xLap(cursor), y: barY + 1, width: segW, height: barH - 2, rx: 2,
          fill: cm.color, "fill-opacity": "0.24",
          stroke: cm.color, "stroke-width": 1, "stroke-dasharray": "3 2"
        }));
      }
      cursor = pitLap;
      curCompound = stop.compound;
    });

    if (totalLaps > cursor) {
      const segW = Math.max(2, xLap(totalLaps) - xLap(cursor));
      const cm = compoundInfo(curCompound);
      g.append(svgEl("rect", {
        class: barCls,
        x: xLap(cursor), y: barY + 1, width: segW, height: barH - 2, rx: 2,
        fill: cm.color, "fill-opacity": plan.length ? "0.35" : "0.18",
        stroke: cm.color, "stroke-width": 1, "stroke-dasharray": "3 2"
      }));
      if (segW >= 30) {
        g.append(svgEl("text", {
          x: xLap(cursor) + segW / 2, y: barY + 11.5,
          fill: "#ffffff", "font-size": 9, "font-family": "monospace",
          "font-weight": "800", "text-anchor": "middle"
        }, plan.length ? cm.letter + " PLAN" : cm.letter + " CONT"));
      }
    }

    plan.forEach(stop => {
      const px = xLap(Math.min(totalLaps, stop.pit_lap));
      const cm = compoundInfo(stop.compound);
      g.append(svgEl("line", {
        x1: px, y1: barY - 3, x2: px, y2: barY + barH + 3,
        stroke: cm.color, "stroke-width": 2
      }));
      g.append(svgEl("circle", {
        cx: px, cy: barY + barH / 2, r: 4,
        fill: "#0a0a0f", stroke: cm.color, "stroke-width": 2
      }));
    });

    if (!plan.length && alt.outcomes.first_future_stop_lap) {
      const ax = xLap(Math.min(totalLaps, alt.outcomes.first_future_stop_lap.mean));
      g.append(svgEl("polygon", {
        points: ax + "," + (barY + 2) + " " + (ax + 5) + "," + (barY + 8)
          + " " + ax + "," + (barY + 14) + " " + (ax - 5) + "," + (barY + 8),
        fill: "#ffd100"
      }));
    }

    svg.append(g);
  });

  if (completed > 0) {
    const cx = xLap(completed);
    svg.append(svgEl("line", {
      x1: cx, y1: topPad - 2, x2: cx, y2: height - botPad,
      stroke: "#e10600", "stroke-width": 1.5, "stroke-dasharray": "4 3"
    }));
    svg.append(svgEl("text", {
      x: cx, y: height - 5,
      fill: "#ff4d4f", "font-size": 9, "font-family": "monospace",
      "font-weight": "800", "text-anchor": "middle"
    }, "NOW (L" + completed + ")"));
  }

  container.append(svg);
}

/* Sensitivity Chart & Table */
function renderSensitivity(s) {
  const note = byId("sensitivity-note");
  const tableWrap = byId("sensitivity");
  clear(tableWrap);

  if (!s) {
    note.textContent = "Sensitivity was not evaluated for this decision.";
    byId("sensitivity-chart").hidden = true;
    tableWrap.append(create("p", "No stress or policy sensitivity data attached.", "muted"));
    return;
  }

  note.textContent = "Unweighted stress-case results ("
    + s.scenarios.length + " scenarios, " + s.policies.length
    + " policy cases). Ranked-first fractions are not forecast probabilities.";

  renderSensitivityChart(s, true);
  renderSensitivityTable(s);
}

function renderSensitivityChart(s, animate = true) {
  const canvas = byId("sensitivity-chart");
  canvas.hidden = false;

  const allCases = [
    ...s.scenarios.map(c => ({ ...c, kind: "SCEN" })),
    ...s.policies.map(c => ({ ...c, kind: "POL" }))
  ];
  const robRows = s.robust_ranking.slice(0, 6);

  const rowH = 25;
  const sec1H = 26 + allCases.length * rowH + 14;
  const sec2H = 26 + robRows.length * rowH + 10;
  const totalH = Math.max(185, sec1H + sec2H);
  const maxAbs = Math.max(
    0.5,
    ...allCases.map(c => Math.abs(c.reference_risk_adjusted_gain))
  );

  animateCanvas("sensitivity-chart", animate ? 360 : 0, progress => {
    const { ctx, width } = setupCanvas("sensitivity-chart", totalH);

    ctx.font = "700 10px 'Cascadia Mono', Consolas, monospace";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#8b8ba0";
    ctx.fillText("REF RISK-ADJ GAIN BY CASE (GREEN=ELIG · RED=REJ · YELLOW=FLIP)", 10, 12);

    const labelW = Math.min(162, Math.max(115, width * 0.31));
    const rightW = 104;
    const barArea = Math.max(90, width - labelW - rightW);
    const zeroX = labelW + barArea / 2;

    ctx.strokeStyle = "#3f3f57";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(zeroX, 24);
    ctx.lineTo(zeroX, sec1H - 8);
    ctx.stroke();

    allCases.forEach((c, idx) => {
      const y = 35 + idx * rowH;
      const flipped = c.recommendation_id !== s.reference_recommendation_id;

      ctx.font = "600 10px 'Cascadia Mono', Consolas, monospace";
      ctx.fillStyle = c.kind === "POL" ? "#b86bff" : "#d4d4e0";
      ctx.fillText("[" + c.kind + "] " + shortLabel(c.case_id, 15), 10, y);

      const val = c.reference_risk_adjusted_gain;
      const bw = (val / maxAbs) * (barArea / 2 - 4) * progress;
      ctx.fillStyle = c.reference_eligible ? "#00e572" : "#e10600";
      if (Math.abs(bw) >= 2) {
        ctx.fillRect(zeroX + Math.min(0, bw), y - 6, Math.abs(bw), 12);
      } else {
        ctx.fillRect(zeroX - 1.5, y - 6, 3, 12);
      }

      ctx.fillStyle = flipped ? "#ffd100" : "#d4d4e0";
      const info = signed(val, 2) + (flipped ? " FLIP" : " HOLD");
      ctx.fillText(info, labelW + barArea + 8, y);
    });

    ctx.strokeStyle = "#282838";
    ctx.beginPath();
    ctx.moveTo(10, sec1H);
    ctx.lineTo(width - 10, sec1H);
    ctx.stroke();

    const yStart2 = sec1H + 14;
    ctx.fillStyle = "#8b8ba0";
    ctx.fillText("ROBUST RANKING (ELIGIBLE BAR / RANKED-FIRST FILL)", 10, yStart2);

    robRows.forEach((r, idx) => {
      const y = yStart2 + 21 + idx * rowH;
      const isRob = r.alternative_id === s.robust_recommendation_id;

      ctx.font = isRob
        ? "700 10px 'Cascadia Mono', Consolas, monospace"
        : "500 10px 'Cascadia Mono', Consolas, monospace";
      ctx.fillStyle = isRob ? "#b86bff" : "#d4d4e0";
      ctx.fillText(shortLabel(r.alternative_id, 20), 10, y);

      ctx.fillStyle = "#1c1c29";
      ctx.fillRect(labelW, y - 6, barArea, 12);

      const eligW = (r.eligible_scenario_count / r.scenario_count) * barArea * progress;
      const winW = (r.winning_scenario_count / r.scenario_count) * barArea * progress;

      if (eligW > 0) {
        ctx.fillStyle = "rgba(0, 229, 114, 0.30)";
        ctx.fillRect(labelW, y - 6, eligW, 12);
      }
      if (winW > 0) {
        ctx.fillStyle = isRob ? "#b86bff" : "#00e572";
        ctx.fillRect(labelW, y - 6, winW, 12);
      }

      ctx.fillStyle = "#d4d4e0";
      ctx.fillText(
        "E:" + r.eligible_scenario_count + "/" + r.scenario_count
          + " #1:" + r.winning_scenario_count + "/" + r.scenario_count,
        labelW + barArea + 8,
        y
      );
    });
  });
}

function renderSensitivityTable(s) {
  const parent = byId("sensitivity");
  clear(parent);

  function buildCaseTable(cases, emptyMsg) {
    if (!cases.length) {
      parent.append(create("p", emptyMsg, "muted"));
      return;
    }
    const tbl = create("table");
    const thead = create("thead");
    const hr = create("tr");
    ["Case", "Parameter Shifts", "Recommended", "Ref Elig", "Ref Gain", "Finish"]
      .forEach(h => hr.append(create("th", h)));
    thead.append(hr);

    const tbody = create("tbody");
    cases.forEach(c => {
      const tr = create("tr");
      const flipped = c.recommendation_id !== s.reference_recommendation_id;
      const changes = c.changes.map(x =>
        pretty(x.parameter) + ": " + x.reference + " → " + x.case
      ).join("; ") || "Reference baseline";

      tr.append(create("td", c.case_id));
      tr.append(create("td", changes));

      const recTd = create("td");
      recTd.append(create("span", c.recommendation_id));
      if (flipped) recTd.append(create("span", "FLIP", "tag-inline tag-flip"));
      tr.append(recTd);

      tr.append(create(
        "td",
        c.reference_eligible ? "PASS" : "FAIL",
        c.reference_eligible ? "good" : "bad"
      ));
      tr.append(create("td", signed(c.reference_position_gain)));
      tr.append(create("td", percent(c.reference_finish_probability)));
      tbody.append(tr);
    });

    tbl.append(thead, tbody);
    parent.append(tbl);
  }

  if (activeSensTab === "scenarios") {
    buildCaseTable(s.scenarios, "No future event scenarios supplied.");
    pulseNode(parent);
    return;
  }

  if (activeSensTab === "policies") {
    buildCaseTable(s.policies, "No policy-only what-if cases supplied.");
    pulseNode(parent);
    return;
  }

  const tbl = create("table");
  const thead = create("thead");
  const hr = create("tr");
  ["Alternative", "Eligible", "Rank #1", "Worst Gain", "Worst R-Adj", "Max Det", "Max Regret"]
    .forEach(h => hr.append(create("th", h)));
  thead.append(hr);

  const tbody = create("tbody");
  s.robust_ranking.forEach(r => {
    const isRob = r.alternative_id === s.robust_recommendation_id;
    const tr = create("tr", null, "clickable" + (isRob ? " robust-row" : ""));
    tr.addEventListener("click", () => selectAlternative(r.alternative_id));

    const idTd = create("td");
    idTd.append(create("span", r.alternative_id));
    if (isRob) idTd.append(create("span", "ROB", "tag-inline tag-rob"));
    tr.append(idTd);

    tr.append(create("td", r.eligible_scenario_count + "/" + r.scenario_count));
    tr.append(create("td", r.winning_scenario_count + "/" + r.scenario_count));
    tr.append(create("td", signed(r.minimum_expected_position_gain)));
    tr.append(create("td", signed(r.minimum_risk_adjusted_gain)));
    tr.append(create("td", percent(r.maximum_deterioration_probability)));
    tr.append(create("td", number(r.maximum_eligible_regret)));
    tbody.append(tr);
  });

  tbl.append(thead, tbody);
  parent.append(tbl);
  pulseNode(parent);
}

/* Ranked Strategy Alternatives Table */
function renderAlternativesTable() {
  const parent = byId("alternatives");
  clear(parent);

  const e = frame.record.report.explanation;
  const s = frame.record.report.sensitivity;
  const refId = e.recommended_alternative_id;
  const robId = s ? s.robust_recommendation_id : null;
  const selId = alternativeSelect.value;

  byId("alt-count-pill").textContent = e.alternatives.length + " CANDIDATES";

  const tbl = create("table");
  const thead = create("thead");
  const hr = create("tr");
  ["#", "Strategy", "Initial Plan", "Mean Pos", "P05/50/95", "Risk-Adj", "Finish / Win", "Policy"]
    .forEach(h => hr.append(create("th", h)));
  thead.append(hr);

  const tbody = create("tbody");
  e.alternatives.forEach(a => {
    const isSel = a.alternative_id === selId;
    const isRef = a.alternative_id === refId;
    const isRob = a.alternative_id === robId;

    const tr = create("tr", null, "clickable" + (isSel ? " focus-row" : ""));
    tr.addEventListener("click", () => selectAlternative(a.alternative_id));

    tr.append(create("td", String(a.rank)));

    const nameTd = create("td");
    nameTd.append(create("span", a.alternative_id));
    if (isRef) nameTd.append(create("span", "REF", "tag-inline tag-ref"));
    if (isRob) nameTd.append(create("span", "ROB", "tag-inline tag-rob"));
    tr.append(nameTd);

    const planTd = create("td");
    if (a.initial_remaining_plan.length) {
      a.initial_remaining_plan.forEach((step, i) => {
        if (i > 0) planTd.append(create("span", " → "));
        planTd.append(
          create("span", "L" + step.pit_lap + " "),
          tyreRing(step.compound)
        );
      });
    } else {
      planTd.textContent = "Stay out";
    }
    tr.append(planTd);

    tr.append(create("td", number(a.outcomes.position.mean)));
    tr.append(create(
      "td",
      [a.outcomes.position.p05, a.outcomes.position.p50, a.outcomes.position.p95]
        .map(v => number(v, 1)).join("/")
    ));
    tr.append(create("td", signed(a.risk_adjusted_gain)));
    tr.append(create(
      "td",
      percent(a.outcomes.finish_probability) + " / " + percent(a.outcomes.win_probability)
    ));
    tr.append(create(
      "td",
      a.eligible ? "Eligible" : "Rejected",
      a.eligible ? "good" : "bad"
    ));

    tbody.append(tr);
  });

  tbl.append(thead, tbody);
  parent.append(tbl);
}

/* Selected Alternative Evidence Inspector */
function renderAlternative() {
  if (!frame) return;

  const e = frame.record.report.explanation;
  const item = e.alternatives.find(a => a.alternative_id === alternativeSelect.value);
  if (!item) return;

  byId("inspector-sub").textContent = "Rank #" + item.rank
    + " · " + (item.eligible ? "Eligible under policy" : "Rejected by policy");

  const o = item.outcomes;
  const paired = item.paired_positions;
  const clock = item.time_attribution;

  const selected = byId("selected");
  clear(selected);

  const kpis = [
    ["Podium", percent(o.podium_probability), "Win: " + percent(o.win_probability)],
    ["Mean Gain", paired ? signed(paired.position_gain.mean) : "Baseline", "vs baseline"],
    ["Deteriorate", paired ? percent(paired.deterioration_probability) : "Baseline",
      "SE ±" + number(o.position.standard_error, 3)],
    ["Future Stops", (e.trial_count - o.no_future_stop_count) + "/" + e.trial_count,
      o.first_future_stop_lap ? "Avg L" + number(o.first_future_stop_lap.mean, 1) : "None sampled"]
  ];

  kpis.forEach(([k, v, sub]) => {
    const box = create("div", null, "kpi-box");
    box.append(create("small", k), create("strong", v), create("em", sub));
    selected.append(box);
  });
  pulseNode(selected);

  /* Paired outcome breakdown bar (SVG) */
  const pairedWrap = byId("paired-bar");
  clear(pairedWrap);

  if (paired) {
    const svg = svgEl("svg", {
      viewBox: "0 0 420 34",
      class: "pit-svg",
      role: "img",
      "aria-label": "Paired position outcomes versus baseline"
    });
    const total = Math.max(1, paired.position_gain.sample_count);
    const wImp = (paired.improved_count / total) * 416;
    const wUnc = (paired.unchanged_count / total) * 416;
    const wDet = (paired.deteriorated_count / total) * 416;

    svg.append(svgEl("text", {
      x: 2, y: 10, fill: "#8b8ba0", "font-size": 9, "font-family": "monospace"
    }, "PAIRED VS BASELINE: +" + paired.improved_count + " IMP · "
      + paired.unchanged_count + " SAME · -" + paired.deteriorated_count + " DET"));

    svg.append(svgEl("rect", { x: 2, y: 16, width: 416, height: 12, rx: 3, fill: "#1c1c29" }));
    if (wImp > 0) {
      svg.append(svgEl("rect", {
        class: "stint-bar", x: 2, y: 16, width: wImp, height: 12, rx: 2, fill: "#00e572"
      }));
    }
    if (wUnc > 0) {
      svg.append(svgEl("rect", {
        class: "stint-bar", x: 2 + wImp, y: 16, width: wUnc, height: 12, fill: "#4a4a60"
      }));
    }
    if (wDet > 0) {
      svg.append(svgEl("rect", {
        class: "stint-bar", x: 2 + wImp + wUnc, y: 16, width: wDet, height: 12, rx: 2,
        fill: "#e10600"
      }));
    }
    pairedWrap.append(svg);
  }

  /* Policy eligibility gates */
  const gates = byId("gates");
  clear(gates);
  const ops = { ge: ">=", le: "<=", gt: ">" };

  if (item.policy_gates.length) {
    item.policy_gates.forEach(g => {
      const card = create("div", null, "gate-card " + (g.passed ? "gate-pass" : "gate-fail"));
      const top = create("div", null, "gate-top");
      top.append(
        create("span", pretty(g.code), "gate-name"),
        create("span", g.passed ? "PASS" : "FAIL", g.passed ? "good" : "bad")
      );
      const vals = create("div", null, "gate-vals");
      vals.append(
        create("strong", number(g.actual, 3)),
        create("span", " " + ops[g.operator] + " " + number(g.threshold, 3))
      );
      card.append(top, vals);
      gates.append(card);
    });
  } else {
    gates.append(create("p", "Baseline reference; no alternative eligibility gates.", "muted"));
  }

  /* Initial pit plan */
  const plan = byId("plan");
  clear(plan);
  if (item.initial_remaining_plan.length) {
    const tbl = create("table");
    const thead = create("thead");
    const hr = create("tr");
    ["Pit Lap", "Compound", "Physical Set"].forEach(h => hr.append(create("th", h)));
    thead.append(hr);

    const tbody = create("tbody");
    item.initial_remaining_plan.forEach(p => {
      const tr = create("tr");
      tr.append(create("td", "Lap " + p.pit_lap));
      const ctd = create("td");
      ctd.append(tyreRing(p.compound), create("span", " " + pretty(p.compound).toUpperCase()));
      tr.append(ctd);
      tr.append(create("td", p.tyre_set_id));
      tbody.append(tr);
    });
    tbl.append(thead, tbody);
    plan.append(tbl);
  } else {
    plan.append(create(
      "p",
      "No initial planned stop. Adaptive stops may still occur in simulated trials.",
      "muted"
    ));
  }

  /* Paired clock accounting */
  const note = byId("clock-note");
  const factors = byId("factors");
  clear(factors);

  note.textContent = clock
    ? "Comparable pairs: " + clock.comparable_trial_indices.length
      + " · Excluded nonfinish: " + clock.excluded_nonfinish_count
      + " · Excluded distance: " + clock.excluded_distance_count
      + " · Mean gain: " + signed(clock.mean_time_gain_seconds, 3) + " s"
      + " (Accounting, not causal attribution)."
    : "Baseline reference; no paired clock comparison.";

  renderClockChart(clock ? clock.mean_factor_gains : [], true);

  if (clock && clock.mean_factor_gains.length) {
    const tbl = create("table");
    const thead = create("thead");
    const hr = create("tr");
    ["Clock Component", "Baseline − Alternative (s)"].forEach(h => hr.append(create("th", h)));
    thead.append(hr);

    const tbody = create("tbody");
    const ordered = [...clock.mean_factor_gains].sort(
      (a, b) => Math.abs(b.seconds) - Math.abs(a.seconds)
    );
    ordered.forEach(f => {
      const tr = create("tr");
      tr.append(create("td", pretty(f.factor)));
      const cls = f.seconds > 0.0005 ? "good" : f.seconds < -0.0005 ? "bad" : "";
      tr.append(create("td", signed(f.seconds, 4) + " s", cls));
      tbody.append(tr);
    });
    tbl.append(thead, tbody);
    factors.append(tbl);
  }
}

function renderClockChart(factors, animate = true) {
  const canvas = byId("clock-chart");
  if (!factors.length) {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;

  const nonZero = factors.filter(f => Math.abs(f.seconds) > 1e-6);
  const shown = (nonZero.length ? nonZero : factors.slice(0, 6))
    .slice()
    .sort((a, b) => Math.abs(b.seconds) - Math.abs(a.seconds));

  const rowH = 25;
  const logicalH = Math.max(120, 34 + shown.length * rowH + 10);
  const maxAbs = Math.max(0.01, ...shown.map(f => Math.abs(f.seconds)));

  animateCanvas("clock-chart", animate ? 340 : 0, progress => {
    const { ctx, width } = setupCanvas("clock-chart", logicalH);

    const labelW = Math.min(142, Math.max(105, width * 0.28));
    const rightW = 74;
    const barArea = Math.max(90, width - labelW - rightW);
    const center = labelW + barArea / 2;

    ctx.font = "700 10px 'Cascadia Mono', Consolas, monospace";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#8b8ba0";
    ctx.fillText("SLOWER (−s)   |   FASTER (+s) · NON-ZERO FACTORS", 10, 13);

    ctx.strokeStyle = "#3f3f57";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(center, 24);
    ctx.lineTo(center, logicalH - 8);
    ctx.stroke();

    shown.forEach((f, idx) => {
      const y = 36 + idx * rowH;
      const bw = (f.seconds / maxAbs) * (barArea / 2 - 4) * progress;

      ctx.font = "500 10px 'Cascadia Mono', Consolas, monospace";
      ctx.fillStyle = "#d4d4e0";
      ctx.fillText(shortLabel(pretty(f.factor), 18), 10, y);

      ctx.fillStyle = f.seconds >= 0 ? "#00e572" : "#e10600";
      if (Math.abs(bw) >= 2) {
        ctx.fillRect(center + Math.min(0, bw), y - 6, Math.abs(bw), 12);
      } else {
        ctx.fillRect(center - 1, y - 6, 2, 12);
      }

      ctx.fillStyle = f.seconds >= 0 ? "#00e572" : "#ff4d4f";
      ctx.fillText(signed(f.seconds, 2) + "s", labelW + barArea + 6, y);
    });
  });
}

function renderProvenance(report) {
  const parent = byId("provenance");
  clear(parent);
  const e = report.explanation;

  byId("provenance-preview").textContent =
    "View " + shortHash(frame.observations.view_fingerprint)
    + " · Record " + shortHash(frame.record_fingerprint)
    + " · Source: " + e.assumption_source;

  const left = create("div");
  left.append(create("h3", "Verified Artifact Fingerprints (SHA-256)"));
  const dl = create("dl");
  Object.entries({
    "Dataset": frame.dataset_fingerprint,
    "Telemetry View": frame.observations.view_fingerprint,
    "History": frame.history_fingerprint,
    "Record": frame.record_fingerprint,
    "Report": frame.record.report_fingerprint,
    "Markdown SHA-256": frame.record.markdown_sha256,
    "Decision": e.decision_fingerprint,
    "Engine": e.engine_fingerprint,
    "Model": e.model_fingerprint,
    "Policy": e.policy_fingerprint,
    "Monte Carlo": e.monte_carlo_fingerprint,
    "Checkpoint": e.checkpoint_fingerprint
  }).forEach(([k, v]) => {
    dl.append(create("dt", k), create("dd", v));
  });
  left.append(dl);

  const right = create("div");
  right.append(create("h3", "Assumptions & Governance (" + e.assumption_source + ")"));
  const ul = create("ul", null, "assumptions-list");
  e.assumptions.forEach(a => ul.append(create("li", pretty(a))));
  right.append(ul);

  right.append(create(
    "p",
    "Candidate search truncated: " + boolLabel(e.candidate_search_truncated)
      + " · Rejected candidates: " + e.rejected_candidate_count
      + " · Historically calibrated: No · Deployment authorized: No.",
    "muted"
  ));

  parent.append(left, right);
}

function renderFrame() {
  const o = frame.observations;
  const c = o.conditions;
  const report = frame.record.report;
  const e = report.explanation;
  const s = report.sensitivity;

  byId("session").textContent =
    frame.session.race.season
    + " · R" + String(frame.session.race.round_number).padStart(2, "0")
    + " · " + pretty(frame.circuit_id).toUpperCase()
    + " · " + timeLabel(frame.decision_cutoff_ms);

  byId("decision-age-inline").textContent =
    "Cutoff " + timeLabel(frame.decision_cutoff_ms)
    + " · Age " + frame.decision_age_ms + " ms";

  const sources = o.evidence_source_modes.map(pretty).join(", ") || "unknown";
  byId("notice").textContent =
    "Evidence sources: " + sources
    + ". Displayed observations are strictly from the decision cutoff ("
    + frame.decision_cutoff_ms + " ms). Simulated outcomes are not calibrated forecasts.";

  renderHeaderTelemetry(o, c);
  renderTimingTower(o);
  renderConditionsPanel(c);
  renderUncertaintySummary(e, o);
  renderRecommendationDeck(e, s);

  clear(alternativeSelect);
  e.alternatives.forEach(a => alternativeSelect.add(
    new Option("#" + a.rank + " · " + a.alternative_id, a.alternative_id)
  ));
  alternativeSelect.value = e.recommended_alternative_id;

  renderPositionChart(e.alternatives, true);
  renderPitTimelines(true);
  renderSensitivity(s);
  renderAlternativesTable();
  renderAlternative();
  renderProvenance(report);
}

/* Playback & interaction wiring */
function move(amount) {
  const index = decisionSelect.selectedIndex + amount;
  if (index < 0 || index >= decisionSelect.options.length) {
    stopPlayback();
    return;
  }
  decisionSelect.selectedIndex = index;
  refreshControls();
  void loadFrame();
}

driverSelect.addEventListener("change", () => {
  stopPlayback();
  populateDecisions();
  void loadFrame();
});

decisionSelect.addEventListener("change", () => {
  stopPlayback();
  refreshControls();
  void loadFrame();
});

alternativeSelect.addEventListener("change", () => {
  renderAlternative();
  renderAlternativesTable();
  if (frame) {
    renderPositionChart(frame.record.report.explanation.alternatives, false);
    renderPitTimelines(false);
  }
});

byId("position-chart").addEventListener("click", ev => {
  if (!positionChartHits.length) return;
  const rect = ev.currentTarget.getBoundingClientRect();
  const y = ev.clientY - rect.top;
  const hit = positionChartHits.find(h => y >= h.y0 && y <= h.y1);
  if (hit) selectAlternative(hit.id);
});

byId("previous").addEventListener("click", () => { stopPlayback(); move(-1); });
byId("next").addEventListener("click", () => { stopPlayback(); move(1); });

byId("latest").addEventListener("click", () => {
  stopPlayback();
  decisionSelect.selectedIndex = decisionSelect.options.length - 1;
  refreshControls();
  void loadFrame();
});

byId("play").addEventListener("click", () => {
  if (timer !== null) {
    stopPlayback();
    return;
  }
  if (decisionSelect.selectedIndex === decisionSelect.options.length - 1) {
    decisionSelect.selectedIndex = 0;
    refreshControls();
    void loadFrame();
  }
  const btn = byId("play");
  btn.textContent = "Pause";
  btn.classList.add("playing");
  timer = setInterval(() => move(1), 1800);
});

byId("jump-provenance").addEventListener("click", () => {
  const drawer = byId("provenance-drawer");
  drawer.open = true;
  drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
});

document.querySelectorAll("[data-sens-tab]").forEach(btn => {
  btn.addEventListener("click", () => {
    activeSensTab = btn.getAttribute("data-sens-tab");
    document.querySelectorAll("[data-sens-tab]").forEach(b => {
      const on = b === btn;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", String(on));
    });
    if (frame) renderSensitivityTable(frame.record.report.sensitivity);
  });
});

document.querySelectorAll("[data-insp-tab]").forEach(btn => {
  btn.addEventListener("click", () => {
    activeInspTab = btn.getAttribute("data-insp-tab");
    document.querySelectorAll("[data-insp-tab]").forEach(b => {
      const on = b === btn;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", String(on));
    });
    const gatesPane = byId("insp-pane-gates");
    const clockPane = byId("insp-pane-clock");
    gatesPane.hidden = activeInspTab !== "gates";
    clockPane.hidden = activeInspTab !== "clock";
    if (activeInspTab === "clock" && frame) {
      const alt = frame.record.report.explanation.alternatives.find(
        a => a.alternative_id === alternativeSelect.value
      );
      if (alt) {
        renderClockChart(
          alt.time_attribution ? alt.time_attribution.mean_factor_gains : [],
          true
        );
      }
    }
  });
});

document.addEventListener("keydown", ev => {
  const tag = ev.target && ev.target.tagName;
  if (tag === "SELECT" || tag === "INPUT" || tag === "TEXTAREA" || tag === "BUTTON") return;
  if (ev.key === "ArrowLeft") {
    ev.preventDefault();
    stopPlayback();
    move(-1);
  } else if (ev.key === "ArrowRight") {
    ev.preventDefault();
    stopPlayback();
    move(1);
  }
});

let resizeTimer = null;
window.addEventListener("resize", () => {
  if (!frame) return;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    const report = frame.record.report;
    renderPositionChart(report.explanation.alternatives, false);
    if (report.sensitivity) renderSensitivityChart(report.sensitivity, false);
    if (activeInspTab === "clock") {
      const alt = report.explanation.alternatives.find(
        a => a.alternative_id === alternativeSelect.value
      );
      if (alt) {
        renderClockChart(
          alt.time_attribution ? alt.time_attribution.mean_factor_gains : [],
          false
        );
      }
    }
  }, 120);
});

async function start() {
  try {
    catalog = await getJSON("/api/catalog");

    catalog.drivers.forEach(d => driverSelect.add(new Option(d.driver_id, d.driver_id)));

    const interesting = catalog.drivers.find(d => {
      const last = d.decisions[d.decisions.length - 1];
      return last.robust_recommendation_id
        && last.robust_recommendation_id !== last.reference_recommendation_id;
    });

    if (interesting) {
      driverSelect.value = interesting.driver_id;
    }

    populateDecisions();
    await loadFrame();

  } catch (error) {
    byId("status").textContent = "Unavailable";
    byId("notice").textContent = error.message;
  }
}

void start();
"""
