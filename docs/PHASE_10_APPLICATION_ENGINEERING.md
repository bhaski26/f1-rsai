# Phase 10 — F1-RSAI Studio Application Engineering & Acceptance

## 1. Overview

**F1-RSAI Studio** is the Phase 10 interactive motorsport race-strategy, historical Grand Prix analysis, telemetry inspection, and probabilistic simulation platform built on top of the verified F1-RSAI Python research engine (`src/f1_rsai/`).

The application replaces the single-file embedded HTML dashboard prototype with a standalone React + TypeScript + Vite + Apache ECharts frontend (`frontend/`) served securely by the existing read-only loopback Python backend (`src/f1_rsai/dashboard/`), while preserving the embedded fallback UI (`static_dir=None` / `--legacy-ui`) for full backwards compatibility with Phase 10.1–10.4 server tests.

---

## 2. Application Architecture

### 2.1 Frontend Stack (`frontend/`)

- **Core**: React 19, TypeScript 5.8 (strict mode + `noUncheckedIndexedAccess`), Vite 6.4.6.
- **Routing & State**: React Router 7 (15 lazy-loaded routes), TanStack Query 5 (caching + `AbortSignal` cancellation), Zustand 5 (versioned `localStorage` persistence), Zod 4.6.7 (runtime validation of persisted settings, workspaces, and API contracts).
- **Visualization & UI**: Apache ECharts 6.1.0 (live-themed interactive charts with `ResizeObserver`, PNG export, and full-screen chart inspection modal), Lucide React icons, Framer Motion (respecting `prefers-reduced-motion` and explicit reduced-motion settings), custom CSS design-token system (`4px–48px` spacing scale).
- **Testing & Linting**: Vitest 5.1.2, React Testing Library, jsdom 31.3.0, ESLint 9.

### 2.2 Navigation & Progressive Disclosure

- **7-Group Collapsible Sidebar**: `Home`, `Race Centre` (`Race Command Centre`, `Historical Race Explorer`), `Strategy` (`Strategy Intelligence`, `Decision Explanations`), `Analytics` (`Telemetry`, `Tyres & Stints`), `Simulation` (`Race Simulation`, `Scenario Analysis`), `Research` (`Decision History`, `Experiments & Reports`, `Data Library`, `Model & Data Integrity`), and `Settings` (`Preferences`, `Help & Documentation`). Only the active section expands by default.
- **Single-Row Top Bar**: Breadcrumb context, driver selector (when in strategy simulation views), Command Palette (`Ctrl+K`), mode shortcut (`Historical F1` / `Strategy Sim`), Theme Quick Switcher, Notification Centre, and explicit data provenance badge (`DATA: HISTORICAL F1` or `DATA: SYNTHETIC`).
- **Progressive Disclosure**: Technical details (Policy Eligibility Gates, Evaluated Candidate Table, Model Assumptions, Causal Provenance, Session Weather, and full FIA Race-Control Log) expand on demand in default `Comfortable` mode and expand automatically in `Engineering Workstation` density mode. Critical warnings (`SYNTHETIC`, `UNCALIBRATED`, `UNAVAILABLE`, `DIVERGENCE`, `deployment_authorized: false`) remain visible at all times.

### 2.3 Theme & Interface Density System

- **6 Complete Themes**: `Motorsport` (default), `Dark`, `Light`, `Midnight`, `Graphite`, and `System` (OS-synchronized), plus 7 accent overrides, 4 chart palettes (including Okabe-Ito colorblind-safe), font size scale, table row density, and enhanced border contrast. All themes synchronize across surfaces, tables, tooltips, modals, and live ECharts instances.
- **3 Interface Density Modes**:
  - **Comfortable (Default)**: Relaxed spacing (`24px` section gaps, `14px` body, comfortable table padding, progressive disclosure collapsed by default).
  - **Compact**: Tighter padding and denser table rows.
  - **Engineering Workstation**: High-density desktop workstation layout expanding analytical panels, pit timelines, and policy gates simultaneously.

### 2.4 Backend Integration & Security (`src/f1_rsai/dashboard/`)

- **Read-Only Loopback Server (`dashboard_server.py`)**: Binds exclusively to `127.0.0.1`, rejects non-`GET` methods with `405`, enforces same-origin `Host` / `Origin` / `Sec-Fetch-Site` checks (`403`), sets `X-Content-Type-Options: nosniff`, and applies a strict Content Security Policy (`frame-ancestors 'none'`).
- **Secure SPA Serving**: Auto-detects compiled `frontend/dist/index.html` in CLI mode, strictly enforces resolved path containment (blocking `..` traversal), allowlists MIME types, and allowlists SPA routes (unknown paths return `404`).
- **Synthetic Strategy Endpoints**:
  - `GET /api/catalog` — verified session, circuit, driver list, and hash-linked decision catalog.
  - `GET /api/frame?driver_id=<id>&cutoff_ms=<ms>` — immutable decision frame, observed telemetry, strategy alternatives, policy gates, non-causal clock accounting, and scenario sensitivity.
- **Real Historical Formula 1 Endpoints (`dashboard_historical.py`)**:
  - `GET /api/historical/catalog` — validated schema-v3 canonical race discovery, dynamic season list, capabilities, and explicitly reported rejected legacy schema artifacts.
  - `GET /api/historical/session?digest=<sha256>` — official classification, driver roster, laps & sectors, derived canonical tyre stints, pit stops, weather telemetry, and FIA race-control events.
  - `GET /api/historical/replay?digest=<sha256>&lap=<n>` — availability-aware causal replay via `build_canonical_replay()` and `reconstruct_observed_state()`, using the earliest timestamped completion of the selected lap plus the explicit timing availability delay, while excluding race-control messages with unresolved clocks and flagging `historical_availability_measured: false`.
  - `GET /api/historical/counterfactual?digest=<sha256>&driver_id=<id>&lap=<n>` — bounded 4-car nearest-rival counterfactual evaluation over a 4-lap remaining horizon using lap-aligned observations at or before a declared historical availability cutoff and restricting inputs to laps `<= lap`, executing `TimedRaceEngine`, `MidRaceMonteCarloSimulator`, `evaluate_live_strategy`, `explain_live_strategy`, `evaluate_strategy_sensitivity`, and `build_strategy_report`. Returns `actual_historical_result` strictly separated from `report` simulated baseline and alternative outcomes.

---

## 3. Historical Data Coverage & Verification

- **Verified Local Reference Archive**: `2024 Japanese Grand Prix` (Round 4, Race, FastF1 3.10.0 canonical schema v3): 20 participating drivers, 907 laps (with sector timing), 74 canonical tyre stints, 55 pit stops, 181 weather observations, 66 FIA race-control events, and 20 official results.
- **Legacy Cache Validation**: Two legacy schema v1/v2 snapshots in `data/processed/fastf1/canonical/` are strictly rejected and surfaced under Skipped Artifacts rather than silently loaded.
- **Multi-Season Dynamic Verification**: Automated acceptance testing (`test_multi_season_catalog_dynamically_lists_and_loads_distinct_races`) proves dynamic discovery and loading across multiple seasons (`2024 Japanese Grand Prix` + `2023 British Grand Prix` schema-v3 fixture) without hardcoding season, event, or driver rosters.
- **Unavailable Channels Handled Honestly**: High-frequency car telemetry channels (speed, throttle, brake, gear, RPM, DRS) and XY circuit coordinates are not stored in canonical v3 lap snapshots and are explicitly marked `UNAVAILABLE` (`car_telemetry_available: false`, `circuit_geometry_available: false`).

---

## 4. Installation, Build & Launch Commands

### 4.1 One-Time Frontend Setup & Production Build

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
```

### 4.2 Launch F1-RSAI Studio (Python Backend + Compiled Frontend)

```powershell
# Standard synthetic profile (~35s startup) + real cached Historical F1 archives
.\.venv\Scripts\python.exe -m f1_rsai.dashboard.dashboard_server --demo --profile standard

# Richer 4-driver synthetic profile (~50s startup)
.\.venv\Scripts\python.exe -m f1_rsai.dashboard.dashboard_server --demo --profile studio

# Legacy single-file embedded UI fallback
.\.venv\Scripts\python.exe -m f1_rsai.dashboard.dashboard_server --demo --legacy-ui
```

Open **http://127.0.0.1:8765** in your browser.

### 4.3 Frontend Hot-Reload Development Mode

Terminal 1 (Python API server on `127.0.0.1:8765`):
```powershell
.\.venv\Scripts\python.exe -m f1_rsai.dashboard.dashboard_server --demo --profile standard
```

Terminal 2 (Vite dev server on `127.0.0.1:5173` with same-origin `/api` proxy):
```powershell
npm --prefix frontend run dev
```

---

## 5. Verification & Acceptance Results

Final acceptance date: 24 December 2026.

### 5.1 Frontend verification

- Node.js: 24.15.0.
- npm: 11.12.1.
- TypeScript type checking: passed.
- ESLint: passed.
- Vitest: 18 tests passed across 5 test files.
- Vite production build: passed.
- Production modules transformed: 2,832.
- Production build duration: 8.07 seconds.
- Reproducible installation from the dependency lockfile: verified.

### 5.2 Dependency security verification

The following direct dependency upgrades resolved the seven
previously reported npm vulnerabilities:

| Dependency | Accepted version |
|---|---|
| Apache ECharts | 6.1.0 |
| Zod | 4.6.7 |
| Vitest | 5.1.2 |
| jsdom | 31.3.0 |
| Vite | 6.4.6 |

- Complete npm dependency audit: zero reported vulnerabilities.
- Production-only npm dependency audit: zero reported vulnerabilities.
- Python dependency integrity: passed.

These results describe the acceptance checkpoint and do not
constitute a guarantee against future vulnerabilities.

### 5.3 Python full regression

- Full unfiltered regression: 8,126 passed, 10 skipped, 69 subtests passed in 648.93 seconds.
- Failures: zero.
- Ruff: passed.
- Black: 606 Python files verified.
- Mypy: 292 source modules verified.
- Python dependency integrity: passed.
- Git working-tree diff integrity: passed.
- Dashboard regression: 25 tests and 27 subtests passed.

The ten skipped tests concern symbolic-link filesystem safety
functionality unavailable on the verified Windows installation.

### 5.4 Historical archive integrity

Historical archive discovery validates canonical content
fingerprints and rejects mismatched filenames.

Initial archive discovery is synchronized to prevent concurrent
requests from observing partially initialized catalog contents.

Independent regression fixtures verify valid and invalid archive
fingerprints, deterministic catalog discovery and concurrent
multi-season archive access.

### 5.5 Historical replay integrity

Historical replay uses the earliest recorded completion of the
selected lap plus the explicit timing availability delay.

Race-control observations with unresolved relative availability
timestamps remain excluded from causal replay.

Historical availability delays are hypothetical and do not
represent measured historical provider delivery timestamps.

### 5.6 Counterfactual strategy integrity

Historical counterfactual reports expose a historical input
cutoff separately from the simulation checkpoint.

Counterfactual field construction is lap-aligned rather than an
instantaneous decision at the selected driver's lap crossing.

The bounded research model uses assumed fuel mass, assumed tyre
inventory, assumed initial conditions, two Monte Carlo trials
and a four-lap evaluation horizon.

Actual historical results remain separated from simulated outcomes.

The resulting estimates are not historically calibrated
probabilities or authorized live race recommendations.

### 5.7 Real historical coverage

The 2024 Japanese Grand Prix remains the verified actual
historical reference archive.

The additional 2023 British Grand Prix dataset used for
multi-season tests is a synthetic schema-compatible fixture,
not a second independently acquired historical race.

Dynamic catalog discovery supports additional valid cached
archives. Universal on-demand historical acquisition has not
yet been implemented.

### 5.8 Build warnings and operational limitations

The production build completed with non-fatal Rollup annotation
warnings originating in Zod and a large-chunk warning for ECharts.

ESLint 9.39.5 emits a dependency support deprecation warning.

These remain maintenance considerations for Phase 11.

Automated frontend regression passed after dependency upgrades.
Independent browser-based visual regression and Playwright
end-to-end verification have not been performed.

### 5.9 Final acceptance verdict

| Acceptance criterion | Result |
|---|---|
| Python research implementation | Accepted |
| Full Python regression | Passed |
| Automated frontend regression | Passed |
| Frontend production build | Passed |
| Historical archive integrity | Passed |
| Historical replay integrity | Passed |
| Reported npm vulnerabilities | Zero |
| Universal historical acquisition | Not implemented |
| Historical probability calibration | Not established |
| Production deployment authorization | False |

Phase 10 is complete within its defined research implementation scope.

The next development phase is Phase 11 - Production Engineering
and Deployment.

---

## 6. Known Limitations & Explicit Scope Boundaries

1. **Research-Only Deployment**: `deployment_authorized` remains strictly `false` and `historically_calibrated` remains `false` across all contracts and views.
2. **Reverted Workstation Features**: Browser Fullscreen API mode, Workspace Focus Mode, and drag-and-drop resizable grid panels (`react-grid-layout`) were explicitly reverted at user request in favor of the simpler, spacious fixed-grid progressive-disclosure layout. Individual ECharts visualizations retain their full-screen chart inspection modal and PNG export.
3. **Playwright E2E Suite Not Installed**: Automated frontend verification uses Vitest + React Testing Library (`18` unit/integration tests); no separate Playwright test suite was added to `frontend/package.json`.
4. **Local Historical Archive Scope**: Offline canonical cache currently contains one validated schema-v3 Grand Prix (`2024 Japanese Grand Prix`); on-demand online FastF1 downloading from the UI is not exposed (the backend remains strictly read-only `GET`).
5. **High-Frequency Telemetry & Circuit Maps**: Speed/throttle/brake/gear/RPM channels and XY circuit outlines are not present in canonical v3 lap datasets and are never fabricated.
6. **Counterfactual & Replay Priors**: Historical causal replay uses explicit hypothetical availability delays (`historical_availability_measured: false`), and historical counterfactual evaluations use explicit fuel/tyre-inventory assumptions over a bounded 4-lap horizon.
7. **SHA-256 Digests**: Fingerprints verify deterministic content integrity and reproducibility, not cryptographic authentication.
