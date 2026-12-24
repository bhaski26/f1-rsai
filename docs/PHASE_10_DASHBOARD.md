# Phase 10 — F1-RSAI Studio (Interactive Race Strategy Platform)

## Overview

**F1-RSAI Studio** is a standalone React + TypeScript + Vite + Apache ECharts motorsport race-strategy, simulation, telemetry, and decision-intelligence application connected directly to the verified Python F1-RSAI backend (`src/f1_rsai/dashboard/`).

All displayed race telemetry, probabilistic Monte Carlo outcome summaries, policy eligibility gates, paired completed-distance clock accounting, scenario stress cases, and SHA-256 provenance digests originate strictly from the verified Python contracts (`DashboardCatalog` and `DashboardFrame`). No telemetry or simulation curves are fabricated in the frontend.

---

## Architecture

```text
frontend/
├── src/
│   ├── app/          # App shell wiring, TanStack Query, StrategyContext, lazy Router
│   ├── charts/       # Live-themed Apache ECharts components + SVG pit-stop timelines
│   ├── components/   # Command Palette (Ctrl+K), Notification Centre, ErrorBoundary, UI primitives
│   ├── features/     # Live Timing Tower, Decision Timeline Bar, Decision Intelligence, Comparison
│   ├── hooks/        # TanStack Query API hooks, AbortSignal cancellation, chart theme sync, hotkeys
│   ├── layouts/      # Persistent collapsible sidebar, compact top bar, bottom replay dock
│   ├── pages/        # 15 lazy-loaded analytical, historical F1, research, and system views
│   ├── schemas/      # Zod runtime validation for settings & local workspaces
│   ├── services/     # Centralized fetch client + runtime contract validators
│   ├── stores/       # Zustand versioned stores (Settings, Workspaces, Notifications)
│   ├── styles/       # Design tokens, base typography, responsive layouts, 6-theme CSS system
│   ├── themes/       # 6 theme presets (Motorsport, Dark, Light, Midnight, Graphite, System)
│   ├── types/        # Strict TypeScript interfaces mirroring Python Pydantic contracts
│   └── utils/        # Motorsport formatting & CSV/JSON/Markdown/Print presentation exporters
└── tests/            # Vitest + React Testing Library unit & integration tests
```

---

## Security & Backend Integration

- **Read-Only Loopback Service**: `dashboard_server.py` binds exclusively to `127.0.0.1`, enforces same-origin `Host`/`Origin`/`Sec-Fetch-Site` checks, and rejects non-`GET` methods with `405`.
- **Real Historical F1 API (`/api/historical/*`)**: `dashboard_historical.py` discovers and validates schema-v3 `CanonicalRaceDataset` snapshots (e.g., 2024 Japanese Grand Prix at Suzuka) from `data/processed/fastf1/canonical/`, exposing:
  - `GET /api/historical/catalog` — validated seasons, Grand Prix events, capability flags, and rejected legacy schema artifacts.
  - `GET /api/historical/session?digest=<sha256>` — official classification, driver roster, laps & sectors, tyre stints, pit stops, weather observations, and FIA race control events.
  - `GET /api/historical/replay?digest=<sha256>&lap=<n>` — availability-aware causal historical replay via `build_canonical_replay` and `reconstruct_observed_state` (explicitly labeling `historical_availability_measured: false`).
  - `GET /api/historical/counterfactual?digest=<sha256>&driver_id=<id>&lap=<n>` — bounded causal counterfactual strategy evaluation strictly excluding future laps and final results, returning `actual_historical_result` separately from simulated baseline and alternative strategy outcomes.
- **Secure Production SPA Serving**: When `frontend/dist/index.html` is built, `python -m f1_rsai.dashboard.dashboard_server --demo` automatically serves the compiled Studio bundle with strict path-traversal rejection, allowlisted MIME types, allowlisted SPA routes (unknown paths still return `404`), and a strict Content Security Policy (`default-src 'none'; script-src 'self'; ... frame-ancestors 'none'`).
- **Legacy Fallback Preserved**: `create_dashboard_server(..., static_dir=None)` and `--legacy-ui` retain the embedded single-file UI with zero breaking changes to Phase 10.1–10.4 tests.
- **Vite Development Proxy**: `frontend/vite.config.ts` binds to `127.0.0.1:5173` and proxies `/api/*` to `http://127.0.0.1:8765` while preserving same-origin headers.

---

## Installation & Launch Commands

### 1. Build Frontend Production Bundle (One-Time / After UI Changes)

```powershell
npm --prefix frontend install
npm --prefix frontend run build
```

### 2. Launch Full F1-RSAI Studio (Python Backend + Compiled React Studio)

```powershell
# Rich synthetic studio showcase (4 drivers, varied compounds, 3 cutoffs, weather & policy stress)
.\.venv\Scripts\python.exe -m f1_rsai.dashboard.dashboard_server --demo

# Standard compact synthetic demo (3 drivers, 2 cutoffs)
.\.venv\Scripts\python.exe -m f1_rsai.dashboard.dashboard_server --demo --profile standard
```

Then open: **http://127.0.0.1:8765**

### 3. Local Frontend Hot-Reload Development Mode

Terminal 1 (Python backend on `127.0.0.1:8765`):
```powershell
.\.venv\Scripts\python.exe -m f1_rsai.dashboard.dashboard_server --demo --profile standard
```

Terminal 2 (Vite dev server on `127.0.0.1:5173` with `/api` proxy):
```powershell
npm --prefix frontend run dev
```

---

## Research Limitations & Integrity Disclaimers

1. **Synthetic Demonstration Only**: `--demo` generates deterministic synthetic race evidence via `TimedRaceEngine`. No live Formula 1 timing feeds are connected.
2. **Not Historically Calibrated**: Empirical P05–P95 quantiles and simulated frequencies reflect the research simulation model and finite Monte Carlo trial counts, not calibrated real-world probability forecasts.
3. **Non-Causal Clock Accounting**: Paired race-clock attribution (`baseline duration - alternative duration`) is descriptive completed-distance accounting, not proof of independent causal effects.
4. **SHA-256 Integrity ≠ Authentication**: Artifact digests verify deterministic content integrity and reproducibility; they are not cryptographic digital signatures.
5. **Local UI Workspaces**: Workspace names, bookmarks, layout presets, and theme settings are stored locally in browser `localStorage`; backend decision histories remain immutable.
6. **No Deployment Authorization**: `deployment_authorized` remains strictly `false` across all contracts and views.

## Final Phase 10 Application Acceptance

Phase 10 has passed its defined research implementation
acceptance gate on 24 December 2026.

The authoritative application engineering and acceptance record
is [Phase 10 Application Engineering](PHASE_10_APPLICATION_ENGINEERING.md).

### Verified results

- Full Python regression: 8,126 passed, 10 skipped, 69 subtests passed in 648.93 seconds.
- Failures: zero.
- Frontend tests: 18 passed.
- Frontend production build: passed.
- Python static analysis: passed.
- Python dependency integrity: passed.
- npm dependency security audits: zero reported vulnerabilities.
- Historical archive integrity: passed.
- Historical replay integrity: passed.
- Production deployment authorization: false.

These final acceptance results supersede earlier implementation
checkpoint counts recorded in this document.
