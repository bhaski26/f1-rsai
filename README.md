# F1-RSAI - F1 Race Strategy AI

> A research-oriented AI, simulation and optimization system
> for Formula 1 race-strategy decision support.

## Overview

F1-RSAI is an independent software engineering and research project focused
on modeling, simulating, evaluating and optimizing Formula 1 race strategies
using publicly available historical data.

The project combines data engineering, statistical modeling, machine
learning, probabilistic simulation and optimization. It investigates
pit-stop timing, tyre selection, degradation, weather, race-control events,
uncertain outcomes and robust strategy selection.

## Current Development Status

**Current phase: Phase 11 - Offline operational research readiness accepted**

The baseline historical data, predictive modeling, tyre degradation and
strategy optimization layers are implemented. Phase 7 integrates them into
race simulation, adaptive strategy and probabilistic evaluation.

Phase 7 has passed the full regression acceptance gate with 7,979 tests passed, 10 platform-dependent tests skipped and zero failures. Phase 8 has subsequently passed its acceptance gate.

## Implemented Capabilities

### Historical Data and Analytics

- Jolpica historical lap-data acquisition and raw persistence.
- Canonical lap and extended race-session schemas.
- Data validation, profiling and Parquet integrity verification.
- Historical lap-time, anomaly and missing-data analysis.
- Leakage-aware feature engineering and chronological evaluation.

### FastF1 Acquisition

- Online, cache-only subprocess and snapshot-only acquisition.
- Cache ownership, authentication and offline network restrictions.
- Restricted worker environments and structured failure handling.
- Bounded retries, provider restoration and quarantine.
- Versioned snapshot discovery, selection and manifest validation.
- Interrupted-publication recovery and lifecycle tests.

### Predictive Modeling and Tyre Degradation

- Statistical race-pace baselines and regression models.
- Model evaluation, uncertainty and artifact integrity.
- Hierarchical tyre degradation inference and compound effects.
- Bounded early-age inference and fitted degradation integration.

### Pit Strategy Optimization

- Physical tyre inventory, optional remounting and stint constraints.
- Pit-loss and remaining-race forecasts.
- Bounded candidate enumeration and strategy ranking.
- Traffic, neutralization and dynamic replanning.
- Scenario-based uncertainty, risk and paired strategy evaluation.

### Race Simulation and Probabilistic Evaluation

- Immutable race state and vehicle progression.
- Fitted dry and assumed wet-tyre performance.
- Deterministic event simulation and adaptive pit strategy.
- Independent chronological lap crossings and lapped traffic.
- Classification, red-flag suspension and standing/rolling restarts.
- Full-race and conditional mid-race Monte Carlo.
- Paired strategy alternatives and empirical outcome distributions.
- Reproducible seeds, provenance fingerprints and deterministic replay.

## System Architecture

```text
Historical Data Sources
          |
          v
Acquisition and Validation
          |
          v
Canonical Data and Feature Engineering
          |
          v
Predictive Models and Uncertainty Estimation
          |
          v
Tyre and Race-State Modeling
          |
          v
Race Simulation
          |
          v
Strategy Generation and Optimization
          |
          v
Probabilistic Strategy Evaluation
          |
          v
Explainable Decision Support
```

## Development Roadmap

| Phase | Component | Status |
|---|---|---|
| 0 | Formal specification and initialization | Complete |
| 1 | Historical data foundation | Complete |
| 2 | Baseline analytics and modeling readiness | Complete |
| 3 | Baseline predictive modeling | Complete |
| 4 | Advanced predictive modeling | Baseline implemented |
| 5 | Tyre degradation modeling | Baseline implemented |
| 6 | Pit-stop and strategy optimization | Baseline implemented |
| 7 | Race simulation and probabilistic evaluation | Complete |
| 8 | Real-time telemetry and strategy intelligence | Complete |
| 9 | Explainable strategy recommendations | Complete |
| 10 | Interactive strategy dashboard and historical analysis | Complete (research scope) |
| 11 | Operational readiness and application engineering | Offline accepted; online acquisition deferred |

Completed phases refer to their defined baseline scope, not every possible
future enhancement.

## Installation

Python 3.11 or 3.12 is required.

### Windows

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Dependency requirements are defined in `pyproject.toml`. The FastF1
integration pins FastF1 3.10.0 and requests-cache 1.3.3. Windows is the
primary verified development environment.

## Quality Verification

```cmd
ruff check .
black --check .
mypy src
python -m pytest -q -rs --tb=short
python -m pip check
git diff --check
```

The final Phase 7 acceptance gate includes all prior-phase regression tests,
not only the filtered race simulation suite.

## Reference Data and Baseline Results

The initial FastF1 reference race is the 2024 Japanese Grand Prix.

| Table | Rows |
|---|---:|
| Laps | 907 |
| Weather | 181 |
| Race control messages | 66 |
| Results | 20 |
| Total | 1174 |

Real cached acquisition and repeated data consistency were verified for this
reference race. These figures describe the reference experiment, not
comprehensive cross-race or cross-season validation.

Initial historical race-pace experiments selected a rolling-median baseline
using chronological validation performance rather than model complexity.
These experiments establish a reproducible modeling workflow, not evidence
of generalization across every circuit or season.

## Documentation

| Document | Description |
|---|---|
| [Research Specification](docs/RESEARCH_SPECIFICATION.md) | Original research objectives and system concept |
| [Data Sources](docs/DATA_SOURCES.md) | Historical data-source assessment |
| [Canonical Schema](docs/CANONICAL_SCHEMA.md) | Canonical data architecture |
| [Canonical Lap Schema](docs/CANONICAL_LAP_SCHEMA.md) | Canonical lap-record contract |
| [FastF1 Acquisition](docs/FASTF1_ACQUISITION.md) | Acquisition operation and limitations |
| [Phase 4](docs/PHASE4_ADVANCED_PACE_MODELING.md) | Advanced predictive modeling |
| [Phase 5](docs/PHASE5_TYRE_DEGRADATION_INTELLIGENCE.md) | Tyre degradation inference |
| [Phase 6](docs/PHASE_6_PIT_STRATEGY_OPTIMIZATION.md) | Pit strategy optimization |
| [Phase 7](docs/PHASE_7_RACE_SIMULATION.md) | Race simulation, conditional Monte Carlo and acceptance |
| [Phase 8](docs/PHASE_8_TELEMETRY_AND_STRATEGY.md) | Real-time telemetry and adaptive strategy |
| [Phase 9](docs/PHASE_9_EXPLAINABLE_STRATEGY.md) | Explainable strategy recommendations and decision history |
| [Phase 10](docs/PHASE_10_APPLICATION_ENGINEERING.md) | F1-RSAI Studio frontend, historical race explorer, security and acceptance |

The original research specification is preserved as a historical design
document. This README reflects the implementation roadmap.

## Repository Organization

```text
f1-rsai/
    data/
    docs/
    experiments/
    frontend/
    src/
        f1_rsai/
    tests/
    README.md
    pyproject.toml
    LICENSE
```

Generated datasets, provider caches and local artifacts are managed
separately from source code.

## Research Principles

- **Correctness over complexity:** Prefer reliable, supported methods.
- **Evidence over assumptions:** Make modeling assumptions explicit.
- **Information leakage prevention:** Use only information available at
  the relevant decision point.
- **Reproducibility:** Trace data, configuration, artifacts and code.
- **Explicit uncertainty:** Probabilistic outcomes are not certainties.
- **Scientific validity:** Require appropriate temporal and cross-race evaluation.
- **Reliability:** Detect failures without silently compromising integrity.

## Limitations

Public Formula 1 data cannot reproduce the information available to teams.
Unknown fuel loads, incomplete tyre and vehicle information, limited
competitor strategy detail, provider availability, changing conditions
and sporting rules constrain the models.

Wet-weather dynamics, traffic exposure, incident probabilities and restart
behavior include explicit research approximations. Simulated outcome
probabilities are conditional on their scenario assumptions. Further
historical calibration, detailed telemetry validation and live system
engineering remain necessary.

Python-level acquisition isolation is not equivalent to an operating-system
security sandbox. The project does not claim production-ready live
race-strategy recommendations.

## Disclaimer

F1-RSAI is an independent research and engineering project. It is not
affiliated with, endorsed by or representative of Formula 1, the FIA or
any Formula 1 team.

Strategy outputs are experimental results based on publicly available
observations and modeled assumptions.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

## Phase 8 Acceptance

Phase 8 research implementation is complete.

- Full regression: 8,063 passed, 10 skipped, 34 subtests passed in 445.63 seconds.
- Failures: zero.
- Ruff, Black, Mypy, dependency and Git integrity checks: passed.
- Engineering documentation: [Phase 8](docs/PHASE_8_TELEMETRY_AND_STRATEGY.md).
- Production deployment authorization: false.
- Phase 9 has subsequently passed its acceptance gate.

## Phase 9 Acceptance

Phase 9 research implementation is complete.

- Full regression: 8,101 passed, 10 skipped, 42 subtests passed in 489.69 seconds.
- Failures: zero.
- Ruff, Black, Mypy, dependency and Git integrity checks: passed.
- Engineering documentation: [Phase 9](docs/PHASE_9_EXPLAINABLE_STRATEGY.md).
- Production deployment authorization: false.
- Phase 10 has subsequently passed its acceptance gate.

## Phase 10 Acceptance

F1-RSAI Studio is the interactive application layer of the
F1-RSAI race-strategy research system.

Phase 10 has completed its defined research implementation and
automated acceptance gate on 24 December 2026.

### Final verified results

| Verification | Result |
|---|---|
| Python full regression | 8,126 passed |
| Python failures | 0 |
| Platform-dependent skipped tests | 10 |
| Python subtests | 69 passed |
| Frontend tests | 18 passed |
| Frontend test files | 5 passed |
| Ruff | Passed |
| Black | 606 files verified |
| Mypy | 292 source modules verified |
| TypeScript | Passed |
| ESLint | Passed |
| Frontend production build | Passed |
| npm dependency audits | 0 reported vulnerabilities |

### Application capabilities

- Interactive race-strategy command centre.
- Historical Formula 1 race explorer.
- Multi-season cached archive discovery.
- Driver and race selection.
- Historical replay with explicit availability boundaries.
- Counterfactual strategy research.
- Probabilistic race simulation and scenario analysis.
- Explainable strategy recommendations.
- Decision history and experiment inspection.
- Interactive telemetry and tyre visualizations.
- Six application themes and configurable interface density.
- Local workspace persistence and data export.

### Application startup

Activate the Python virtual environment and install the locked
frontend dependencies:

    npm --prefix frontend ci

Build the production frontend:

    npm --prefix frontend run build

Launch the complete application:

    python -m f1_rsai.dashboard.dashboard_server --demo --profile studio

Open http://127.0.0.1:8765 in a web browser.

### Historical analysis boundaries

The application dynamically discovers validated locally cached
historical race archives.

The verified actual historical reference archive is the
2024 Japanese Grand Prix.

On-demand acquisition of every historical season and race
directly from the application has not yet been implemented.

Unavailable high-frequency telemetry is not fabricated.

Historical counterfactual outcomes remain bounded research
estimates and are not calibrated live race-strategy recommendations.

### Engineering documentation

- [Phase 10 Dashboard](docs/PHASE_10_DASHBOARD.md)
- [Phase 10 Application Engineering](docs/PHASE_10_APPLICATION_ENGINEERING.md)

**Production deployment authorization: false.**

**Next phase: Phase 11 - Production Engineering and Deployment.**

<!-- PHASE11_ACCEPTANCE_BEGIN -->

## Phase 11 Acceptance

The local research application has passed the offline operational acceptance gate.

- Full Python regression: 8271 passed, 10 skipped, 69 subtests passed in 1052.81s (0:17:32).
- Frontend regression: Tests  18 passed (18).
- Ruff: passed.
- Black: passed.
- Mypy: passed.
- Python dependency integrity: passed.
- Frontend typecheck: passed.
- Frontend lint: passed.
- Compiled frontend build: passed.
- Full npm dependency audit: passed.
- Production npm dependency audit: passed.
- Compiled application HTTP smoke test: passed.
- Historical reference replay: verified.
- Reference counterfactual: verified.
- Local transport security: verified.
- Reproducibility fingerprint: `2f6813250b70931d20b8aefb69ff39e243f3b4801a83a05549f60a6c3fff090b`.
- Git diff integrity: passed.
- Offline Phase 11 research readiness: accepted.
- Authenticated online acquisition: deferred; not verified.
- Production deployment authorization: false.

Engineering documentation: [Phase 11](docs/PHASE_11_OPERATIONAL_READINESS.md).

Launch with `launch_dashboard.cmd`.

<!-- PHASE11_ACCEPTANCE_END -->

## F1-RSAI v1.0.0 Public Release

Live application: https://f1-rsai.vercel.app

Version 1.0.0 is available as a hosted research preview with verified synthetic race strategy evidence, an interactive engineering workstation, explainable recommendations, and automated GitHub-to-Vercel deployment. Historical archive integration remains a subsequent milestone. Operational race strategy authorization remains false.
