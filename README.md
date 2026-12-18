# F1-RSAI - F1 Race Strategy AI

> A research-oriented AI, simulation and optimization system
> for Formula 1 race-strategy decision support.

## Overview

F1-RSAI is an independent software engineering and research
project focused on modeling, simulating, evaluating and
optimizing Formula 1 race strategies using publicly available
historical data.

The project combines data engineering, statistical modeling,
machine learning, probabilistic simulation and optimization.

Its long-term objective is to answer questions such as:

- When should a driver pit?
- Which tyre compound should be selected?
- How many pit stops are optimal?
- How does tyre degradation influence strategy?
- How should strategy respond to weather and race-control events?
- What outcomes are likely under uncertain race conditions?
- Which strategies remain robust when assumptions change?

## Current Development Status

**Current phase: Phase 4 - Advanced Predictive Modeling**

**Current milestone: Resilient FastF1 Acquisition**

The project is under active development.

The historical data foundation, baseline analytics and
baseline race-pace prediction engine have been implemented.

Advanced predictive modeling is being developed on top of
a validated, reproducible historical data acquisition system.

## Implemented Capabilities

### Historical Data Foundation

- Jolpica historical lap-data acquisition.
- Raw data persistence.
- Canonical lap schemas.
- Data validation and profiling.
- Parquet storage and integrity verification.
- Data-source comparison and quality assessment.

### Baseline Analytics

- Historical lap-time analysis.
- Anomaly detection.
- Missing-data analysis.
- Driver-level chronological observations.
- Modeling readiness assessment.

### Baseline Predictive Modeling

- Leakage-aware historical feature engineering.
- Chronological dataset splitting.
- Statistical race-pace baselines.
- Ridge regression.
- Random Forest regression.
- Histogram Gradient Boosting regression.
- Model evaluation and comparison.
- Prediction interfaces.
- Model artifact persistence and integrity verification.

### FastF1 Acquisition

- Online race-session acquisition.
- Cache-only acquisition through isolated subprocesses.
- Snapshot-only acquisition and replay.
- Provider cache ownership and lifecycle management.
- Authentication configuration and offline prohibition.
- Python-level network and process isolation.
- Restricted worker environment inheritance.
- Structured acquisition failure classification.
- Bounded retry behavior.
- Provider state restoration and quarantine.
- Versioned race-session snapshots.
- Snapshot discovery and temporal selection.
- Manifest and table integrity validation.
- Interrupted-publication recovery.
- Concurrency and subprocess lifecycle testing.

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

The architecture is being implemented incrementally.

The complete simulation, optimization and real-time
decision-support components are not yet implemented.

## Development Roadmap

| Phase | Component | Status |
|---|---|---|
| 0 | Formal specification and initialization | Complete |
| 1 | Historical data foundation | Complete |
| 2 | Baseline analytics and modeling readiness | Complete |
| 3 | Baseline predictive modeling | Complete |
| 4 | Advanced predictive modeling | In progress |
| 5 | Tyre degradation modeling | Planned |
| 6 | Pit-stop and strategy optimization | Planned |
| 7 | Race simulation and probabilistic evaluation | Planned |
| 8 | Real-time telemetry and strategy intelligence | Planned |
| 9 | Explainable strategy recommendations | Planned |
| 10 | Interactive strategy dashboard | Planned |
| 11 | Production engineering and deployment | Planned |

Completed phases refer to their defined baseline scope,
not every possible future enhancement.

## Current Phase

Phase 4 includes:

1. Expanded historical data acquisition.
2. Multi-race and multi-season datasets.
3. Extended canonical race-session schemas.
4. Dataset validation and persistence.
5. Race-context feature engineering.
6. Race-level chronological splitting.
7. Advanced predictive models.
8. Hyperparameter optimization.
9. Predictive uncertainty estimation.
10. Cross-race and cross-season evaluation.
11. Model diagnostics and champion selection.
12. Integration and regression verification.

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

Dependency requirements are defined in `pyproject.toml`.

The FastF1 integration currently pins FastF1 3.10.0
and requests-cache 1.3.3.

Windows is the primary verified development environment.

## Quality Verification

```cmd
ruff check src tests experiments
black --check src tests experiments
mypy src
python -m pytest -q -rs --tb=short
python -m pip check
git diff --check
```

The project uses automated testing and static analysis to
protect implemented behavior during incremental development.

## Reference Data Verification

The current FastF1 reference race is the 2024 Japanese
Grand Prix.

| Table | Rows |
|---|---:|
| Laps | 907 |
| Weather | 181 |
| Race control messages | 66 |
| Results | 20 |
| Total | 1174 |

Real cached acquisition and repeated data consistency
have been verified for this reference race.

Comprehensive cross-race and cross-season validation
remains part of Phase 4.

## Baseline Modeling Results

Initial race-pace modeling experiments used chronological
evaluation on historical Japanese Grand Prix lap data.

A rolling-median baseline was selected using validation
performance rather than model complexity.

The initial experiments establish a reproducible modeling
workflow, not evidence of generalization across Formula 1
circuits or seasons.

More complex models will be retained only when supported
by appropriate experimental evidence.

## Documentation

| Document | Description |
|---|---|
| [Research Specification](docs/RESEARCH_SPECIFICATION.md) | Original research objectives and system concept |
| [Data Sources](docs/DATA_SOURCES.md) | Historical data-source assessment |
| [Canonical Schema](docs/CANONICAL_SCHEMA.md) | Canonical data architecture |
| [Canonical Lap Schema](docs/CANONICAL_LAP_SCHEMA.md) | Canonical lap-record contract |
| [FastF1 Acquisition](docs/FASTF1_ACQUISITION.md) | Acquisition architecture, operation and limitations |

The original research specification is preserved as a
historical design document. This README reflects the
current implementation roadmap.

## Repository Organization

```text
f1-rsai/
    data/
    docs/
    experiments/
    src/
        f1_rsai/
    tests/
    README.md
    pyproject.toml
    LICENSE
```

Additional components are introduced as their
implementation becomes necessary.

Generated datasets, provider caches and local artifacts
are managed separately from source code.

## Research Principles

### Correctness over complexity

Prefer a simpler method when it provides more reliable
or better-supported results.

### Evidence over assumptions

Architectural and modeling decisions must be supported
by experiments, measurements or established reasoning.

### Information leakage prevention

Predictions must use only information available at
the relevant decision point.

### Reproducibility

Data, configuration, code versions and experimental
conditions must be traceable.

### Explicit uncertainty

Probabilistic outcomes must not be presented as
certain predictions.

### Scientific validity

Model performance must be evaluated using appropriate
temporal and cross-race validation.

### Reliability

Failures must be detected, classified and handled
without silently compromising data integrity.

## Limitations

Public Formula 1 data cannot reproduce the full
information available to professional race teams.

Important limitations include:

- Incomplete tyre-state information.
- Unknown exact fuel loads.
- Incomplete vehicle dynamics.
- Limited competitor strategy information.
- Provider availability and historical coverage.
- Historical observations that may not have been
  available at the original decision time.
- Uncertainty in weather, traffic and race-control events.
- Differences between historical seasons and regulations.

Python-level acquisition isolation is not equivalent
to an operating-system security sandbox.

The project does not currently claim production-ready
live race-strategy recommendations.

## Disclaimer

F1-RSAI is an independent research and engineering project.

It is not affiliated with, endorsed by or representative
of Formula 1, the FIA or any Formula 1 team.

Strategy outputs are experimental results based on
publicly available observations and modeled assumptions.

## License

This project is released under the MIT License.

See [LICENSE](LICENSE) for details.