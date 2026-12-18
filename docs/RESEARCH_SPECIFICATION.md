# F1-RSAI — F1 Race Strategy AI

> **A research-oriented AI, simulation, and optimization system for Formula 1 race-strategy decision support.**

F1-RSAI is an advanced software engineering and research project focused on understanding, simulating, evaluating, and optimizing Formula 1 race strategies using historical data, machine learning, probabilistic simulation, and optimization techniques.

The long-term objective is to develop a reproducible decision-support system capable of answering questions such as:

* When should a driver pit?
* Which tyre compound should be selected?
* How many pit stops are optimal?
* What is the expected outcome of a strategy?
* How does tyre degradation affect the optimal strategy?
* How should strategy change under Safety Car or VSC conditions?
* How robust is a strategy to uncertain weather, degradation, traffic, and competitor behavior?
* What is the probability of a win, podium, points finish, or other outcome?
* How should the recommended strategy change when the race state changes?

F1-RSAI is **not intended to reproduce the proprietary strategy systems used by Formula 1 teams**. Publicly available data cannot provide that level of fidelity. Instead, the project aims to build a rigorous research and engineering simulation inspired by publicly observable Formula 1 race behavior.

---

## Status

**Current phase:** Phase 0 — Formal Specification / Repository Initialization

**Implementation status:** Not yet started

The project is being developed incrementally:

```text
DATA
  ↓
VALIDATION
  ↓
EDA
  ↓
BASELINES
  ↓
TYRE DEGRADATION
  ↓
LAP-TIME MODELING
  ↓
RACE SIMULATION
  ↓
STRATEGY ENUMERATION
  ↓
MONTE CARLO SIMULATION
  ↓
OPTIMIZATION
  ↓
UNCERTAINTY & ROBUSTNESS
  ↓
ML ENHANCEMENT
  ↓
ADVANCED OPTIMIZATION
  ↓
REAL-TIME DECISION SUPPORT
```

The order is deliberate. Complex AI methods will not be introduced until the underlying data, models, simulator, and evaluation methodology are sufficiently reliable.

---

# 1. Problem Statement

Formula 1 race strategy is a sequential decision-making problem under uncertainty.

A strategy decision depends on a continuously changing race state involving variables such as:

* circuit
* lap number
* race distance
* driver position
* tyre compound
* tyre age and condition
* historical lap times
* fuel/load
* weather
* track temperature
* track evolution
* traffic
* competitor positions
* gaps
* Safety Car / VSC conditions
* pit-lane characteristics
* competitor behavior

A useful strategy system therefore cannot be reduced to a simple classification model such as:

> "Pit on lap 20."

Instead, the system must reason about possible future race states and compare alternative strategies under uncertainty.

F1-RSAI approaches this as a combination of:

**prediction + simulation + optimization + uncertainty estimation + decision support.**

---

# 2. Objectives

The primary objective is to develop a sophisticated, reproducible, research-oriented system that can:

1. Analyze historical Formula 1 race data.
2. Model lap-time behavior.
3. Estimate tyre degradation.
4. Model the effects of fuel/load, weather, track evolution, traffic, and race phase where supported by data.
5. Simulate race progression.
6. Generate valid candidate strategies.
7. Evaluate strategies through probabilistic simulation.
8. Optimize strategies according to configurable objectives.
9. Quantify uncertainty and robustness.
10. Explain why a strategy is preferred.
11. Evaluate model and simulator performance using rigorous temporal validation.
12. Progress toward real-time race-strategy decision support.

---

# 3. Core Research Questions

The project will investigate questions such as:

### Tyre degradation

* How does degradation vary across compounds?
* Is degradation approximately linear?
* How does it vary by circuit?
* How does tyre age influence lap time?
* How much driver- and environment-specific variation exists?

### Lap-time prediction

Can lap time be modeled as:

```text
LapTime =
f(
    track,
    driver,
    tyre compound,
    tyre age,
    fuel/load,
    weather,
    track evolution,
    traffic,
    race phase
)
```

while avoiding information that would not have been available at the time of prediction?

### Strategy

Given a race state:

```text
State → Candidate Strategies → Simulated Outcomes → Optimization → Recommendation
```

which strategy produces the best expected outcome?

### Robustness

Does the strategy remain competitive when assumptions change?

Examples:

* degradation +15%
* earlier Safety Car
* later Safety Car
* unexpected rain
* competitor pits earlier
* competitor remains on track
* increased traffic
* different tyre performance assumptions

### AI

Do more sophisticated ML or optimization methods actually outperform simpler baselines?

If they do not, the simpler method will be retained.

---

# 4. System Concept

At a high level:

```text
                    ┌─────────────────────┐
                    │ Historical F1 Data │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Data Validation &   │
                    │ Preprocessing       │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Feature Engineering │
                    └──────────┬──────────┘
                               │
                 ┌─────────────┴─────────────┐
                 ▼                           ▼
       ┌──────────────────┐        ┌──────────────────┐
       │ Predictive Models│        │ Historical       │
       │                  │        │ Analysis         │
       └────────┬─────────┘        └──────────────────┘
                │
                ▼
       ┌──────────────────┐
       │ Race Simulator   │
       └────────┬─────────┘
                │
                ▼
       ┌──────────────────┐
       │ Strategy Engine  │
       └────────┬─────────┘
                │
                ▼
       ┌──────────────────┐
       │ Monte Carlo      │
       │ Evaluation       │
       └────────┬─────────┘
                │
                ▼
       ┌──────────────────┐
       │ Optimization     │
       └────────┬─────────┘
                │
                ▼
       ┌──────────────────┐
       │ Recommendation & │
       │ Explanation      │
       └──────────────────┘
```

---

# 5. Strategy Representation

Strategies will be represented explicitly rather than as opaque model outputs.

For example:

```text
Medium → Hard
Pit: Lap 18
```

or:

```text
Medium → Hard → Soft
Pit: Lap 18, Lap 45
```

A strategy representation will ultimately capture:

* starting compound
* pit-stop laps
* replacement compounds
* stint lengths
* number of stops
* relevant race constraints

Candidate strategies will be generated automatically subject to configurable rules and race conditions.

---

# 6. Race Simulation

The simulator is a central component of F1-RSAI.

It is intended to model race progression at the lap level while accounting for factors such as:

* lap-time behavior
* tyre degradation
* tyre age
* pit stops
* pit-lane time loss
* fuel/load effects
* track evolution
* Safety Car
* VSC
* weather
* traffic
* competitor behavior
* stochastic events

The simulator will support reproducibility through explicit random seeds.

Example:

```python
simulate_race(seed=42)
```

The project will distinguish between:

### Deterministic simulation

Given the same inputs, the same result is produced.

### Probabilistic simulation

Uncertain quantities are sampled from defined distributions or predictive models.

This distinction is important when evaluating strategy robustness.

---

# 7. Monte Carlo Strategy Evaluation

A candidate strategy should not be judged from a single simulated race.

Instead, F1-RSAI will evaluate strategies over many simulated race scenarios.

For example:

```text
Strategy A
    ├── Simulation 1
    ├── Simulation 2
    ├── ...
    └── Simulation 10,000
```

Potential outputs include:

* mean finishing position
* median finishing position
* P10 / P50 / P90 outcomes
* win probability
* podium probability
* top-5 probability
* points probability
* expected race time
* outcome variance
* downside risk

This allows the system to distinguish between:

> **highest expected performance**

and

> **most robust performance.**

---

# 8. Optimization

F1-RSAI will begin with transparent optimization approaches before introducing more complex methods.

Potential approaches include:

1. Exhaustive strategy enumeration
2. Grid search
3. Dynamic programming
4. Bayesian optimization
5. Genetic / evolutionary optimization
6. Reinforcement learning

The initial priority is **not maximum algorithmic complexity**.

The priority is establishing whether increasingly sophisticated approaches produce measurable improvements.

Reinforcement learning will therefore be considered only after a sufficiently reliable simulator exists.

---

# 9. Machine Learning

Potential predictive models include:

### Baselines

* historical averages
* linear regression
* simple statistical models

### Classical ML

* Elastic Net
* Random Forest
* Gradient Boosting
* XGBoost / LightGBM

### Deep learning

Where justified by data and experiments:

* MLP
* LSTM
* Temporal CNN
* Transformer-based temporal models

Models will be evaluated using appropriate metrics such as:

* MAE
* RMSE
* R² where meaningful
* calibration
* generalization performance
* inference cost

Complexity will only be justified when supported by measurable improvement.

---

# 10. Data

Potential public data sources include:

* FastF1
* Ergast-compatible historical datasets where appropriate
* FIA/F1 public information
* publicly documented weather datasets
* circuit metadata
* other datasets whose provenance and licensing can be established

Kaggle datasets may be used only when their provenance, schema, and limitations are understood.

No dataset will be treated as ground truth merely because it is convenient.

Every dataset should eventually document:

```text
Source
Retrieval date
License
Schema
Coverage
Known limitations
Preprocessing
Transformations
```

---

# 11. Data Engineering

The intended data flow is:

```text
Raw
  ↓
Validation
  ↓
Cleaning
  ↓
Normalization
  ↓
Feature Engineering
  ↓
Processed Dataset / Feature Store
  ↓
Model Training
```

A major engineering requirement is preventing information leakage.

For example, a strategy decision made at **Lap 20** must not accidentally use:

* future lap times
* future pit stops
* final finishing position
* future degradation
* future weather

unless that information is explicitly represented as a forecast.

The project will distinguish between:

**Observed information** and **Forecasted information.**

---

# 12. Evaluation

Random train/test splitting is insufficient for many of the project's prediction tasks.

Evaluation will consider:

### Temporal generalization

Train on earlier races and evaluate on later races.

### Track-level generalization

Evaluate on circuits not represented in training where feasible.

### Driver-level generalization

Evaluate how well models generalize across drivers.

### Season-level generalization

Evaluate across seasons with changes in regulations, tyres, and competitive conditions.

The simulator and strategy engine will also be evaluated against historical race behavior where appropriate.

---

# 13. Experiments

Experiments will be recorded systematically.

Each experiment should capture:

```text
Experiment ID
Hypothesis
Dataset
Training period
Validation period
Test period
Model
Features
Hyperparameters
Metrics
Result
Conclusion
Failure modes
```

The purpose is to ensure that project decisions are based on evidence rather than assumptions.

---

# 14. Explainability

F1-RSAI should not merely output:

> "Pit on Lap 22."

A strategy recommendation should eventually provide information such as:

```text
Recommended strategy:
Medium → Hard

Pit window:
Lap 21–23

Expected outcome:
P50 finish: P4

Win probability:
...

Podium probability:
...

Primary factors:
- tyre degradation
- pit-lane loss
- traffic
- competitor strategy

Key risk:
High sensitivity to an early Safety Car

Alternative:
Stay out 3 additional laps
```

Explanations must correspond to actual model or simulation factors and must not be fabricated after the recommendation.

---

# 15. Real-Time Decision Support

The eventual system will represent race state using information conceptually similar to:

```text
RaceState
├── timestamp
├── lap
├── position
├── tyre
├── tyre_age
├── gap
├── weather
├── track_conditions
├── competitors
├── fuel/load
└── race_control_state
```

The system may eventually produce:

```text
Action
Tyre recommendation
Pit window
Expected outcome
Confidence
Alternative strategies
Risk
Explanation
```

Real-time functionality will only be claimed once an actual data pipeline capable of supporting it exists.

---

# 16. Technology Stack

The initial technology direction is:

| Area                | Technology                                |
| ------------------- | ----------------------------------------- |
| Language            | Python                                    |
| Data                | pandas, NumPy, Polars                     |
| Visualization       | Matplotlib, Plotly                        |
| ML                  | scikit-learn, XGBoost / LightGBM          |
| Deep Learning       | PyTorch                                   |
| API                 | FastAPI                                   |
| Database            | PostgreSQL                                |
| Experiment Tracking | MLflow or lightweight experiment registry |
| Testing             | pytest                                    |
| Code Quality        | Ruff, Black, mypy where useful            |
| Containerization    | Docker                                    |
| Frontend            | React / Next.js when justified            |

Technology choices may change if experiments demonstrate a better alternative.

---

# 17. Repository Structure

The architecture will evolve incrementally, but the intended direction is:

```text
f1-rsai/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── configs/
│
├── notebooks/
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── simulation/
│   ├── optimization/
│   ├── strategy/
│   ├── evaluation/
│   └── visualization/
│
├── experiments/
│
├── tests/
│
├── scripts/
│
├── api/
│
├── frontend/
│
├── models/
│
├── docs/
│
├── README.md
├── pyproject.toml
├── .gitignore
└── LICENSE
```

Directories will be introduced when they become necessary rather than created solely for appearance.

---

# 18. Development Roadmap

## Phase 0 — Formal Specification

* Problem definition
* Goals and non-goals
* Requirements
* Architecture
* Evaluation methodology
* Risks and limitations
* Repository initialization

**Status: In progress**

---

## Phase 1 — Data Foundation

* Audit historical data sources
* Establish provenance
* Determine available variables
* Assess coverage and quality
* Identify missing variables
* Define canonical schemas
* Build ingestion pipeline
* Build validation pipeline

**Status: Next**

---

## Phase 2 — Baseline Analytics

* Lap-time analysis
* Tyre analysis
* Stint analysis
* Pit-stop analysis
* Safety Car analysis
* Driver/circuit analysis
* Strategy outcome analysis

---

## Phase 3 — Predictive Modeling

* Baseline lap-time models
* Tyre degradation models
* Feature engineering
* Temporal validation
* Error analysis
* Uncertainty estimation

---

## Phase 4 — Race Simulator

* Race-state representation
* Lap progression
* Tyre evolution
* Pit stops
* Fuel/load
* Track evolution
* Race control
* Weather
* Traffic
* Competitor behavior
* Stochastic events

---

## Phase 5 — Strategy Engine

* Strategy representation
* Constraint system
* Valid strategy generation
* Strategy enumeration
* Historical strategy comparison

---

## Phase 6 — Monte Carlo Simulation

* Probabilistic race simulation
* Multi-run evaluation
* Outcome distributions
* Confidence intervals
* Robustness analysis

---

## Phase 7 — Optimization

* Objective functions
* Risk-adjusted objectives
* Search algorithms
* Strategy optimization
* Sensitivity analysis

---

## Phase 8 — ML Enhancement

* Advanced predictive models
* Feature selection
* Model comparison
* Calibration
* Generalization experiments

---

## Phase 9 — Advanced AI

Potentially:

* Bayesian optimization
* Evolutionary optimization
* Reinforcement learning
* Adaptive strategy policies

Only where justified by experimental evidence.

---

## Phase 10 — Real-Time Decision Support

* Race-state updates
* Incremental inference
* Dynamic strategy recommendations
* What-if analysis
* Recommendation confidence
* Alternative strategies
* Decision explanations

---

## Phase 11 — Production Engineering

* API
* Database
* Experiment/model registry
* Monitoring
* Testing infrastructure
* Containerization
* Performance optimization
* Optional frontend

---

# 19. Reproducibility

Reproducibility is a core project requirement.

Experiments should specify:

* dataset version
* code version
* configuration
* random seeds
* model parameters
* evaluation period
* environment/dependencies

Simulation randomness should be controllable through explicit seeds.

Example:

```python
simulate_race(seed=42)
```

Results should be reproducible whenever deterministic execution is expected.

---

# 20. Testing Strategy

Testing will cover multiple levels.

### Unit tests

Examples:

* tyre degradation calculations
* lap-time calculations
* pit-stop transitions
* fuel/load effects
* race-state transitions
* strategy validity

### Integration tests

Examples:

* data → features
* features → model
* model → simulator
* simulator → strategy evaluation
* strategy engine → optimizer

### Statistical validation

Where appropriate:

* bootstrap confidence intervals
* distribution comparisons
* statistical significance testing
* calibration analysis

### Regression testing

Simulator behavior should be protected against unintended changes as the system evolves.

---

# 21. Performance

Performance optimization will follow measurement rather than assumption.

Potential techniques include:

* vectorization
* efficient data loading
* caching
* batch inference
* parallel simulation

More advanced infrastructure such as:

* multiprocessing
* Ray
* Dask
* GPU computation
* distributed execution

will only be introduced when profiling demonstrates a meaningful need.

---

# 22. Limitations

F1-RSAI will necessarily simplify aspects of real Formula 1 racing.

Public data cannot fully reproduce:

* proprietary team models
* complete tyre-state information
* detailed vehicle dynamics
* aerodynamic behavior
* exact fuel loads
* complete traffic models
* driver decision-making
* confidential weather forecasts
* team radio and internal information
* reliability probabilities
* race-control decision processes
* complete competitor strategy models

Therefore:

> **F1-RSAI is a research and engineering simulation inspired by publicly available Formula 1 data, not a reproduction of an actual Formula 1 team's strategy system.**

Results should be interpreted within these limitations.

---

# 23. Research Philosophy

F1-RSAI follows several principles:

### Correctness over complexity

A simpler model that performs reliably is preferable to a sophisticated model that cannot be justified.

### Evidence over assumptions

Architectural and modeling decisions should be supported by experiments, measurements, or established reasoning.

### No unnecessary AI

Machine learning and deep learning will only be used where they provide value beyond appropriate statistical or algorithmic baselines.

### No data leakage

Predictions must use only information available at the relevant decision point.

### Reproducibility

Experiments should be repeatable and traceable.

### Explicit uncertainty

The system should communicate uncertainty rather than presenting probabilistic outcomes as facts.

### Honest claims

The project will clearly distinguish:

```text
Fact
Assumption
Hypothesis
Experimental Result
Limitation
```

---

# 24. Current State

At repository initialization:

```text
Project        F1-RSAI
Domain         Formula 1 race strategy
Type           AI + Simulation + Optimization
Status         Phase 0
Implementation Not started
Primary focus  Data foundation
```

The next major objective is **not model training**.

It is determining exactly what historical data is available, what variables it contains, how reliable those variables are, what gaps exist, and how the different sources can be combined into a canonical dataset.

Only after that audit will the ingestion architecture be finalized.

---

# 25. Disclaimer

F1-RSAI is an independent research and engineering project.

It is not affiliated with, endorsed by, or representative of Formula 1, the FIA, or any Formula 1 team.

All strategy results are experimental outputs generated from publicly available data and modeled assumptions.

---

## License

This project is released under the MIT License.

See [`LICENSE`](LICENSE) for details.
