\# Phase 5 — Tyre Degradation Intelligence



\## 1. Objective



Phase 5 extends F1-RSAI with tyre degradation modeling,

competitive tyre-life estimation, uncertainty calibration,

hierarchical inference, and tyre-aware pace prediction.



The subsystem provides the mathematical and predictive

foundation required by Phase 6 pit-stop optimization

and subsequent race simulation.



\## 2. Implementation Scope



The implemented subsystem includes:



\- Linear tyre degradation modeling.

\- Quadratic tyre degradation modeling.

\- Exponential tyre degradation modeling.

\- Piecewise tyre degradation modeling.

\- Historical tyre-stint extraction.

\- Leakage-controlled tyre feature engineering.

\- Fuel and track-evolution context adjustment.

\- Robust constrained model fitting.

\- Compound-specific degradation models.

\- Explicit pooled-model fallback.

\- Driver-specific hierarchical effects.

\- Circuit-specific hierarchical effects.

\- Observation-based tyre cliff detection.

\- Model-based tyre cliff assessment.

\- Remaining competitive tyre-life estimation.

\- Race-aware composite tyre-life forecasting.

\- Race-grouped uncertainty calibration.

\- Chronological model evaluation.

\- Content-addressed model artifacts.

\- Frozen model inference.

\- Compound pace-offset estimation.

\- Counterfactual tyre-aware pace composition.

\- Advanced pace-model integration.

\- Hierarchical tyre-aware pace integration.

\- Conservative uncertainty propagation.

\- Calibration prediction binding.

\- Provenance compatibility guards.

\- Consolidated offline verification.



\## 3. Architecture



The tyre intelligence subsystem is implemented under:



&#x20;   src/f1\_rsai/modeling/



The processing architecture is:



&#x20;   Canonical race data

&#x20;       |

&#x20;       v

&#x20;   Tyre-stint extraction

&#x20;       |

&#x20;       v

&#x20;   Tyre feature engineering

&#x20;       |

&#x20;       v

&#x20;   Race-context adjustment

&#x20;       |

&#x20;       v

&#x20;   Robust degradation fitting

&#x20;       |

&#x20;       +--> Compound-specific models

&#x20;       |

&#x20;       +--> Driver and circuit hierarchy

&#x20;       |

&#x20;       v

&#x20;   Chronological evaluation

&#x20;       |

&#x20;       v

&#x20;   Frozen model artifacts

&#x20;       |

&#x20;       +--> Calibration artifacts

&#x20;       |

&#x20;       v

&#x20;   Tyre inference

&#x20;       |

&#x20;       +--> Cliff detection

&#x20;       |

&#x20;       +--> Competitive tyre-life forecasting

&#x20;       |

&#x20;       +--> Tyre-aware pace prediction

&#x20;       |

&#x20;       v

&#x20;   Pit-stop optimization interface



Historical evaluation, calibration, and deployment

authorization remain separate evidence gates.



\## 4. Mathematical Models



Let a represent absolute tyre age in laps.



\### 4.1 Linear



&#x20;   D(a) = k \* a



where k is a nonnegative degradation coefficient.



\### 4.2 Quadratic



&#x20;   D(a) = k1 \* a + k2 \* a^2



where k1 and k2 are nonnegative coefficients.



\### 4.3 Exponential



&#x20;   D(a) = s \* (exp(g \* a) - 1)



where s is a nonnegative scale and g is a nonnegative

growth coefficient.



\### 4.4 Piecewise



&#x20;   D(a) = k \* a + c \* max(0, a - b)



where b is the breakpoint and c represents the

additional degradation rate after the breakpoint.



\### 4.5 Reference-relative degradation



&#x20;   Delta\_D(a, r) = D(a) - D(r)



where r is the reference tyre age.



Reference-relative degradation prevents an arbitrary

absolute curve origin from being interpreted as a

directly observed lap-time penalty.



\## 5. Historical Data Processing



The available historical verification dataset is the

2024 Japanese Grand Prix.



Verified extraction inventory:



| Metric | Value |

| --- | ---: |

| Source laps | 907 |

| Source stints | 74 |

| Retained stints | 48 |

| Excluded stints | 26 |

| Eligible observations | 747 |

| Excluded observations | 160 |

| Consecutive training pairs | 678 |

| Hard-compound stints | 27 |

| Medium-compound stints | 17 |

| Soft-compound stints | 4 |



The extraction process preserves source identity,

exclusion reasons, observation timing, and provenance.



Feature generation respects prediction cutoffs and

does not use retrospective terminal-stint information.



\## 6. Race-Context Adjustment



Observed pace changes contain effects beyond tyre wear.



The context-adjustment layer separates configured

fuel and track-evolution contributions from observed

lap-time changes.



Default fuel assumptions:



\- Fuel consumption: 1.8 kg per lap.

\- Fuel sensitivity: 0.035 seconds per kg.

\- Fuel-related pace change: -0.063 seconds per lap.



These coefficients are assumptions, not independently

calibrated historical estimates.



Track-evolution adjustment is configurable and disabled

by default.



Weather and traffic adjustment are not established by

the current historical tyre-context evidence.



\## 7. Robust Historical Fitting



The fitting pipeline excludes unsuitable reference

observations and abnormal reference stints.



Verified exploratory fitting inventory:



| Metric | Value |

| --- | ---: |

| Source observations | 747 |

| Retained fitting observations | 570 |

| Excluded observations | 177 |

| Retained fitting stints | 40 |

| Historical races | 1 |



Robust linear degradation rate:



&#x20;   0.11772266781915036 seconds per lap



Exploratory training metrics:



&#x20;   MAE: approximately 0.770857 seconds

&#x20;   RMSE: approximately 0.979286 seconds



These are training metrics, not out-of-sample

predictive performance estimates.



\## 8. Compound-Specific Modeling



Dry-compound models support:



\- HARD

\- MEDIUM

\- SOFT



Compound-specific fitting requires sufficient evidence.



When evidence is insufficient, the subsystem can use

an explicitly identified pooled-model fallback.



Historical exploratory linear rates:



| Compound | Rate (seconds/lap) | Status |

| --- | ---: | --- |

| HARD | 0.112606 | Compound-specific |

| MEDIUM | 0.125861 | Compound-specific |

| SOFT | 0.117723 | Pooled fallback |



Wet and intermediate compounds are outside the

validated dry-compound modeling scope.



\## 9. Hierarchical Modeling



The hierarchical subsystem supports driver and circuit

adjustments to compound degradation behavior.



Effects are regularized and subject to minimum evidence

requirements.



Unsupported and unknown groups use explicit fallback

behavior rather than fabricated adjustments.



The current historical dataset contains insufficient

multi-race evidence for supported driver and circuit

effects.



Historical circuit identity remains unresolved:



&#x20;   unresolved\_race:2024:4



Synthetic verification demonstrates hierarchical

model behavior across all four degradation families.



\## 10. Tyre Cliff Detection



Two complementary approaches are implemented:



1\. Observation-based detection using historical

&#x20;  degradation behavior available at the cutoff.

2\. Model-based assessment of fitted nonlinear

&#x20;  degradation and breakpoint evidence.



Historical verification evaluated all 747 observation

cutoffs.



Results:



\- Exploratory observation-based cliff signals: 1.

\- Supported fitted historical model cliffs: 0.



Synthetic sustained-cliff scenarios are verified.



A detected competitive degradation cliff does not

establish physical tyre failure.



\## 11. Competitive Tyre Life



Competitive tyre life is conditional on:



\- Current tyre age.

\- Reference tyre age.

\- Compound.

\- Driver and circuit context.

\- Additional degradation threshold.

\- Total degradation threshold.

\- Marginal degradation threshold.

\- Remaining race distance.

\- Supported model domain.

\- Configured maximum forecast horizon.



Forecasts distinguish threshold crossings from

censored results.



A censored result must not be interpreted as an

exact tyre-life prediction.



The composite intelligence layer supports nominal,

conservative, and optimistic life scenarios.



These scenarios represent competitive performance,

not physical tyre durability or safety certification.



\## 12. Uncertainty Calibration



The uncertainty subsystem uses race-grouped conformal

calibration with finite-sample evidence requirements.



It supports:



\- Independent calibration partitions.

\- Compound-specific calibration.

\- Explicit pooled calibration fallback.

\- Unavailable uncertainty when evidence is inadequate.

\- Frozen calibration artifacts.

\- Calibration provenance validation.

\- Prediction-binding checks.

\- Conservative degradation-difference sensitivity.



Unavailable uncertainty is distinct from zero

uncertainty.



Synthetic calibration verifies the mathematical

implementation.



Independent historical calibration is not established.



\## 13. Chronological Evaluation



Historical evaluation separates:



&#x20;   Training

&#x20;       |

&#x20;   Validation

&#x20;       |

&#x20;   Calibration

&#x20;       |

&#x20;   Testing



Model selection must use validation evidence.



Calibration must use the frozen selected model.



Testing must use the frozen calibrated model.



The default historical evaluation configuration

requires at least 21 independent races.



Available historical races: 1.



Consequently, historical predictive acceptance is

correctly rejected.



Synthetic chronological evaluation verifies partition

isolation, model selection, calibration, and testing.



\## 14. Artifact Persistence



Model and calibration artifacts preserve:



\- Model configuration.

\- Training provenance.

\- Model parameters.

\- Supported prediction domains.

\- Evidence classification.

\- Content fingerprints.

\- Deployment restrictions.



Content-addressed persistence supports deterministic

artifact identity and corruption detection.



Frozen inference does not require model retraining.



Historical exploratory tyre artifacts are stored under:



&#x20;   data/processed/tyre\_models/



Generated datasets and model artifacts are excluded

from normal source-control tracking.



\## 15. Tyre-Aware Pace Integration



The tyre-aware pace subsystem composes a baseline

prediction with counterfactual tyre and context changes.



For a tyre-inclusive baseline:



&#x20;   Scenario pace =

&#x20;       Baseline pace

&#x20;       + Scenario degradation

&#x20;       - Baseline degradation

&#x20;       + Compound offset difference

&#x20;       + Fuel change

&#x20;       + Track change



Differential degradation prevents double-counting

the tyre effect already represented by the baseline.



Cross-compound comparisons require supported compound

offset evidence.



Unsupported ages, incompatible provenance, and

unsupported compound comparisons are rejected.



Advanced pace integration derives the baseline tyre

state from the race-context feature boundary.



The next-lap baseline assumes continuation of the

current tyre stint.



This assumption does not establish that the underlying

pace predictor is causally conditioned on a no-pit

decision.



\## 16. Hierarchical Pace Integration



The advanced hierarchical integration combines:



\- Phase 4 advanced pace prediction.

\- Frozen hierarchical tyre inference.

\- Driver and circuit context.

\- Compound offset evidence.

\- Optional calibrated tyre inference.

\- Conservative uncertainty propagation.



Calibrated inference provenance is retained separately

from nominal inference provenance.



The result validates the relationship between the

nominal predictions, calibrated predictions, calibration

artifact, and propagated uncertainty.



This prevents nominal inference fingerprints from

being incorrectly substituted for calibrated inference

fingerprints.



\## 17. Uncertainty Propagation



For baseline and scenario degradation radii:



&#x20;   Conservative radius =

&#x20;       Baseline radius + Scenario radius



The propagated radius represents conservative

degradation-difference sensitivity.



It does not establish:



\- Joint predictive coverage.

\- Full scenario pace coverage.

\- Compound-offset uncertainty coverage.

\- Fuel or track-adjustment uncertainty coverage.

\- Physical tyre-life coverage.



The subsystem preserves these evidence limitations

rather than assigning unsupported confidence claims.



\## 18. Verification



Run from the repository root using the project

virtual environment.



&#x20;   ruff check .

&#x20;   black --check .

&#x20;   mypy src

&#x20;   git diff --check

&#x20;   python -u experiments/verify\_phase5.py

&#x20;   python -m pytest tests/modeling -q --tb=short

&#x20;   python -m pytest -q --tb=short



Latest integration verification:



| Check | Result |

| --- | --- |

| Ruff | Passed |

| Black | 386 files compliant |

| Mypy | 174 source files passed |

| Focused integration tests | 170 passed |

| Consolidated offline verifiers | 18/18 passed |

| Modeling regression tests | 1748 passed |

| Git diff check | Passed |



The final repository-wide regression run must be

completed before the Phase 5 source-control checkpoint.



\## 19. Evidence and Acceptance Boundaries



The following evidence categories must remain distinct:



\- Mathematical verification.

\- Synthetic model recovery.

\- Synthetic integration verification.

\- Single-race exploratory historical fitting.

\- Independent historical predictive acceptance.

\- Production deployment authorization.



Passing synthetic tests does not establish historical

predictive accuracy.



Passing historical training checks does not establish

out-of-sample performance.



Passing offline engineering verification does not

authorize production deployment.



\## 20. Outstanding Acceptance Requirements



The historical acquisition dependency remains unresolved

because provider account access is temporarily unavailable.



When access is restored, resume acquisition using:



&#x20;   python -u experiments/acquire\_fastf1\_history.py --execute



Subsequent acceptance work must establish:



\- Sufficient independent historical races.

\- Reliable circuit identity resolution.

\- Historical compound-offset evaluation.

\- Independent chronological model evaluation.

\- Independent historical uncertainty calibration.

\- Driver and circuit effect eligibility.

\- Empirical context-adjustment calibration.

\- End-to-end predictive performance.

\- Appropriate deployment acceptance criteria.



Engineering tests and synthetic evidence must not be

substituted for these acceptance requirements.



\## 21. Phase 6 Integration Boundary



Phase 6 pit-stop optimization will consume tyre

intelligence through validated inference contracts.



The optimization layer must account for:



\- Remaining race distance.

\- Current compound and tyre age.

\- Available tyre compounds.

\- Competitive tyre-life estimates.

\- Counterfactual lap-time predictions.

\- Pit-lane time loss.

\- Compound-change constraints.

\- Unsupported prediction domains.

\- Explicit uncertainty availability.

\- Evidence and deployment restrictions.



Phase 5 supplies predictive inputs.



Phase 6 will evaluate strategy decisions using those

inputs without treating exploratory predictions as

guaranteed race outcomes.



\## 22. Status



Offline subsystem verification: PASSED.



Focused integration verification: PASSED.



Modeling regression verification: PASSED.



Final repository-wide regression: PASSED.



Independent historical predictive acceptance:

NOT ESTABLISHED.



Production deployment authorization: NOT ESTABLISHED.



Source-control checkpoint: PENDING.



\## Final Engineering Acceptance



Acceptance date: 2026-12-22



\### Verification Results



| Quality Gate | Result |

|---|---|

| Ruff | Passed |

| Black | 387 files compliant |

| Mypy | 174 source files passed |

| Dependency integrity | Passed |

| Focused engineering acceptance | 179 passed |

| Consolidated offline verification | 18 of 18 passed |

| Full repository regression | 5896 passed |

| Skipped tests | 10 |

| Failed tests | 0 |

| Test errors | 0 |

| Git diff validation | Passed |



Full regression duration: 292.69 seconds.

Consolidated verification duration: 32.25 seconds.



\### Integration Acceptance



The persisted Phase 4 advanced pace predictor was successfully

integrated with the Phase 5 hierarchical tyre inference engine.



Verified integration behavior includes:



\- Identity scenario preservation.

\- Older-tyre counterfactual prediction.

\- Calibrated degradation sensitivity.

\- Deterministic pace composition.

\- Persistent model manifest provenance.

\- Dedicated hierarchical prediction-domain exceptions.

\- Explicit rejection of unsupported inference scenarios.



\### Historical Evidence Inventory



\- Historical race: 2024 Japanese Grand Prix.

\- Available historical races: 1.

\- Source laps: 907.

\- Eligible tyre observations: 747.

\- Retained tyre stints: 48.

\- Consecutive training pairs: 678.

\- Robust fitting observations: 570.

\- Robust fitting stints: 40.

\- Minimum independent chronological evaluation races: 21.



\### Evidence Restrictions



Engineering acceptance does not constitute historical predictive

acceptance or production deployment authorization.



The following limitations remain applicable:



\- Independent multi-race historical validation is unavailable.

\- Independent historical uncertainty calibration is unavailable.

\- Fuel adjustment coefficients remain assumed.

\- Weather and traffic adjustment remain unavailable.

\- Historical driver and circuit effects lack sufficient evidence.

\- Compound offset evidence remains synthetic.

\- Counterfactual pace estimates are not established causal effects.

\- Combined pace sensitivity is not a calibrated joint prediction interval.

\- Competitive tyre life is conditional on configured thresholds.

\- Physical tyre failure prediction is not established.



The historical data acquisition dependency remains associated with

the previously deferred Phase 4 historical acquisition process.



Resume historical acquisition when provider access becomes available:



&#x20;   python -u experiments/acquire\_fastf1\_history.py --execute



After acquisition, rerun chronological evaluation, independent

calibration, historical compound offset assessment and predictive

acceptance before considering deployment authorization.



\### Phase 6 Handoff



Phase 5 provides the verified engineering foundation for:



\- Tyre degradation forecasting.

\- Compound-dependent pace estimation.

\- Driver and circuit adjustments.

\- Remaining competitive tyre life.

\- Tyre cliff assessment.

\- Uncertainty-aware scenario evaluation.

\- Counterfactual lap-time composition.

\- Persistent model and calibration provenance.



Phase 6 will consume these capabilities for pit-stop strategy

optimization while preserving evidence restrictions and explicit

deployment authorization boundaries.



\### Final Status



Engineering regression: PASSED.

Offline verification: PASSED.

Historical predictive acceptance: NOT ESTABLISHED.

Production deployment authorization: NOT GRANTED.
