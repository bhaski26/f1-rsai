\# Phase 4 — Advanced Predictive Modeling



\## Overview



Phase 4 extends F1-RSAI from baseline race pace

prediction into a multi-race advanced predictive

modeling architecture.



The implementation includes historical acquisition,

canonical race data, chronological feature generation,

advanced regression models, hyperparameter optimization,

uncertainty estimation, independent evaluation,

diagnostics and persistent experiment artifacts.



\## Historical acquisition



The intended historical acquisition inventory contains

46 races across the 2023 and 2024 Formula 1 seasons.



Implemented acquisition infrastructure includes:



\- Batch planning and execution.

\- Provider scheduling and retry handling.

\- Persistent execution checkpoints.

\- Interrupted execution recovery.

\- Publication identity and snapshot provenance.

\- Atomic acquisition manifest persistence.

\- Offline snapshot replay.



The complete historical acquisition remains blocked

by external Formula 1 account authentication availability.



One verified historical snapshot is currently available:

the 2024 Japanese Grand Prix.



Historical acquisition must be resumed when provider

authentication becomes available.



Resume command:



&#x20;   python -u experiments/acquire\_fastf1\_history.py --execute



\## Canonical race data



Canonical schema version: 3.



The canonical race representation includes:



\- Session metadata.

\- Driver identities.

\- Lap timing.

\- Tyre compounds and stints.

\- Pit stop records.

\- Weather observations.

\- Race control events.

\- Race results.

\- Source provenance.



Race result time semantics distinguish winner elapsed

time, same-lap finishing gaps and original numeric

provider result times.



Numeric times associated with lapped drivers are

preserved without interpreting them as gaps to the winner.



Previous canonical schema artifacts are immutable and

must not be silently reinterpreted as schema version 3.



Corrected datasets are regenerated from verified raw

snapshots.



\## Verified historical dataset



Race: 2024 Japanese Grand Prix.



Season: 2024.



Round: 4.



Drivers: 20.



Laps: 907.



Clean supervised next-lap training rows: 723.



Raw snapshot manifest SHA-256:



&#x20;   b593d2f159450f21c38324b1fca7256910ccdbb53fe83e12c4f35bd3626eb9de



Canonical schema version 3 fingerprint:



&#x20;   00f463636a1722e1864ae081282994be6403115e4812f377f7a2f7ed1af4a31b



Canonical multi-race dataset fingerprint:



&#x20;   3197740bc086703683c580a4dfae23facd7c34a1e0ec989638202e9058b548de



\## Feature engineering



The advanced race context feature contract contains

45 predictors.



Features include:



\- Current and previous lap timing.

\- Trailing lap-time statistics.

\- Personal best timing.

\- Position changes.

\- Tyre compound and observed tyre age.

\- Stint context.

\- Pit history.

\- Track status.

\- Weather context.

\- Session elapsed time.

\- Scheduled race progress when available.



Training targets represent the next eligible lap time.



Feature construction uses chronological observations

and exact consecutive lap identities.



Missing predictor values are handled by preprocessing

fitted exclusively on training data.



Historical provider observations do not establish

that every field was available at the same instant

during a live race.



\## Model families



Implemented model families:



\- Last-lap baseline.

\- Rolling-median baseline.

\- Ridge regression.

\- Random forest regression.

\- Extra trees regression.

\- Histogram gradient boosting regression.



The modeling pipeline supports race-balanced sample

weights, deterministic model configurations and

training-only preprocessing.



\## Evaluation protocol



The evaluation architecture separates:



1\. Training races.

2\. Validation races.

3\. Independent calibration races.

4\. Final test races.



Partitions are chronological and race-disjoint.



Hyperparameter optimization uses expanding-window

cross-validation within the training inventory.



Champion selection uses validation macro MAE.



Final test results are not used to select the champion.



\## Predictive uncertainty



Implemented uncertainty methods:



\- Row-level absolute residual calibration.

\- Race-maximum residual calibration.



The calibration partition is independent of final

test evaluation.



Prediction interval evaluation includes empirical

coverage, interval width, interval score and

race-level coverage summaries.



Nominal coverage is not a guarantee of future

historical or live-race coverage.



Within-race dependence and distribution shift remain

important statistical limitations.



\## Diagnostics and acceptance



Implemented diagnostics include:



\- Residual distributions.

\- Prediction bias.

\- Race-level error stability.

\- Season-level evaluation.

\- Baseline comparisons.

\- Within-race permutation feature importance.

\- Configurable model acceptance criteria.



Permutation importance is not a causal explanation.



Synthetic experiments validate implementation behavior

but cannot establish real historical predictive

performance.



\## Artifact persistence



Experiment artifacts include:



\- Content-addressed experiment reports.

\- Champion model serialization.

\- Model configuration and training provenance.

\- Runtime dependency versions.

\- File size and SHA-256 integrity metadata.

\- Persisted prediction interval parameters.



Model deserialization requires explicit trust and a

pinned artifact manifest fingerprint.



Artifact integrity does not establish artifact

authenticity or deployment authorization.



\## Historical experiment protection



The supported historical experiment entry point

verifies acquisition and canonical collection

provenance before feature generation and evaluation.



Persistent test registration prevents reuse of an

identical registered final test partition.



Historical race reservations additionally prevent

overlapping final test race inventories within the

same registry.



Failed and interrupted reservations are retained

conservatively.



These controls do not prevent direct low-level

evaluation calls or deliberate replacement of the

registry.



\## Verified engineering results



Verification date: 2026-12-22.



Full repository regression:



\- Passed: 4542.

\- Skipped: 10.

\- Failed: 0.

\- Duration: 258.95 seconds.



Targeted advanced pipeline regression:



\- Passed: 706.

\- Failed: 0.



Focused semantic and provenance regression:



\- Passed: 88.

\- Failed: 0.



Canonical schema version 3 regeneration:



\- Passed: 18 of 18 checks.



Static quality gates:



\- Ruff: passed.

\- Black: passed.

\- Mypy: passed.

\- Git diff integrity: passed.



\## Remaining historical validation



The following work requires the complete historical

acquisition inventory:



\- Real multi-race model training.

\- Real cross-season predictive evaluation.

\- Historical uncertainty calibration assessment.

\- Historical baseline improvement measurement.

\- Empirical model acceptance assessment.



The historical provenance wrapper currently returns

its provenance payload separately from the persisted

experiment artifact.



No real multi-race predictive performance claim is

made.



No model is authorized for production deployment.



\## Next development phase



Phase 5 introduces tyre degradation modeling.



The advanced pace modeling architecture provides

the data contracts, feature infrastructure and

evaluation foundation for that phase.

## Final offline integration verification

- Historical pipeline integration: 21/21.
- Canonical collection integration: 20/20.
- Race-context feature engineering: 16/16.
- Chronological splitting: 16/16.
- Advanced pace models: 17/17.
- Hyperparameter optimization: 23/23.
- Predictive uncertainty: 18/18.
- Cross-race and cross-season evaluation: 26/26.
- Model diagnostics: 24/24.
- Artifact persistence: 22/22.
- Total offline verification: 203/203.
- Ruff: passed.
- Black: 282 files verified.
- Mypy: 124 source files verified.
- Full repository regression: 4542 passed, 10 skipped.

Historical predictive performance remains unverified.
Production deployment is not authorized.
