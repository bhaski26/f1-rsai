\# Phase 8 - Real-Time Telemetry and Strategy Intelligence



\## Overview



Phase 8 connects the existing F1-RSAI historical data, hierarchical

tyre degradation models, race simulation and probabilistic strategy

evaluation components through an availability-aware telemetry

architecture.



The implementation supports deterministic historical replay,

provider-neutral telemetry ingestion, durable observation storage,

incremental race-state reconstruction, live feature inference and

conditional strategy evaluation.



The implementation is research-oriented. It does not authorize

production deployment or autonomous real-world race strategy decisions.



\## Milestones



| Milestone | Implementation |

|---|---|

| 8.1 | Telemetry observation contracts, chronology and ingestion |

| 8.2 | Historical replay, provider adaptation and durable archives |

| 8.3 | Incremental observed race-state reconstruction and reconciliation |

| 8.4 | Live feature extraction and hierarchical model inference |

| 8.5 | Dynamic strategy generation, conditional Monte Carlo and ranking |

| 8.6 | Cross-layer acceptance, full regression and Git publication |



\## Architecture



```text

Canonical Historical Race Data

&#x20;              |

&#x20;     Historical Replay Adapter

&#x20;              |

Provider-Neutral Telemetry Envelopes

&#x20;              |

&#x20;     Immutable Telemetry Journal

&#x20;              |

&#x20;  Content-Addressed SQLite Archive

&#x20;              |

&#x20;       Decision-Time View

&#x20;              |

&#x20;    Observed Race Reconstruction

&#x20;              |

&#x20;      Live Feature Extraction

&#x20;              |

&#x20; Hierarchical Tyre Model Inference

&#x20;              |

&#x20;    Supplied Physical Checkpoint

&#x20;              |

&#x20;   Telemetry-State Reconciliation

&#x20;              |

&#x20;    Dynamic Strategy Generation

&#x20;              |

&#x20;    Conditional Monte Carlo

&#x20;              |

&#x20;   Risk-Adjusted Strategy Ranking

&#x20;              |

&#x20;   Provenance-Bound Research Decision

```



\## 8.1 Telemetry Contracts and Ingestion



Implemented modules:



\- `data/telemetry\_contract.py`

\- `data/telemetry\_stream.py`



Telemetry envelopes provide typed observations for:



\- Driver timing and completed laps.

\- Positions, gaps and laps down.

\- Pit-lane and retirement indications.

\- Car speed, throttle, braking, gear and other measurements.

\- Tyre compound, age, stint and physical set identity.

\- Weather measurements and track surface.

\- Session, sector and driver-specific race control.



Every observation identifies its session, source, record identity,

event time, availability time and data-quality classification.



Supported source modes distinguish synthetic observations,

historical replay and received telemetry.



Event time represents when an observation occurred.



Availability time represents when the observation became accessible

to the decision system.



The journal enforces availability-order ingestion while allowing

delayed events to arrive after more recent observations.



Identical retransmissions are idempotent. Conflicting identities,

invalid source sequences and new backdated receipts are rejected.



\## 8.2 Historical Replay and Durable Archives



Implemented modules:



\- `data/telemetry\_replay.py`

\- `data/telemetry\_store.py`



Historical replay adapts existing canonical lap, tyre, weather and

race-control observations into telemetry envelopes.



Lap and tyre information becomes available only at its supported

event time plus its configured replay delay.



Final race classification, completed stint summaries and derived

pit-stop histories are excluded from the observation stream.



Replay delays are explicit research assumptions. They are not

measurements of historical official feed latency.



Missing event times and unsupported observations are recorded

through replay omission metadata.



SQLite persistence provides:



\- Content-addressed immutable archives.

\- Canonical serialization.

\- SHA-256 integrity verification.

\- Atomic archive publication.

\- Compare-and-swap session heads.

\- Append-only history validation.

\- Transactional protection for cooperating writers.

\- Archive retrieval independent of the current session head.



The archive retains historical replay provenance when supplied.



Persistence does not provide authentication of external providers

or protection against every hostile filesystem scenario.



\## 8.3 Observed Race-State Reconstruction



Implemented modules:



\- `data/telemetry\_state\_contract.py`

\- `data/telemetry\_state\_reconstruction.py`



Observed race state is reconstructed exclusively from telemetry

available at the requested decision cutoff.



Observation statuses:



| Status | Meaning |

|---|---|

| Missing | No observation exists |

| Current | Accepted evidence within its freshness policy |

| Stale | Evidence exists but exceeds its freshness limit |

| Conflict | Observations cannot be reconciled |

| Unusable | Observation quality is not accepted |

| Unknown | The provider explicitly reports an unknown state |



Timing, car and tyre observations retain packet coherence.



Weather and race-control fields maintain independent evidence

and freshness.



The reconstruction policy detects:



\- Lap progression contradictions.

\- Race-distance and field-position bounds violations.

\- Retirement reversal and progress after retirement.

\- Physical tyre-set age regression.

\- Stint number regression.

\- Observations from unrostered drivers.

\- Overlapping asynchronous position reports.



Asynchronous position collisions are reported rather than resolved

through fabricated classifications.



The immutable tracker enforces monotonically advancing decision

cutoffs and prevents new receipts from rewriting previously

published decision prefixes.



Previous snapshots remain independently reproducible.



\## 8.4 Live Feature Extraction and Inference



Implemented module:



\- `modeling/race\_live\_features.py`



Live feature snapshots combine reconstructed observations with

bounded lap-history features.



Available features include:



\- Recent reported completed-lap times.

\- Mean reported lap pace.

\- Consecutive reported lap-time change.

\- Current observed tyre compound and age.

\- Hierarchical next-lap degradation change estimates.

\- Source, quality and availability evidence.

\- Model inference fingerprints.



Repeated observations of the same completed lap do not create

additional pace samples.



Conflicting and unacceptable-quality samples are excluded.



Reported pace is descriptive. It is not automatically interpreted

as fuel-corrected, traffic-corrected or clean-air performance.



Fitted degradation inference uses the existing Phase 5

hierarchical race inference adapter.



Dry-tyre inference requires supported tyre age and compound,

current timing, a current dry surface and green race control.



Known retirement, contradictory retirement, unsupported compounds

and missing or stale critical observations prevent the relevant

inference.



Wet-tyre degradation is not presented as a historically fitted

dry-model prediction.



Feature snapshots can be independently reconstructed and verified.



\## 8.5 Dynamic Strategy Intelligence



Implemented module:



\- `modeling/race\_live\_strategy.py`



The strategy layer combines observed race features with an explicitly

supplied Phase 7 physical simulation checkpoint.



Checkpoint reconciliation verifies:



\- Session identity.

\- Circuit identity.

\- Scheduled race distance.

\- Driver roster.

\- Decision-clock alignment.

\- Completed-lap progression.

\- Retirement consistency.

\- Global race-control condition.

\- Track surface.

\- Known pit-lane closure status.

\- Mounted tyre compound and age.

\- Known physical tyre-set identity.



Insufficient or contradictory critical observations prevent

evaluation.



Unknown physical state is not manufactured from telemetry.



Fuel mass, reference pace, tyre inventory, executed stops,

incident state, crossing chronology and pending lap proposals

remain supplied simulation assumptions.



\### Candidate Generation



The existing remaining strategy is included as the baseline.



The candidate generator moves or adds the first uncommitted pit stop

within a configurable future-lap search window.



Subsequent planned stops and committed in-flight stops are preserved.



Candidates use the physical inventory supplied by the checkpoint.

Existing Phase 7 contracts validate the proposed alternatives.



Search limits bound candidate enumeration, and truncated searches

are explicitly reported.



New alternatives are withheld while the target driver is observed

in the pit lane or while the race is suspended.



This search is bounded and is not an exhaustive optimization of

all possible multi-stop strategies.



\### Conditional Monte Carlo



Candidate evaluation reuses the Phase 7 mid-race simulator.



Each trial produces a common conditional future-event schedule

for the baseline and alternative strategies.



The implementation preserves:



\- Observed race prefixes.

\- Existing lap commitments.

\- Common random numbers.

\- Deterministic trial seeds.

\- Weather conditioning.

\- Race-control and incident conditioning.

\- Physical tyre and fuel progression.

\- Terminal classification.

\- Workload bounds.



\### Strategy Ranking



The primary objective is expected finishing-position improvement.



The risk-adjusted gain is:



```text

risk\_adjusted\_gain =

&#x20;   expected\_position\_gain

&#x20;   - deterioration\_penalty \* deterioration\_probability

```



Eligibility also depends on:



\- Minimum expected position improvement.

\- Maximum deterioration probability.

\- Maximum acceptable finish-probability loss.

\- Positive risk-adjusted gain.



If no alternative satisfies the configured decision policy,

the baseline strategy is retained.



These policy parameters are research assumptions and must be

calibrated and validated before operational use.



\### Decision Integrity



A decision fingerprint binds:



\- Live feature snapshot.

\- Supplied checkpoint and assumption source.

\- Strategy policy.

\- Generated candidate identities.

\- Search truncation information.

\- Conditional Monte Carlo result.

\- Alternative rankings.



Verification reconstructs the feature state, regenerates

the candidates, verifies the Monte Carlo history and

recalculates the ranking.



Fingerprints provide reproducibility and integrity checking.

They are not digital signatures or proof of external authenticity.



\## Integration Workflow



The following example assumes that a validated telemetry journal,

race configuration, fitted race factory and compatible physical

checkpoint have already been supplied.



```python

from f1\_rsai.modeling.race\_live\_features import build\_live\_features

from f1\_rsai.modeling.race\_live\_strategy import (

&#x20;   LiveCheckpointContext,

&#x20;   evaluate\_live\_strategy,

&#x20;   verify\_live\_strategy,

)

from f1\_rsai.modeling.race\_mid\_race\_monte\_carlo import (

&#x20;   MidRaceMonteCarloSimulator,

)



view = journal.as\_of(cutoff\_ms)



inference = race\_factory.binding.adapter()



features = build\_live\_features(

&#x20;   view,

&#x20;   race\_configuration,

&#x20;   race\_factory.circuit\_id,

&#x20;   inference=inference,

)



context = LiveCheckpointContext(

&#x20;   session=race\_configuration.session,

&#x20;   checkpoint=checkpoint,

&#x20;   assumption\_source="documented\_research\_checkpoint",

)



simulator = MidRaceMonteCarloSimulator.from\_factory(

&#x20;   race\_factory

)



decision = evaluate\_live\_strategy(

&#x20;   view,

&#x20;   features,

&#x20;   context,

&#x20;   simulator,

&#x20;   driver\_id,

&#x20;   inference=inference,

)



verify\_live\_strategy(

&#x20;   view,

&#x20;   decision,

&#x20;   simulator,

&#x20;   inference=inference,

&#x20;   expected\_fingerprint=decision.fingerprint(),

)

```



A weather-capable race factory is required when evaluated scenarios

permit wet-weather vehicle progression.



\## 8.6 Acceptance Coverage



Acceptance tests include:



\- Telemetry contract validation.

\- Causal decision-time filtering.

\- Duplicate and delayed observations.

\- Source and sequence conflicts.

\- Durable replay provenance.

\- SQLite archive integrity.

\- Session-head compare-and-swap publication.

\- Incremental and batch reconstruction equivalence.

\- Missing, stale and conflicting observations.

\- Physical tyre identity and age reconciliation.

\- Fitted inference adapter integration.

\- Wet-weather inference gating.

\- Dynamic pit-stop candidate generation.

\- Preservation of in-flight commitments.

\- Conditional Monte Carlo reproducibility.

\- Risk-policy baseline retention.

\- Wet-weather alternative selection.

\- Rejection of mismatched physical checkpoints.

\- Decision fingerprint integrity.

\- Ranking tamper detection.

\- Immutability of physical simulation checkpoints.

\- Reproduction of earlier decisions after later telemetry receipts.



Acceptance test modules:



\- `tests/data/test\_telemetry\_stream.py`

\- `tests/data/test\_telemetry\_replay\_store.py`

\- `tests/data/test\_telemetry\_state\_reconstruction.py`

\- `tests/modeling/test\_race\_live\_strategy.py`

\- `tests/modeling/test\_race\_phase8\_acceptance.py`



The verified Phase 8.4 and 8.5 targeted checkpoint contains:



\- 850 passed tests.

\- 34 passed subtests.

\- 3136 deselected tests.

\- Zero failures.

\- Ruff verification passed.

\- Black verification across 585 files.

\- Mypy verification across 280 source modules.

\- Dependency and Git diff integrity checks passed.



The final acceptance gate additionally requires an unfiltered

regression run across all implemented phases.



\## Research Limitations



Phase 8 does not establish:



\- an operational connection to an official live Formula 1 telemetry feed;

\- empirically measured historical provider latency;

\- reconstruction of unobserved fuel loads or physical tyre inventories;

\- complete vehicle-state estimation from raw telemetry;

\- historically calibrated wet-weather degradation inference;

\- exhaustive multi-stop strategy optimization;

\- calibrated real-world retirement or incident probabilities;

\- validated high-frequency ingestion throughput;

\- operational inference and recommendation latency guarantees;

\- production authorization.



The incremental tracker reconstructs state from its bounded

observation history. High-frequency computational complexity

and performance remain subjects for future engineering work.



The integrated acceptance fixtures are synthetic or controlled

canonical replay examples. Passing them demonstrates software

behavior and reproducibility, not real-world predictive accuracy.



The physical checkpoint must use the same session clock as the

telemetry observations. Its underlying assumptions remain part

of the research trust boundary.



The strategy layer intentionally rejects decisions when required

current observations cannot be reconciled.



\## Next Phase



Phase 9 will address explainable strategy recommendations.



The next implementation can build on the evidence-bearing

observed state, live features, probabilistic comparisons and

provenance-bound strategy decisions established in Phase 8.



\## Final Acceptance Results

## Final Acceptance Results

- Full regression: 8,063 passed, 10 skipped, 34 subtests passed in 445.63 seconds.
- Failures: zero.
- Ruff: passed.
- Black: 586 files verified.
- Mypy: 280 source modules verified.
- Dependency and Git diff integrity: passed.
- Skipped tests: 10 symbolic-link filesystem safety tests unavailable on Windows.
- Phase 8 research implementation: accepted.
- Production deployment authorization: false.
