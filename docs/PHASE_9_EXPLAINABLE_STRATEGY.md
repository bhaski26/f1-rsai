\# Phase 9 - Explainable Strategy Recommendations



\## 1. Purpose



Phase 9 extends the telemetry reconstruction, race simulation and dynamic

strategy intelligence developed in Phases 7 and 8 with reproducible,

evidence-based explanations of race strategy recommendations.



The objective is to explain which strategy was selected, why other

strategies were rejected, how simulated benefits were calculated, how

sensitive the recommendation is to alternative assumptions, and which

evidence was available when the decision was made.



This phase implements research decision support. It does not authorize

autonomous operational deployment.



\## 2. Scope



Phase 9 includes:



\- Structured strategy explanations.

\- Exact decision-policy evidence.

\- Paired empirical position comparisons.

\- Race-clock component attribution.

\- Future-scenario sensitivity analysis.

\- Decision-policy sensitivity analysis.

\- Robust strategy ranking.

\- Deterministic human-readable reports.

\- Immutable decision history.

\- Canonical serialization and integrity verification.

\- Cross-layer acceptance and regression testing.



The existing race simulation, telemetry and strategy optimization

implementations remain the authoritative sources of numerical evidence.



\## 3. Architecture



```text

Telemetry journal and availability cutoff

&#x20;                   |

&#x20;        Observed race-state reconstruction

&#x20;                   |

&#x20;        Verified live feature snapshot

&#x20;                   |

&#x20;        Physical mid-race checkpoint

&#x20;                   |

&#x20;        Candidate strategy generation

&#x20;                   |

&#x20;        Paired conditional Monte Carlo

&#x20;                   |

&#x20;        Risk-adjusted strategy ranking

&#x20;                   |

&#x20;        Structured explanation

&#x20;                   |

&#x20;      +------------+-------------+

&#x20;      |                          |

Clock attribution        Sensitivity analysis

&#x20;      |                          |

&#x20;      +------------+-------------+

&#x20;                   |

&#x20;        Human-readable report

&#x20;                   |

&#x20;        Immutable decision history

```



Each explanation is associated with the original decision and its

provenance. Reporting does not replace the original strategy evaluation

or create an independent predictive model.



\## 4. Implementation Files



| Module | Responsibility |

|---|---|

| `race\_strategy\_explanation.py` | Structured explanations, uncertainty and policy evidence |

| `race\_strategy\_attribution.py` | Paired race-clock accounting |

| `race\_strategy\_sensitivity.py` | Scenario stress testing and policy sensitivity |

| `race\_strategy\_reporting.py` | Human-readable reporting and report verification |

| `race\_strategy\_history.py` | Immutable history, hash linkage and serialization |



All five modules are located in `src/f1\_rsai/modeling/`.



\## 5. Structured Strategy Explanations



The `StrategyExplanation` contract retains the following information:



\- Driver identity.

\- Verified live feature snapshot.

\- Physical checkpoint fingerprint.

\- Monte Carlo fingerprint.

\- Engine and model fingerprints.

\- Decision-policy fingerprint.

\- Candidate ranking.

\- Candidate eligibility.

\- Initial remaining pit-stop plans.

\- Empirical outcome summaries.

\- Paired position comparisons.

\- Clock attribution.

\- Assumptions and research limitations.



Explanations are created through `explain\_live\_strategy`.



The upstream live strategy decision is verified before an explanation

is produced.



The `verify\_strategy\_explanation` function reconstructs the expected

explanation and compares it with the supplied artifact.



\### 5.1 Reference Recommendation



The reference recommendation is the selected result of the original

Phase 8 risk-adjusted decision policy.



The supported selection reasons are:



\- `baseline\_only`

\- `no\_eligible\_alternative`

\- `highest\_eligible\_risk\_adjusted\_gain`



The baseline represents the continuation of the existing strategy

under the modeled control and adaptive policy.



A baseline recommendation must not automatically be interpreted as

an instruction to complete the race without another pit stop.



\### 5.2 Candidate Plans



Each explained alternative retains its original remaining pit-stop

plan, including lap, compound and physical tyre-set identity.



Adaptive strategy execution may subsequently change future stop

behavior in response to simulated events.



Initial plans and simulated stop outcomes are therefore reported

separately.



\## 6. Policy Evidence



Non-baseline alternatives are evaluated against the exact Phase 8

eligibility policy.



The explanation records:



\- Minimum expected position gain.

\- Maximum deterioration probability.

\- Maximum permissible finish-probability loss.

\- Positive risk-adjusted gain.



Every policy gate includes the actual measured value, comparison

operator, threshold and resulting pass or fail status.



The explanation does not replace these comparisons with approximate

natural-language reasoning.



The risk-adjusted gain accounts for expected position gain and the

configured deterioration penalty.



A potentially beneficial strategy may still be rejected if its

risk-adjusted or eligibility conditions are not satisfied.



\## 7. Empirical Outcome Evidence



The explanation includes empirical finishing-position summaries and

simulation frequencies for:



\- Race finish.

\- Classification.

\- Race victory.

\- Podium finish.

\- Improvement relative to the baseline.

\- Unchanged position relative to the baseline.

\- Deterioration relative to the baseline.



Position gain is defined in the direction:



```text

position gain = baseline position - alternative position

```



Positive values correspond to an improvement in numerical position.



The empirical position summary retains mean, P05, P50, P95, sample

count and standard error when available.



A one-trial experiment does not provide an estimated sampling

standard error.



Empirical quantiles are not automatically calibrated prediction

intervals.



Simulation frequencies are conditional on the supplied model,

assumptions, scenario configuration and random samples.



\## 8. Race-Clock Component Attribution



Phase 9 accounts for modeled race-clock differences between the

baseline and alternative strategy.



The accounting uses completed chronological crossings from the

timed race simulation.



The comparison direction is:



```text

clock gain = baseline clock duration - alternative clock duration

```



Positive clock gains indicate a shorter modeled duration for the

alternative.



The accounting retains the implemented race-time factors from

`RaceTimeFactor`, including relevant vehicle, tyre, event, pit,

traffic and crossing-clock components.



All contributing factors must reconcile with the total clock

difference within numerical tolerance.



\### 8.1 Comparable Trials



Clock attribution is restricted to comparable finished-distance

pairs.



Nonfinish pairs and pairs with different finished distances are

excluded from the mean clock attribution.



Excluded trials remain represented in the corresponding outcome

and risk analysis.



The explanation explicitly records how many trials were comparable

and why the remaining trials were excluded.



If no comparable pair exists, the clock-gain estimate is unavailable.



\### 8.2 Interpretation



The attribution is additive accounting of differences within the

simulated race model.



It is not proof that a particular factor independently caused an

observed real-world race outcome.



The implementation retains `causal\_attribution = false`.



\## 9. Scenario Sensitivity



Scenario sensitivity evaluates the same previously generated

strategy alternatives under explicitly supplied future-event

configurations.



The reference case is the original validated Monte Carlo result.



Alternative future-event cases may include:



\- Rain beginning or ending.

\- Safety-car or virtual-safety-car periods.

\- Mechanical retirement.

\- Race incidents.

\- Red flags.

\- Restart conditions.

\- Future pit-lane closure.



Each case preserves the original checkpoint, previously observed

race prefix, model identity and candidate basis.



The cases use the same trial configuration and seeds to support

controlled comparisons.



Changing the original candidate search or historical race evidence

is not part of scenario sensitivity.



\### 9.1 Scenario Provenance



Each stress case has a unique identity and fingerprint.



Each assessment retains the Monte Carlo result and resulting

strategy ranking.



Verification checks that the stress case has not altered the

reference checkpoint or candidate basis.



\### 9.2 Workload Bounds



The default sensitivity budget permits:



\- Up to eight stress cases.

\- Up to sixteen policy-only cases.

\- Ten million planned driver-lap workload units.



The implementation also enforces hard bounds on case counts.



These limits are computational safeguards, not indications of the

number of scenarios necessary for statistical calibration.



\## 10. Policy Sensitivity



Policy-only cases apply different permitted risk and selection

thresholds to the original evaluated candidate outcomes.



They do not generate new Monte Carlo trials.



This separates changes in decision preference from changes in

the modeled future race.



Policy-only cases cannot change the original candidate search

or checkpoint reconciliation requirements.



Every policy case is associated with the reference Monte Carlo

fingerprint and a reproducible ranking.



\## 11. Robust Strategy Ranking



For each alternative, the sensitivity layer calculates:



\- Number of tested scenarios.

\- Number of eligible scenarios.

\- Number of scenarios in which the alternative ranks first.

\- Minimum expected position gain.

\- Maximum expected position gain.

\- Minimum risk-adjusted gain.

\- Minimum finish probability.

\- Maximum deterioration probability.

\- Maximum eligible regret, when defined.



An alternative that is eligible in every tested scenario receives

priority over an alternative that fails eligibility in a scenario.



The robust ranking then uses worst-case risk-adjusted gain,

worst-case finish probability and deterministic identity ordering.



Maximum eligible regret is reported for alternatives that remain

eligible across all tested scenarios.



The robust recommendation may differ from the original reference

recommendation.



The original recommendation is preserved rather than silently

replaced by the robust recommendation.



Scenario winner fractions are descriptive fractions across the

supplied stress cases. They are not probability forecasts.



\## 12. Human-Readable Reports



The reporting layer uses deterministic Markdown rendering.



The `StrategyReport` contract combines:



\- A verified structured explanation.

\- An optional verified sensitivity summary.

\- Schema version.

\- Explicit deployment-authorization status.



A report provides:



1\. Session identity and availability cutoff.

2\. Current observed driver and tyre state.

3\. Observed weather and race-control information.

4\. Original strategy recommendation.

5\. Selection reason and search limitations.

6\. Candidate rankings and initial plans.

7\. Empirical outcome comparisons.

8\. Exact eligibility-gate results.

9\. Paired clock attribution.

10\. Scenario sensitivity and robust recommendation.

11\. Policy-only what-if results.

12\. Assumptions, provenance and limitations.



Unavailable observations are labeled rather than invented.



User-controlled text is escaped during Markdown rendering.



\### 12.1 Report Integrity



The structured report has a canonical SHA-256 fingerprint.



Its deterministic Markdown representation has an independent

SHA-256 digest.



The structured and rendered representations can consequently

be verified independently.



Verification of a report with a sensitivity summary requires

the original sensitivity artifact.



\## 13. Decision History



The `StrategyDecisionHistory` contract is scoped to one:



\- Race session.

\- Circuit.

\- Driver.



Each appended record retains:



\- Sequence number.

\- Previous-record fingerprint.

\- Complete structured report.

\- Structured report fingerprint.

\- Rendered Markdown digest.



The history is immutable.



Appending a verified decision returns a new history object

without modifying previous records.



\### 13.1 Chronology



Decision cutoffs must increase strictly.



An identical report submitted at the latest existing cutoff is

treated as an idempotent operation.



A conflicting report at the same cutoff is rejected.



A telemetry view that predates the existing history is rejected.



\### 13.2 Historical Evidence Preservation



Before appending or validating a historical sequence, the

implementation reconstructs the earlier availability prefixes

from the supplied telemetry view.



Each prefix must match the telemetry fingerprint recorded in

the corresponding explanation.



Late-arriving observations that were unavailable at an earlier

cutoff do not modify that earlier evidence prefix.



Rewriting information that was already part of an earlier

published prefix is rejected.



\### 13.3 History Resource Limits



The implementation supports a maximum of 256 history records

per history object.



Canonical serialized history artifacts are limited to 64 MiB.



These are research resource safeguards.



The implementation does not silently discard old records when

the record budget is exhausted.



\## 14. Serialization



The history is serialized as canonical UTF-8 JSON.



The canonical encoding uses sorted object keys, compact

separators and finite JSON-compatible numerical values.



The decoder rejects malformed JSON, duplicate object keys,

invalid structured histories and noncanonical representations.



An externally retained expected fingerprint can be supplied

when decoding.



The SHA-256 digest of the canonical encoded history corresponds

to the structured history fingerprint.



The caller remains responsible for durable storage, retention,

concurrent publication and trusted fingerprint management.



\## 15. Integrity and Trust Boundaries



The implementation distinguishes three verification operations.



\### 15.1 Structural Integrity



Canonical decoding and record validation detect inconsistent

report hashes, invalid links, invalid sequence numbers and

invalid decision-history scope.



\### 15.2 Historical Telemetry Integrity



Historical prefix verification checks whether the observation

history remains consistent with the telemetry evidence used

when a decision was created.



This does not independently reproduce every historical

simulation result.



\### 15.3 Full Decision Reproduction



Full report verification requires the original telemetry view,

strategy decision, simulator and applicable inference and

sensitivity artifacts.



The verified report can then be reconstructed from its

numerical evidence.



\### 15.4 Authentication Limitations



A hash chain is not a digital signature.



An attacker who can modify every artifact and recompute all

hashes may produce an internally consistent but false history.



Detection of this case requires a trusted externally retained

digest or full decision reproduction against trusted inputs.



Phase 9 does not implement cryptographic signatures,

secure hardware attestation or an authenticated distributed

decision-history system.



\## 16. Example Research Workflow



The following example assumes the caller has already prepared

a valid telemetry view and reconciled physical race checkpoint.



```python

from f1\_rsai.modeling.race\_live\_strategy import (

&#x20;   evaluate\_live\_strategy,

)

from f1\_rsai.modeling.race\_strategy\_explanation import (

&#x20;   explain\_live\_strategy,

)

from f1\_rsai.modeling.race\_strategy\_sensitivity import (

&#x20;   evaluate\_strategy\_sensitivity,

)

from f1\_rsai.modeling.race\_strategy\_reporting import (

&#x20;   build\_strategy\_report,

&#x20;   verify\_strategy\_report,

)

from f1\_rsai.modeling.race\_strategy\_history import (

&#x20;   StrategyDecisionHistory,

&#x20;   encode\_strategy\_history,

&#x20;   decode\_strategy\_history,

)



decision = evaluate\_live\_strategy(

&#x20;   view,

&#x20;   features,

&#x20;   context,

&#x20;   simulator,

&#x20;   driver\_id,

&#x20;   policy=policy,

&#x20;   inference=inference,

)



explanation = explain\_live\_strategy(

&#x20;   view,

&#x20;   decision,

&#x20;   simulator,

&#x20;   inference=inference,

)



sensitivity = evaluate\_strategy\_sensitivity(

&#x20;   view,

&#x20;   decision,

&#x20;   simulator,

&#x20;   scenario\_cases=scenario\_cases,

&#x20;   policy\_cases=policy\_cases,

&#x20;   inference=inference,

)



report = build\_strategy\_report(

&#x20;   view,

&#x20;   decision,

&#x20;   simulator,

&#x20;   explanation,

&#x20;   sensitivity=sensitivity,

&#x20;   inference=inference,

)



verify\_strategy\_report(

&#x20;   view,

&#x20;   decision,

&#x20;   simulator,

&#x20;   report,

&#x20;   sensitivity=sensitivity,

&#x20;   inference=inference,

&#x20;   expected\_fingerprint=report.fingerprint(),

)



history = StrategyDecisionHistory(

&#x20;   session=view.session,

&#x20;   circuit\_id=features.circuit\_id,

&#x20;   driver\_id=driver\_id,

)



history = history.append\_verified(

&#x20;   view,

&#x20;   decision,

&#x20;   simulator,

&#x20;   report,

&#x20;   sensitivity=sensitivity,

&#x20;   inference=inference,

)



payload = encode\_strategy\_history(history)

trusted\_digest = history.fingerprint()



restored = decode\_strategy\_history(

&#x20;   payload,

&#x20;   expected\_fingerprint=trusted\_digest,

)



restored.verify\_against\_view(view)



markdown = report.markdown()

```



In this example, the trusted digest is retained for illustration.

A production integrity system would require independent,

protected retention of the trusted digest.



\## 17. Acceptance Tests



The Phase 9-specific test files are:



| Test file | Coverage |

|---|---|

| `test\_race\_strategy\_explanation.py` | Structured explanation and clock attribution |

| `test\_race\_strategy\_sensitivity.py` | Scenario and policy sensitivity |

| `test\_race\_strategy\_reporting.py` | Report rendering, integrity and history |

| `test\_race\_phase9\_acceptance.py` | End-to-end cross-layer acceptance |



The acceptance suite exercises:



\- Durable telemetry archive restoration.

\- Wet-weather strategy recommendation.

\- Reference and robust recommendation separation.

\- Late-arriving telemetry and historical evidence preservation.

\- Explanation and report reproduction with fitted inference.

\- Canonical history encoding and decoding.

\- Rehashed artifact forgery detection using trusted digests.

\- Strict risk-policy rejection.

\- Clock-accounting reconciliation.

\- Missing uncertainty estimates in one-trial experiments.

\- Immutability of original decisions and checkpoints.



The tests use deterministic research fixtures.



Passing these tests does not establish historical calibration

or operational performance on a live Formula 1 timing system.



\## 18. Regression Acceptance Procedure



The final Phase 9 gate includes:



1\. Ruff verification.

2\. Black formatting verification.

3\. Strict Mypy source verification.

4\. Python dependency integrity verification.

5\. Git whitespace and diff integrity verification.

6\. Full unfiltered pytest regression.

7\. Documentation of the actual final test result.

8\. Git commit and remote publication.



The full regression must include previous phases rather than

only the Phase 9-focused tests.







\## 19. Research Limitations



\- Wet-weather performance still depends on the configured

&#x20; research vehicle and tyre assumptions.

\- Historical calibration of scenario probabilities is not

&#x20; established.

\- Scenario robustness is conditional on the selected stress

&#x20; configurations.

\- Candidate enumeration may be bounded or truncated.

\- Finite Monte Carlo trials introduce sampling uncertainty.

\- Clock attribution does not establish causal effects.

\- A report is only as reliable as its upstream evidence and

&#x20; simulation assumptions.

\- Decision history is not an authenticated storage service.

\- Historical simulation reproduction requires retained original

&#x20; artifacts.

\- No production latency or trackside reliability guarantee

&#x20; is established.



Production deployment authorization: false.



\## 20. Next Development Phase



Phase 10 introduces the interactive strategy dashboard.



The verified report and decision-history contracts developed

in Phase 9 provide the research evidence layer for dashboard

presentation.



The dashboard must distinguish observed telemetry from modeled

outcomes, display uncertainty and unavailable evidence, retain

the original and robust recommendations, and preserve the

research limitations of the underlying simulation.



Phase 10 begins after successful Phase 9 full regression and

Git publication.

## Final Acceptance Results

- Full regression: 8,101 passed, 10 skipped, 42 subtests passed in 489.69 seconds.
- Failures: zero.
- Ruff: passed.
- Black: 595 files verified.
- Mypy: 285 source modules verified.
- Dependency and Git diff integrity: passed.
- Skipped tests: 10 symbolic-link filesystem safety tests unavailable on Windows.
- Phase 9 research implementation: accepted.
- Production deployment authorization: false.
