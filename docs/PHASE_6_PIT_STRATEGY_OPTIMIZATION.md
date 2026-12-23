\# F1-RSAI — Phase 6: Pit Strategy Optimization



\## 1. Purpose



Phase 6 implements the pit strategy optimization layer of

F1-RSAI, an independent Formula 1 race strategy intelligence

system.



The strategy layer combines tyre degradation predictions,

compound offsets, pit-loss estimates, race-time forecasting,

traffic effects, neutralization scenarios, uncertainty

analysis and dynamic strategy replanning.



\## 2. Implemented capabilities



\### Strategy foundation



\- Immutable race-state and strategy contracts.

\- Tyre inventory and tyre-set identity tracking.

\- Pit-stop scheduling and stint construction.

\- Strategy feasibility and compound requirements.

\- Pit-window and stint-age constraints.

\- Optional used-tyre remounting.

\- Deterministic strategy fingerprints.



\### Race-time forecasting



\- Hierarchical tyre degradation integration.

\- Cross-compound pace normalization.

\- Compound reference-age translation.

\- Bounded early-age prediction.

\- Fuel-burn and track-evolution adjustments.

\- Pit-loss component accounting.

\- Pit-loss uncertainty bounds.

\- Complete remaining-race lap forecasts.



\### Strategy optimization



\- Exhaustive bounded candidate enumeration.

\- Deterministic strategy ranking.

\- Feasibility filtering.

\- Model-domain failure classification.

\- Candidate evaluation budgets.

\- Pit-window analysis.

\- Strategy timing integration.



\### Traffic and field modeling



\- Opponent passage-time forecasts.

\- Traffic gap calculations.

\- Following and close-following losses.

\- Pit rejoin analysis.

\- Opponent pit-event representation.

\- Overtaking-related timing analysis.

\- Sequential relative field evolution.



\### Neutralization



\- Green, yellow, safety-car and virtual-safety-car scenarios.

\- Condition-specific driving-time adjustments.

\- Condition-specific pit-loss profiles.

\- Pit-lane closure constraints.

\- Relative field compression.

\- Restart-loss accounting.

\- Neutralized strategy optimization.



\### Uncertainty and robustness



\- Explicit weighted uncertainty scenarios.

\- Independent scenario-axis generation.

\- Conditional joint scenario distributions.

\- Component-level forecast perturbations.

\- Expected-time optimization.

\- Worst-case optimization.

\- Mean-standard-deviation objectives.

\- Value-at-risk objectives.

\- Conditional value-at-risk objectives.

\- Mean-CVaR objectives.

\- Paired strategy comparison.

\- Scenario regret analysis.

\- Minimax and minimax-regret selection.

\- Probability sensitivity analysis.

\- Integrated scenario candidate evaluation.

\- Sequential field uncertainty accounting.



\### Dynamic strategy



\- Observed race-state transitions.

\- Executed pit-stop reconciliation.

\- Tyre inventory updates.

\- Strategy continuation and invalidation.

\- Updated forecast contexts.

\- Deterministic and risk-aware replanning.

\- Scenario-aware replanning.

\- Configurable strategy-switching thresholds.

\- Immutable decision histories.

\- Deterministic replay support.



\## 3. Architecture



The strategy workflow is:



&#x20;   Observed race state

&#x20;       -> Tyre inventory

&#x20;       -> Strategy candidate generation

&#x20;       -> Feasibility validation

&#x20;       -> Remaining-race forecast

&#x20;       -> Traffic and neutralization adjustments

&#x20;       -> Scenario uncertainty evaluation

&#x20;       -> Risk and robustness analysis

&#x20;       -> Strategy selection

&#x20;       -> Dynamic reconciliation

&#x20;       -> Decision history



All recommendations remain conditional on the supplied

race state, model domain, assumptions and scenario inputs.



\## 4. Time-accounting principles



Pit stops occur after completing the specified pit lap.



The replacement tyre is used from the following lap.



Remaining race time includes driving time and applicable

pit losses.



Traffic losses are added where modeled.



Neutralization adjusts driving time and pit-loss profiles.



Restart losses are additive.



Relative field compression is not an absolute race-time

saving and must not be subtracted from race time.



\## 5. Uncertainty principles



Scenario probabilities must conserve probability mass.



Scenario forecasts must cover the complete remaining race.



Strategy and forecast identities must remain consistent.



Risk objectives are evaluated using explicit scenario

distributions.



Candidates rejected by feasibility or model-domain checks

must not silently receive favorable scores.



Robustness comparisons apply to the evaluated candidate

set and supplied scenario assumptions.



\## 6. Dynamic strategy principles



Executed stops cannot be rewritten as future decisions.



Observed race-state updates must preserve chronology.



The incumbent strategy is reconciled against observations.



A strategy is retained when its replacement does not meet

the configured improvement threshold.



An unavailable incumbent may require forced replanning.



Completed races do not receive additional pit strategies.



Decision histories retain fingerprints linking decisions

and observed transitions.



\## 7. Evidence and limitations



Phase 6 engineering verification uses automated tests,

synthetic scenarios and fitted-model fixtures.



This is not equivalent to historical race validation.



The following limitations remain:



\- Historical scenario probabilities are not calibrated.

\- Fuel and track-evolution parameters may be assumed.

\- Traffic trajectories are not fully reciprocal.

\- Field modeling assumes a same-lap timing representation.

\- Physical overtaking behavior is not independently verified.

\- Relative compression does not establish absolute timing.

\- Uncertainty perturbations do not recompute every field

&#x20; interaction dynamically.

\- Condition-specific tyre wear is not fully calibrated.

\- Robustness is conditional on evaluated strategies.

\- Fixed-strategy scenario optimization is not equivalent

&#x20; to optimizing a complete adaptive policy.

\- Live operational latency has not been established.

\- Decision fingerprints are not cryptographic signatures.

\- In-memory decision history is not durable audit storage.



Historical acquisition remains dependent on the external

provider availability identified during Phase 4.



\## 8. Verification



Phase acceptance requires:



\- Ruff static analysis.

\- Black formatting verification.

\- Mypy type checking.

\- Dependency integrity checking.

\- Git whitespace verification.

\- Complete automated project regression.

\- Phase 6 standalone verification programs.

\- Final integration acceptance tests.



Actual verification results must be recorded separately

from this implementation description.



\## 9. Deployment status



Historical validation: NOT ESTABLISHED.



Live race validation: NOT ESTABLISHED.



Deployment authorized: NO.



\## 10. Next phase



Phase 7 extends the strategy layer into race simulation,

including multi-driver interactions, evolving race events,

adaptive strategy behavior and simulation-based evaluation.



F1-RSAI is an independent project and is not an official

Formula 1 product.
