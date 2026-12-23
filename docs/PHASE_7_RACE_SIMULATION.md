\# F1-RSAI — Phase 7: Race Simulation and Probabilistic Evaluation



\## Scope



Phase 7 integrates the Phase 5 tyre-degradation inference layer and Phase 6

strategy optimizer with deterministic and probabilistic race simulation.



The implementation is a research simulator. It is not a validated live

strategy system and does not authorize deployment.



\## Architecture



\- `race\_simulation\_contract`: immutable race and driver states.

\- `race\_vehicle\_simulation`: vehicle progression, physical tyre allocation,

&#x20; pit stops and traffic.

\- `race\_fitted\_engine\_factory`: fitted dry degradation with optional assumed

&#x20; wet-tyre dynamics; vehicle, event, adaptive and timed engines.

\- `race\_fitted\_strategy\_factory`: fitted strategy forecasts, optimizer

&#x20; integration and weather-responsive strategy selection.

\- `race\_timed\_contract`, `race\_timed\_traffic`, `race\_timed\_simulation`:

&#x20; chronological crossings, lapped traffic and classification,

&#x20; red-flag suspension and restarts.

\- `race\_monte\_carlo`, `race\_outcome\_distribution`, `race\_counterfactual`:

&#x20; reproducible full-race simulation, empirical outcome statistics and paired

&#x20; alternatives.

\- `race\_mid\_race\_scenarios`, `race\_mid\_race\_monte\_carlo`: observed-prefix

&#x20; conditional futures, paired strategy branching, provenance and replay.



\## Simulation Modes



The original synchronous lap-level engine remains available with default

configuration. Chronological simulation is explicitly enabled with

`RaceSimulationConfig(allow\_lapped\_finishes=True)`.



The timed engine retains in-flight predictions while committing the next

finish-line crossing. A driver completing the scheduled distance triggers

the chequered flag; remaining drivers finish on their existing pending laps.

Final classification records distance, position, terminal status, lap

deficit, classification eligibility and same-distance time gaps.



A red flag freezes completed distance and vehicle state, clears pending

laps and records suspension duration separately. Standing and rolling

restarts release remaining drivers in classification order using assumed

spacing and restart delays.



\## Vehicle and Strategy Integration



Dry tyre degradation may be supplied by fitted hierarchical inference.

Intermediate and wet compounds use explicit assumed performance and

degradation parameters. Weather mismatch penalties are distinct from

surface-condition delays.



Physical tyre-set identities, ages, availability, remount policies, fuel

and completed pit stops are carried in immutable vehicle records. Adaptive

decisions are tied to the state and event fingerprints. Pit-lane closures

and unsupported condition-specific pit costs prevent corresponding stops.



\## Mid-race Monte Carlo



A checkpoint is constructed from a partial timed simulation history.

Only encountered events and served red flags are retained. Existing pending

lap predictions, fuel, tyre history, elapsed time and planned stops are

preserved.



Future scenarios condition weather and neutralization on observed state,

sample unresolved incidents, red flags and pit closures, and exclude

already retired drivers from future incident generation.



Each trial derives a deterministic seed from the base seed and trial index.

All alternatives in that trial share the same future event schedule.

Alternative initial pit plans cannot modify a stop committed to an

in-flight lap. Later adaptive reviews may revise the initial plan.



Reported outcomes include finishing-position statistics, finish and

retirement probability, classification and top-k probability, lap deficits,

full-distance race time and pit-stop counts. Paired time gains are computed

only between finishers completing the same distance. Time statistics use

the simulation racing clock, excluding explicit suspension time.



\## Example



The following function consumes an existing fitted strategy factory,

a supplied vehicle state, and a timed event schedule. The caller supplies

the fitted inference artifacts, race configuration and physical inventory.



```python

from dataclasses import replace



from f1\_rsai.modeling.race\_mid\_race\_monte\_carlo import (

&#x20;   MidRaceMonteCarloSimulator,

)

from f1\_rsai.modeling.race\_mid\_race\_scenarios import MidRaceCheckpoint

from f1\_rsai.modeling.race\_monte\_carlo import MonteCarloConfig





def evaluate\_remaining\_race(factory, initial, schedule, steps, driver\_id):

&#x20;   initial = replace(

&#x20;       initial,

&#x20;       race=replace(

&#x20;           initial.race,

&#x20;           configuration=replace(

&#x20;               initial.race.configuration,

&#x20;               allow\_lapped\_finishes=True,

&#x20;           ),

&#x20;       ),

&#x20;   )



&#x20;   simulator = MidRaceMonteCarloSimulator.from\_factory(

&#x20;       factory,

&#x20;       MonteCarloConfig(

&#x20;           trials=20,

&#x20;           seed=42,

&#x20;       ),

&#x20;   )



&#x20;   prefix = simulator.engine.run(

&#x20;       initial,

&#x20;       schedule,

&#x20;       maximum\_steps=steps,

&#x20;   )



&#x20;   checkpoint = MidRaceCheckpoint.from\_history(prefix)



&#x20;   result = simulator.run(checkpoint)



&#x20;   simulator.verify(

&#x20;       result,

&#x20;       expected\_fingerprint=result.fingerprint(),

&#x20;   )



&#x20;   return result.distribution\_for(

&#x20;       "baseline",

&#x20;       driver\_id,

&#x20;   )

```



Select a step budget that stops before the race completes. A completed race

cannot be branched. To compare alternatives, supply a tuple of

`MidRaceAlternative` objects starting with an unchanged baseline; revised

alternatives carry an existing validated `CounterfactualStrategy`.



\## Provenance and Integrity



The conditional result binds the observed history, checkpoint state,

scenario configuration, model identity, exposed engine settings,

alternatives, trial seeds, schedules and branch fingerprints.



Structural validation regenerates trial schedules and checks the branch

origins. Deterministic verification recomputes each recorded transition

using the supplied engine, including fitted dynamics and strategy decisions.



Factory construction records the factory fingerprint. For custom callable

providers, the caller must supply a model identity covering the implementation

and fitted artifacts. A hash alone is not a signature or proof of external

data authenticity; a supplied initial snapshot is a trust boundary.



\## Verification and Acceptance



The Phase 7.6.15 Windows checkpoint recorded 699 passing race tests,

572 Black-checked files and 272 Mypy-checked source modules, with successful

Ruff, dependency and Git diff checks.



`tests/modeling/test\_race\_phase7\_acceptance.py` adds ten end-to-end acceptance

tests covering:



\- Fitted and assumed vehicle dynamics.

\- Fuel conservation.

\- Physical tyre-set identity and age conservation.

\- Chronological lap progression and timing.

\- Lapped classification and retirement.

\- Red-flag suspension.

\- Restart and pit closure.

\- Deterministic race resumption.

\- Conditional Monte Carlo and probability conservation.

\- Provenance and deterministic replay integrity.



The final acceptance gate is an unfiltered regression run, including prior

phases:



```cmd

ruff check . \&\& black --check . \&\& mypy src \&\& python -m pip check \&\& git diff --check \&\& python -m pytest -q -rs --tb=short

```







\### Final Phase 7 acceptance results

- Full regression: 7,979 passed, 10 skipped, zero failures.
- Duration: 457.46 seconds.
- Ruff: passed.
- Black: 573 files verified.
- Mypy: 272 source modules verified.
- Dependency and Git diff integrity: passed.
- Skipped tests: symbolic-link filesystem safety tests unavailable in the Windows environment.
- Phase 7 research implementation: accepted.
- Production deployment authorization: false.

## Research Limitations



\- Public historical inputs do not provide full team telemetry, fuel loads,

&#x20; tyre state or competitor strategy information.

\- Wet degradation, weather mismatch, incident probabilities and restart

&#x20; parameters are modeled assumptions, not historically calibrated estimates.

\- Chronological traffic uses approximate lap fractions, not sector timing,

&#x20; detailed passing dynamics or complete blue-flag rules.

\- Conditions and pit-lane availability are generally sampled at lap launch;

&#x20; retirements and red flags interrupt pending laps.

\- Interrupted laps do not consume modeled partial-lap fuel or tyre wear.

&#x20; Restart spacing does not reproduce a complete red-flag sporting procedure.

\- The classification threshold is configurable and is not a guarantee of

&#x20; compliance with a particular season's regulations.

\- Full-race and mid-race outcome probabilities are conditional on their

&#x20; inputs and scenario assumptions. Historical cross-race calibration and

&#x20; live-decision validation remain separate work.

\- Deterministic replay requires compatible configuration, model artifacts

&#x20; and deterministic providers.



All simulation and strategy outputs remain research-only.
