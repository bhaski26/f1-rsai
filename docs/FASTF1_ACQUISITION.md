\# FastF1 Acquisition Architecture



\## 1. Purpose



The FastF1 acquisition subsystem provides validated, reproducible

and resilient access to historical Formula 1 race-session data.



It separates provider access, cache management, authentication,

failure classification, snapshot persistence and offline replay.



\## 2. Supported Dependencies



The provider integration currently targets:



| Dependency | Supported version |

|---|---|

| FastF1 | 3.10.0 |

| requests-cache | 1.3.3 |

| Python | 3.11 and 3.12 |



FastF1 and requests-cache are pinned because the integration relies

on specific provider internals and cache behavior.



Dependency upgrades require compatibility testing before adoption.



\## 3. Acquisition Modes



\### Online



Online acquisition permits provider communication and authentication

according to the configured authentication policy.



It supports:



\- Provider cache configuration.

\- Explicit authentication configuration.

\- Bounded retries for eligible transient failures.

\- Provider state restoration.

\- Cache ownership validation.

\- Controlled cache renewal.

\- Structured failure classification.



Online acquisition may reuse cached responses. It does not guarantee

that every response is freshly retrieved from the provider.



\### Cache-only



Cache-only acquisition reads existing FastF1 cached data through

a dedicated subprocess.



The worker prohibits supported network and authentication operations

during guarded acquisition.



Missing cached information must not trigger an online fallback.



The parent process receives validated race-session data through

temporary snapshot storage.



\### Snapshot-only



Snapshot-only acquisition replays previously published local

snapshots without requiring provider communication.



It supports:



\- Latest snapshot selection.

\- Exact snapshot selection.

\- As-of retrieval-time selection.

\- Snapshot discovery.

\- Manifest and table validation.

\- Race identity verification.



As-of selection refers to snapshot retrieval time, not historical

event-time information availability.



\## 4. Architecture



```text

FastF1Client

&#x20;   |

&#x20;   +-- Online

&#x20;   |     |

&#x20;   |     +-- Provider lifecycle management

&#x20;   |     +-- Authentication management

&#x20;   |     +-- Cache management

&#x20;   |     +-- Retry and failure classification

&#x20;   |

&#x20;   +-- Cache-only

&#x20;   |     |

&#x20;   |     +-- Restricted subprocess environment

&#x20;   |     +-- Dependency initialization

&#x20;   |     +-- Network isolation guard

&#x20;   |     +-- Authentication isolation guard

&#x20;   |     +-- Cached provider acquisition

&#x20;   |     +-- Temporary snapshot publication

&#x20;   |     +-- Structured completion report

&#x20;   |     +-- Parent-side snapshot validation

&#x20;   |

&#x20;   +-- Snapshot-only

&#x20;         |

&#x20;         +-- Snapshot catalog

&#x20;         +-- Snapshot selection

&#x20;         +-- Snapshot reader

&#x20;         +-- Manifest and table validation

```



All acquisition modes return the common race-session data contract.



\## 5. Module Responsibilities



| Module | Responsibility |

|---|---|

| clients/fastf1.py | Unified acquisition client |

| fastf1\_config.py | Acquisition configuration and policy |

| fastf1\_auth.py | Online authentication management |

| fastf1\_auth\_guard.py | Offline authentication prohibition |

| fastf1\_cache.py | Cache ownership, locking and configuration |

| fastf1\_cache\_cleanup.py | Cache cleanup planning |

| fastf1\_cache\_execution.py | Cache cleanup execution |

| fastf1\_cache\_dispatch.py | Cache-only mode dispatch |

| fastf1\_cache\_subprocess.py | Worker process management |

| fastf1\_cache\_worker.py | Isolated cached acquisition |

| fastf1\_worker\_bootstrap.py | Dependency initialization |

| fastf1\_worker\_environment.py | Restricted environment construction |

| fastf1\_worker\_protocol.py | Structured worker completion reports |

| fastf1\_network\_guard.py | Python-level network and process guards |

| fastf1\_lifecycle.py | Protected cleanup and provider health |

| fastf1\_provider\_state.py | Provider state and resource restoration |

| fastf1\_errors.py | Failure classification |

| fastf1\_offline.py | Offline snapshot client |

| fastf1\_snapshot\_catalog.py | Snapshot discovery and selection |

| fastf1\_snapshot\_acquisition.py | Snapshot acquisition and identity checks |

| fastf1\_snapshot\_dispatch.py | Snapshot-only mode dispatch |

| fastf1\_snapshot\_errors.py | Snapshot-specific errors |

| filesystem\_safety.py | Filesystem safety validation |



\## 6. Basic Usage



\### Online acquisition



```python

from f1\_rsai.data.clients.fastf1 import (

&#x20;   FastF1Client,

&#x20;   FastF1SessionRequest,

)

from f1\_rsai.data.fastf1\_config import (

&#x20;   AcquisitionMode,

&#x20;   FastF1AcquisitionConfig,

)



request = FastF1SessionRequest(

&#x20;   season=2024,

&#x20;   round=4,

)



config = FastF1AcquisitionConfig(

&#x20;   mode=AcquisitionMode.ONLINE,

)



client = FastF1Client(config=config)



data = client.fetch\_race(request)

```



Online acquisition requires appropriate provider access.



\### Cache-only acquisition



```python

config = FastF1AcquisitionConfig(

&#x20;   mode=AcquisitionMode.CACHE\_ONLY,

&#x20;   cache\_dir="data/cache/fastf1",

)



client = FastF1Client(config=config)



data = client.fetch\_race(request)

```



The required provider cache must already exist and contain the

information needed for the requested race.



\### Snapshot-only acquisition



```python

config = FastF1AcquisitionConfig(

&#x20;   mode=AcquisitionMode.SNAPSHOT\_ONLY,

&#x20;   raw\_dir="data/raw/fastf1",

)



client = FastF1Client(config=config)



data = client.fetch\_race(request)

```



Without an explicit selection, the latest available snapshot is used.



\### Snapshot discovery and exact replay



```python

from f1\_rsai.data.fastf1\_offline import FastF1OfflineClient



offline = FastF1OfflineClient(

&#x20;   raw\_dir="data/raw/fastf1",

)



references = offline.discover(request)



if references:

&#x20;   result = offline.replay(references\[0])

&#x20;   data = result.data

```



\## 7. Data Contract



The current race-session contract contains four tables:



| Table | Content |

|---|---|

| laps | Driver lap timing and lap-level observations |

| weather | Recorded session weather observations |

| race\_control\_messages | Provider race-control messages |

| results | Session classification and driver information |



The acquisition layer preserves provider observations rather than

silently replacing missing or unusual values.



These tables require further canonical normalization and

feature engineering before predictive modeling.



Telemetry acquisition is outside the current race-session contract.



\## 8. Snapshot Storage



The default raw snapshot directory is:



```text

data/raw/fastf1/

&#x20;   <season>\_<round>\_race/

&#x20;       retrieved\_<UTC timestamp>/

&#x20;           manifest.json

&#x20;           laps.parquet

&#x20;           weather.parquet

&#x20;           race\_control\_messages.parquet

&#x20;           results.parquet

```



Snapshots use:



\- Versioned manifests.

\- UTC retrieval timestamps.

\- Parquet storage with Zstandard compression.

\- SHA-256 file integrity checks.

\- Table schema and data-type validation.

\- Row-count validation.

\- Race identity validation.

\- Staged publication.

\- Publication locking.



Published snapshots are not intentionally overwritten.



Raw snapshots represent provider-returned tables, not original

unmodified HTTP response bytes.



\## 9. Cache Management



Cache management coordinates provider operations using:



\- Process-local thread locking.

\- Filesystem locking.

\- Cache ownership markers.

\- Filesystem safety validation.

\- Explicit destructive-operation controls.



Destructive cache cleanup requires an appropriately owned cache.



Cache cleanup separates planning from execution.



SQLite HTTP cache cleanup uses transactional operations and

validates the supported database structure.



Cache-only acquisition does not request forced renewal.



Cache-only mode should not be interpreted as a guarantee that

the underlying provider cache files are physically read-only.



\## 10. Provider Lifecycle



FastF1 maintains process-global provider state.



The integration captures supported provider state before

acquisition and attempts to restore it afterward.



Resources created by managed provider operations are tracked

and closed where supported.



Cleanup failures are recorded without unnecessarily replacing

the original acquisition failure.



Unsafe lifecycle failures quarantine managed provider operations

within the current process.



A quarantined process must be restarted before further managed

provider operations are attempted.



Snapshot-only acquisition does not require a healthy online

provider state.



\## 11. Failure Classification



The acquisition subsystem uses the following categories:



| Category | Meaning |

|---|---|

| configuration | Invalid acquisition configuration |

| authentication | Authentication failure or prohibited authentication |

| rate\_limit | Provider rate limiting |

| network | Network failure or prohibited network operation |

| timeout | Operation or worker timeout |

| invalid\_request | Invalid acquisition request |

| missing\_data | Required data is unavailable |

| invalid\_data | Invalid or inconsistent acquired data |

| storage | Storage or filesystem failure |

| lock\_timeout | Lock acquisition timeout |

| provider | Provider or worker execution failure |

| unknown | Unclassified failure |



Retry behavior is bounded and policy-dependent.



Network and timeout failures may be eligible for online retries.



Cache-only and snapshot-only acquisition do not fall back to

online acquisition.



Lifecycle failures and forced-renewal operations suppress

automatic retries where required for safety.



\## 12. Worker Isolation



Cache-only acquisition runs in a dedicated Python subprocess.



The worker environment is constructed using an explicit allowlist.



Unnecessary inherited variables, including common credential

variables, proxy settings and Python import overrides, are excluded.



Supported authentication operations are blocked, including:



\- Authentication method selection.

\- Token acquisition.

\- Token storage access.

\- Token modification.

\- Token deletion.

\- Supported provider authentication entry points.



Network protection combines Python-level method interception

with audit-hook enforcement.



Supported process-launch operations are also prohibited during

guarded execution.



Suppressed violations are recorded and cause acquisition failure.



\## 13. Worker Completion Protocol



The worker publishes a versioned JSON completion report.



The report communicates:



\- Protocol version.

\- Success or failure status.

\- Structured failure category.



Reports are size-bounded and validated by the parent process.



The parent checks consistency between the process exit status

and the completion report.



Successful reports do not replace snapshot validation.



Worker output is loaded only after successful completion and

validated against the original race request.



Temporary worker output is cleaned up after use.



\## 14. Security Boundaries



The acquisition isolation mechanisms are defensive engineering

controls, not an operating-system security sandbox.



Important limitations:



\- Dependency initialization occurs before guarded acquisition.

\- Native extensions may bypass Python-level interception.

\- Arbitrary filesystem access is not comprehensively restricted.

\- User directory variables are retained for compatibility.

\- Credentials stored on disk are not physically inaccessible.

\- Direct worker invocation does not automatically receive the

&#x20; subprocess manager's restricted environment.

\- External code accessing FastF1 directly is outside managed

&#x20; provider lifecycle guarantees.

\- Worker timeout handling targets the direct worker process.

\- Process-tree termination is not independently guaranteed.

\- Cache and snapshot directories must be trusted local storage.

\- Filesystem validation cannot eliminate every possible

&#x20; concurrent filesystem modification race.

\- SHA-256 integrity checks do not establish cryptographic

&#x20; authenticity against malicious replacement.

\- Staged publication does not guarantee power-loss durability.



Stronger security requirements require OS-enforced isolation

and additional deployment controls.



\## 15. Operational Recovery



\### Missing cache



Acquire the required race through an authorized online

acquisition workflow, then retry cache-only acquisition.



Do not enable an automatic online fallback.



\### Invalid snapshot



Preserve the affected snapshot for investigation.



Validate its manifest, file inventory and integrity checks.



Do not silently repair or overwrite published observations.



\### Provider quarantine



Restart the affected process.



Investigate the recorded lifecycle failure before resuming

online acquisition.



\### Worker timeout



Inspect cache availability, storage health and configured

execution limits.



A timed-out worker must not be treated as a successful acquisition.



\### Interrupted snapshot publication



Use the snapshot recovery mechanism to inspect abandoned

staging directories before performing cleanup.



\## 16. Verification



The subsystem includes unit, integration, concurrency,

subprocess, filesystem and regression tests.



Run the complete data test suite:



```cmd

python -m pytest tests\\data -q -rs --tb=short

```



Run real cache-only verification:



```cmd

python experiments\\verify\_fastf1\_cache\_subprocess.py

python experiments\\verify\_fastf1\_unified\_cache.py

```



Run snapshot-only verification:



```cmd

python experiments\\verify\_fastf1\_offline.py

python experiments\\verify\_fastf1\_snapshot\_catalog.py

python experiments\\verify\_fastf1\_unified\_client.py

```



Real-data verification requires the corresponding local

cache or snapshots to exist.



\## 17. Verified Reference Dataset



Reference race: 2024 Japanese Grand Prix, round 4.



Provider version: FastF1 3.10.0.



| Table | Rows | Columns |

|---|---:|---:|

| Laps | 907 | 31 |

| Weather | 181 | 8 |

| Race control messages | 66 | 9 |

| Results | 20 | 22 |

| Total | 1174 | |



Repeated cached acquisitions produced consistent table contents.



This verification establishes acquisition compatibility for

the reference race. It does not establish comprehensive

cross-race or cross-season coverage.



\## 18. Scientific Limitations



Provider retrieval time is not equivalent to event-time

information availability.



Finalized historical observations may contain information

that was unavailable during the live race.



Cross-provider identity and lap alignment require explicit

reconciliation.



Missing observations must not be interpreted as evidence that

an event did not occur.



The acquisition subsystem does not establish predictive model

accuracy, causal validity or strategy optimization performance.



Those properties require separate experimental evaluation.

