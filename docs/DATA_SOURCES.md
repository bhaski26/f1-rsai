# F1-RSAI — Data Sources Audit

**Project:** F1-RSAI — F1 Race Strategy AI
**Phase:** Phase 1 — Data Foundation
**Artifact:** Data Source Audit
**Status:** Initial audit
**Last audited:** 21 September 2026

---

## 1. Purpose

This document defines and evaluates the external data sources considered for F1-RSAI.

The objective is to determine:

* what data is available;
* historical coverage;
* temporal and spatial granularity;
* relevant variables;
* source provenance;
* reliability considerations;
* licensing and usage considerations;
* API/operational constraints;
* suitability for each F1-RSAI subsystem.

This audit must be completed before large-scale data ingestion or model development begins.

The project will not assume that a single source provides all information required by F1-RSAI.

---

# 2. Data Requirements

F1-RSAI eventually requires information supporting:

```text
Historical Analysis
        ↓
Lap-Time Modeling
        ↓
Tyre Degradation Modeling
        ↓
Race Simulation
        ↓
Strategy Generation
        ↓
Monte Carlo Evaluation
        ↓
Optimization
        ↓
Decision Support
```

The principal information categories are:

* race metadata;
* circuit metadata;
* driver information;
* constructor information;
* session information;
* lap times;
* sector times;
* tyre compounds;
* tyre age;
* stint boundaries;
* driver position;
* gaps and intervals;
* pit stops;
* pit-lane timing;
* weather;
* track status;
* Safety Car / VSC events;
* race-control messages;
* telemetry;
* historical results;
* qualifying/grid information.

---

# 3. Candidate Sources

The initial source set is:

1. **Jolpica-F1**
2. **FastF1**
3. **OpenF1**
4. **FIA official event information**
5. **Meteostat — supplementary candidate**

These sources do not serve identical purposes.

---

# 4. Jolpica-F1

## 4.1 Description

Jolpica-F1 is an open-source Formula 1 API and the successor to the Ergast F1 API, maintaining backwards-compatible Ergast-style endpoints.

Documented endpoint categories include:

* circuits;
* constructors;
* constructor standings;
* drivers;
* driver standings;
* laps;
* pit stops;
* qualifying;
* races;
* results;
* seasons;
* sprint;
* status.

## 4.2 Historical coverage

Jolpica provides broad historical coverage.

Its race endpoint currently reports **1,125 races** in the historical dataset, beginning with the 1950 season.

This makes it useful as the broad historical backbone of F1-RSAI.

## 4.3 Useful data

Potentially useful entities include:

```text
Season
Race
Circuit
Driver
Constructor
Result
Qualifying
Sprint
Lap
Pit Stop
Standings
Status
```

Race results provide information such as driver, constructor, grid position, finishing position, points, laps completed, status and fastest-lap information.

Pit-stop information is available through a dedicated endpoint.

## 4.4 Strengths

* broad historical coverage;
* structured API;
* predictable relational model;
* useful race/result metadata;
* useful for historical analysis;
* successor to the deprecated Ergast API;
* useful for canonical identifiers and cross-source joins.

## 4.5 Limitations

Jolpica does not provide the complete high-frequency race-state information required for the eventual F1-RSAI simulator.

It should therefore not be treated as the sole source for:

* telemetry;
* detailed modern timing;
* high-frequency intervals;
* detailed vehicle state;
* complete modern weather state;
* detailed race-control state.

## 4.6 Operational considerations

Jolpica documentation specifies:

* maximum API response limit of 100;
* pagination through `offset`;
* requirement for a custom identifying `User-Agent`.

F1-RSAI should therefore implement:

```text
API Request
    ↓
Rate Limiting
    ↓
Caching
    ↓
Raw Snapshot
    ↓
Validation
```

rather than repeatedly requesting identical data.

## 4.7 F1-RSAI role

**Classification: PRIMARY HISTORICAL BACKBONE**

Jolpica should provide broad historical race, driver, circuit, result and event metadata.

---

# 5. FastF1

## 5.1 Description

FastF1 is a Python package for accessing and analyzing Formula 1 results, schedules, timing data and telemetry. It provides extended Pandas DataFrames and caching functionality.

It also supports the Ergast-compatible Jolpica API.

## 5.2 Data provenance

FastF1 must **not** be treated as a simple raw-data source.

According to the FastF1 maintainer, its data is a combination of multiple sources, including the F1 live-timing API and Ergast/Jolpica-derived information. FastF1 also performs corrections, timestamp alignment and data augmentation.

Therefore:

```text
FastF1 output
≠
Raw upstream data
```

Instead:

```text
Multiple upstream sources
        ↓
FastF1 processing
        ↓
Corrections / augmentation
        ↓
FastF1 dataset
```

This distinction must be preserved in F1-RSAI's provenance documentation.

## 5.3 Useful capabilities

FastF1 provides access to:

* timing;
* telemetry;
* session results;
* schedules;
* race data;
* Jolpica data;
* caching.

It can therefore be useful for:

* lap analysis;
* timing analysis;
* telemetry analysis;
* tyre/stint analysis;
* race-state reconstruction;
* exploratory modeling.

## 5.4 Strengths

* mature Python ecosystem;
* strong F1-specific analysis functionality;
* rich timing information;
* telemetry access;
* caching;
* integration with Pandas;
* integration with Jolpica.

## 5.5 Limitations and data-quality considerations

FastF1 performs its own processing and augmentation.

Its maintainer has also documented known data-processing challenges and ongoing work around the API parser, including duplicate/incorrect lap-time handling and source-priority architecture.

Therefore F1-RSAI should not blindly assume that every FastF1 field is ground truth.

Important fields should be validated where practical.

## 5.6 Usage considerations

FastF1 itself is MIT licensed.

However:

```text
FastF1 software license
        ≠
rights to underlying F1 data
```

FastF1's maintainer has discussed that most FastF1 functionality interacts with F1 live-timing endpoints, while the Ergast/Jolpica interface is a separate case.

Because F1-RSAI is explicitly an AI/ML project, data-use terms must be reviewed before using upstream data for model training, validation or redistribution.

This is a project-level risk and will be tracked separately.

## 5.7 F1-RSAI role

**Classification: HIGH-VALUE ANALYSIS SOURCE / CONDITIONAL CORE SOURCE**

FastF1 is technically valuable, but its underlying data provenance and applicable upstream terms must be documented before it becomes a core training-data dependency.

---

# 6. OpenF1

## 6.1 Description

OpenF1 is an unofficial open-source API providing Formula 1 telemetry, timing and session data.

Its documentation states that historical data from **2023 onward** is available without authentication. Real-time data requires a paid subscription.

OpenF1 explicitly states that it is not associated with Formula 1 companies.

## 6.2 Relevant endpoints

OpenF1 currently documents endpoints covering:

* car data;
* laps;
* intervals;
* positions;
* stints;
* pit;
* weather;
* race control;
* sessions;
* drivers;
* team radio;
* overtakes;
* championship information.

## 6.3 Telemetry

Car telemetry is available at approximately **3.7 Hz** and includes variables such as:

* speed;
* throttle;
* brake;
* RPM;
* gear.

This makes OpenF1 potentially valuable for advanced vehicle-state and performance modeling.

## 6.4 Lap data

OpenF1 provides detailed lap information including:

* lap number;
* lap duration;
* sector durations;
* speed-trap measurements;
* pit-out indicator;
* mini-sector information.

## 6.5 Stints

Stint records include:

```text
compound
driver_number
stint_number
lap_start
lap_end
tyre_age_at_start
```

This maps closely to F1-RSAI's intended strategy representation.

## 6.6 Intervals

OpenF1 provides:

* gap to leader;
* interval to car ahead;
* timestamp;
* driver.

Interval data is updated at approximately four-second intervals during races.

This is potentially valuable for:

* traffic modeling;
* undercut/overcut analysis;
* competitor state;
* race-state reconstruction.

## 6.7 Pit data

OpenF1 provides pit-lane timing and pit-stop information.

The documented pit endpoint includes:

* lap number;
* lane duration;
* stop duration where available;
* timestamp.

The documentation currently states that stationary `stop_duration` is available from the 2024 United States Grand Prix onward.

This means we must distinguish:

```text
Pit-lane duration
≠
Stationary pit-stop duration
```

when constructing historical features.

## 6.8 Weather

OpenF1 provides track weather approximately every minute, including:

* air temperature;
* track temperature;
* humidity;
* pressure;
* rainfall;
* wind direction;
* wind speed.

This is particularly valuable because track temperature is directly relevant to tyre-performance modeling.

## 6.9 Race control

OpenF1 provides race-control information including:

* flags;
* Safety Car;
* session status;
* incidents;
* messages.

This is important for scenario modeling.

## 6.10 F1-RSAI role

**Classification: PRIMARY MODERN HIGH-GRANULARITY CANDIDATE**

OpenF1 is particularly attractive for the 2023+ portion of the project.

It should be evaluated through actual race-level tests before being declared the definitive source.

---

# 7. FIA Official Event Information

## 7.1 Description

The FIA provides official Formula 1 event and timing information.

Event pages can provide:

* official/provisional classifications;
* fastest laps;
* history charts;
* lap charts;
* lap analysis;
* maximum speeds;
* pit-stop summaries;
* sector analysis;
* race-control messages;
* weather reports;
* starting grids.

For some events, similar information is available for qualifying and practice sessions.

Archived events can also contain official timing information, although the FIA notes that some archived pages may not display perfectly.

## 7.2 Strengths

* official source;
* valuable for validation;
* useful for event-specific reconciliation;
* useful for official classifications;
* useful for validating timing and race-control information.

## 7.3 Limitations

The FIA interface is not being treated as the primary programmatic bulk-data API for F1-RSAI.

Extraction methods, document formats and event coverage need to be evaluated individually.

## 7.4 F1-RSAI role

**Classification: OFFICIAL VALIDATION / REFERENCE SOURCE**

The FIA should be used to validate important observations and resolve disagreements where practical.

---

# 8. Meteostat

## 8.1 Potential role

Meteostat may provide supplementary historical meteorological information.

Potential variables include:

* temperature;
* precipitation;
* wind;
* pressure;
* humidity.

## 8.2 Important limitation

Station-based weather observations do not necessarily represent actual track conditions.

Therefore:

```text
Nearby weather station
        ≠
F1 track weather
```

F1-RSAI should prefer F1-specific track weather where available.

Meteostat remains a **supplementary candidate**, not a core weather source at this stage.

## 8.3 F1-RSAI role

**Classification: SECONDARY / FALLBACK WEATHER SOURCE**

Use only if required after the primary weather-source audit.

---

# 9. Source-to-Requirement Matrix

| Requirement          |    Jolpica    | FastF1 | OpenF1 |       FIA       |
| -------------------- | :-----------: | :----: | :----: | :-------------: |
| Race metadata        |       ✅       |    ✅   |    ✅   |        ✅        |
| Circuit metadata     |       ✅       |    ✅   |    ✅   |        ✅        |
| Driver metadata      |       ✅       |    ✅   |    ✅   |        ✅        |
| Constructor metadata |       ✅       |    ✅   |   🟡   |        ✅        |
| Race results         |       ✅       |    ✅   |    ✅   |        ✅        |
| Grid                 |       ✅       |    ✅   |    ✅   |        ✅        |
| Lap times            |       🟡      |    ✅   |    ✅   |        ✅        |
| Sector times         |       🟡      |    ✅   |    ✅   |        ✅        |
| Tyre compound        |   ❌/limited   |    ✅   |    ✅   |        🟡       |
| Tyre age             |   ❌/limited   |    ✅   |    ✅   |        🟡       |
| Stints               |   ❌/limited   |    ✅   |    ✅   |        🟡       |
| Pit stops            |       ✅       |    ✅   |    ✅   |        ✅        |
| Pit-lane timing      |       🟡      |   🟡   |    ✅   |        🟡       |
| Position             |       🟡      |    ✅   |    ✅   |        ✅        |
| Gaps / intervals     |   ❌/limited   |    ✅   |    ✅   |        🟡       |
| Telemetry            |       ❌       |    ✅   |    ✅   |        🟡       |
| Weather              |       ❌       |    ✅   |    ✅   |        ✅        |
| Track status         |       ❌       |    ✅   |    ✅   |        ✅        |
| Safety Car / VSC     |       ❌       |    ✅   |    ✅   |        ✅        |
| Race control         |       ❌       |    ✅   |    ✅   |        ✅        |
| Historical breadth   | **Very high** | Modern |  2023+ | Event-dependent |
| Official source      |       ❌       |    ❌   |    ❌   |     **Yes**     |

Legend:

```text
✅ = directly useful / available
🟡 = partially available, coverage or schema requires verification
❌ = not available or not suitable for this requirement
```

This matrix is provisional and must be updated after empirical race-level testing.

---

# 10. Proposed Source Architecture

The current source architecture is:

```text
                    ┌─────────────────┐
                    │   JOLPICA-F1    │
                    │ Historical Core │
                    └────────┬────────┘
                             │
                             │
                    ┌────────▼────────┐
                    │     OPENF1      │
                    │ Modern Detailed │
                    │ Data (2023+)    │
                    └────────┬────────┘
                             │
                             │
                    ┌────────▼────────┐
                    │     FASTF1      │
                    │ Analysis /      │
                    │ Derived Access  │
                    └────────┬────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ RAW SOURCE LAYER    │
                  │ + PROVENANCE        │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ VALIDATION &        │
                  │ RECONCILIATION      │◄──── FIA
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ CANONICAL DATA MODEL│
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ PROCESSED DATA      │
                  └─────────────────────┘
```

This architecture is **provisional**.

The race-level empirical test may change the source hierarchy.

---

# 11. Canonical Entities

The initial canonical model should investigate the following entities:

```text
Race
Circuit
Driver
Constructor
Session
Lap
Stint
PitStop
WeatherObservation
RaceControlEvent
PositionObservation
IntervalObservation
TelemetryObservation
Result
```

Telemetry and high-frequency position/interval data should remain separate from the core `Lap` entity because of their substantially greater observation volume.

---

# 12. Provenance Requirements

Every imported dataset should retain enough information to answer:

```text
Where did this observation come from?
When was it retrieved?
What source version/API state produced it?
What transformations were applied?
Was it directly observed or derived?
```

At minimum, source-aware records should eventually support metadata equivalent to:

```text
source
source_endpoint
retrieval_timestamp
source_record_id
source_version
transformation_version
```

Where an observation is derived:

```text
raw_source
        ↓
transformation
        ↓
derived_value
```

the transformation must be documented.

---

# 13. Data Quality Principles

F1-RSAI will not automatically treat every source as ground truth.

Potential data-quality problems include:

* missing observations;
* duplicated observations;
* timestamp inconsistencies;
* conflicting records;
* inferred values;
* source-specific corrections;
* different definitions of the same variable;
* changes in availability across seasons.

FastF1 explicitly performs corrections and augmentation, making provenance particularly important.

Therefore:

> **Source disagreement is a data-quality signal, not something to silently overwrite.**

---

# 14. Licensing and Usage

F1-RSAI will distinguish:

```text
Software license
        ≠
Data license
        ≠
Upstream service terms
```

Examples:

* FastF1 software is MIT licensed.
* Jolpica has its own terms of use.
* OpenF1 is an unofficial project and has its own service conditions.
* FIA information is official FIA material.

Because F1-RSAI is an AI/ML research project, the applicable terms for data used in **training, validation, redistribution and publication** must be reviewed before those data are used for those purposes.

No assumption will be made that a Python library's open-source license automatically grants unrestricted rights to the underlying F1 data.

---

# 15. Current Decision

At the conclusion of this initial audit:

### Jolpica-F1

**Role:** Historical backbone

**Decision:** Proceed to empirical testing.

### OpenF1

**Role:** Modern high-granularity source

**Decision:** Proceed to empirical testing, particularly for 2023+.

### FastF1

**Role:** Rich F1 analysis interface / potential data source

**Decision:** Proceed to empirical testing, but retain explicit provenance and upstream-data-terms review.

### FIA

**Role:** Official validation/reference source

**Decision:** Use for validation and reconciliation tests.

### Meteostat

**Role:** Supplementary weather

**Decision:** Do not integrate yet.

---

# 16. Next Experiment — Representative Race Test

Before downloading large amounts of data, F1-RSAI will perform a controlled test using **one representative Grand Prix**.

The test should query:

```text
Jolpica
FastF1
OpenF1
FIA
```

for the same event where practical.

The comparison should measure:

### Coverage

* Does the race exist?
* Which sessions exist?
* Which drivers exist?

### Schema

* Which variables are returned?
* What are their names?
* What are their units?
* What are their types?

### Completeness

* missing values;
* missing laps;
* missing drivers;
* missing stints;
* missing pit data.

### Consistency

Compare:

* final classification;
* lap counts;
* lap times;
* pit stops;
* tyre/stint information;
* race-control events;
* weather.

### Temporal alignment

Determine whether timestamps can be reliably aligned across sources.

### Provenance

Determine whether values are:

```text
Directly observed
Derived
Corrected
Interpolated
Unknown
```

### Operational behavior

Measure:

* request latency;
* API response size;
* rate limits;
* caching requirements;
* failure behavior.

---

# 17. Definition of Done — Data Source Audit

Phase 1.1 will be considered complete when:

* [ ] Primary candidate sources are documented.
* [ ] Historical coverage is documented.
* [ ] Relevant variables are mapped.
* [ ] Source limitations are documented.
* [ ] Provenance requirements are defined.
* [ ] Licensing/usage considerations are recorded.
* [ ] Canonical entities are identified.
* [ ] Source-to-requirement mapping exists.
* [ ] One representative-race comparison has been performed.
* [ ] Source discrepancies have been documented.
* [ ] A preliminary source hierarchy has been justified.
* [ ] The canonical schema can be designed without relying on assumptions about unavailable data.

---

# 18. Current Status

```text
Phase 1.1 — Data Source Audit

Status:        IN PROGRESS

Completed:
    ✓ Candidate source identification
    ✓ Initial source comparison
    ✓ Requirement mapping
    ✓ Provenance principles
    ✓ Preliminary architecture
    ✓ Licensing/usage risk identification

Remaining:
    → Representative-race empirical test
    → Schema-level comparison
    → Coverage/missingness analysis
    → Source reconciliation
    → Final source selection
```

---

# 19. Principle

> **Do not build the model around data we have not verified.**

F1-RSAI's data architecture will be determined by the actual characteristics of the available data, not by the architecture we wish existed.
