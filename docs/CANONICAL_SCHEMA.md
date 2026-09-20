# F1-RSAI — Canonical Data Schema

**Project:** F1-RSAI — F1 Race Strategy AI
**Document:** Canonical Data Schema
**Version:** 1.0
**Status:** Foundation Specification

---

## 1. Purpose

This document defines the canonical data model used by F1-RSAI after source ingestion and validation.

The canonical schema provides a source-independent representation of Formula 1 race data that can support:

* historical analysis
* tyre degradation modelling
* lap-time modelling
* race simulation
* strategy enumeration
* Monte Carlo simulation
* strategy optimization
* uncertainty analysis
* machine-learning experiments
* real-time decision-support research

The schema is intentionally separated from individual upstream APIs.

F1-RSAI must not allow the structure of one data provider to dictate the internal representation of the project.

---

# 2. Data Architecture

F1-RSAI follows this data flow:

```text
External Sources
      │
      ▼
Raw Source Data
      │
      ▼
Validation / Reconciliation
      │
      ▼
Canonical Data Model
      │
      ▼
Derived Features
      │
      ├──────────────► ML datasets
      │
      ├──────────────► Race simulator
      │
      └──────────────► Strategy optimizer
```

The layers have different responsibilities.

### Raw Source Data

Contains data as received from an external provider.

Examples:

* Jolpica API response
* OpenF1 API response
* FIA/F1 reference data
* FastF1-derived records

Raw data must preserve source provenance.

### Canonical Data

Contains normalized, source-independent records.

Example:

```text
compound = "MEDIUM"
```

rather than preserving provider-specific representations.

### Derived Features

Contains variables calculated by F1-RSAI.

Examples:

```text
stint_lap_number
rolling_lap_time
estimated_fuel_load
degradation_estimate
race_phase
traffic_indicator
```

Derived features must never be confused with observed measurements.

---

# 3. Design Principles

The canonical schema follows these principles.

## 3.1 Source independence

Canonical entities must not depend on a particular provider's naming conventions.

## 3.2 Provenance preservation

Every externally sourced observation must be traceable to its source.

## 3.3 Temporal integrity

A record must preserve the time at which the observation occurred.

Future information must not be introduced into a historical decision state.

## 3.4 Observed vs derived separation

Observed measurements and F1-RSAI calculations must remain distinguishable.

## 3.5 Nullability over fabrication

If a source does not provide a value, the value must remain null.

F1-RSAI must never fabricate missing measurements.

## 3.6 Stable identifiers

Internal identifiers should remain stable even if an upstream provider changes its identifiers.

## 3.7 Extensibility

The schema must allow additional sources and entities to be introduced without redesigning the entire model.

---

# 4. Entity Relationship Overview

The core relationships are:

```text
Race ─────────────── Circuit
 │
 ├── Session
 │      │
 │      ├── Lap
 │      ├── Stint
 │      ├── PitStop
 │      ├── PositionObservation
 │      ├── IntervalObservation
 │      ├── WeatherObservation
 │      ├── RaceControlEvent
 │      └── TelemetryObservation
 │
 └── Result
          │
          ├── Driver
          └── Constructor
```

Driver and constructor information is referenced rather than duplicated across every observation.

---

# 5. Race

Represents a Formula 1 Grand Prix event.

### Required fields

| Field        | Type    | Description                      |
| ------------ | ------- | -------------------------------- |
| `race_id`    | string  | F1-RSAI internal race identifier |
| `season`     | integer | Championship season              |
| `round`      | integer | Championship round               |
| `race_name`  | string  | Canonical race name              |
| `circuit_id` | string  | Reference to Circuit             |
| `race_date`  | date    | Official race date               |

### Optional fields

| Field                | Type    | Description                           |
| -------------------- | ------- | ------------------------------------- |
| `official_race_name` | string  | Name reported by source               |
| `scheduled_laps`     | integer | Scheduled race distance               |
| `race_distance_km`   | float   | Official race distance when available |
| `country`            | string  | Race country                          |
| `local_timezone`     | string  | Circuit-local timezone                |

### Example

```text
race_id = "2024_04_JPN"
season = 2024
round = 4
race_name = "Japanese Grand Prix"
circuit_id = "suzuka"
scheduled_laps = 53
```

---

# 6. Circuit

Represents a racing circuit.

| Field               | Type         | Description              |
| ------------------- | ------------ | ------------------------ |
| `circuit_id`        | string       | Internal identifier      |
| `canonical_name`    | string       | Canonical circuit name   |
| `country`           | string       | Country                  |
| `city`              | string       | City/location            |
| `latitude`          | float        | Geographic latitude      |
| `longitude`         | float        | Geographic longitude     |
| `elevation_m`       | float/null   | Elevation when available |
| `track_length_km`   | float/null   | Circuit length           |
| `number_of_corners` | integer/null | Number of corners        |

Circuit-specific metadata should be versioned when historical configurations differ.

---

# 7. Driver

Represents a driver.

| Field           | Type         | Description          |
| --------------- | ------------ | -------------------- |
| `driver_id`     | string       | Internal identifier  |
| `driver_code`   | string/null  | Canonical short code |
| `driver_number` | integer/null | Race number          |
| `full_name`     | string       | Driver name          |
| `nationality`   | string/null  | Nationality          |
| `date_of_birth` | date/null    | Date of birth        |

Historical driver-team relationships must not be stored solely as permanent attributes of the driver.

They belong to race/session-specific records.

---

# 8. Constructor

Represents a Formula 1 constructor/team.

| Field            | Type        | Description                |
| ---------------- | ----------- | -------------------------- |
| `constructor_id` | string      | Internal identifier        |
| `canonical_name` | string      | Canonical constructor name |
| `short_name`     | string/null | Short display name         |
| `nationality`    | string/null | Constructor nationality    |

Constructor naming must account for historical changes.

---

# 9. Session

Represents an individual competitive session.

Examples:

```text
Practice 1
Practice 2
Practice 3
Qualifying
Sprint
Race
```

| Field               | Type          | Description                           |
| ------------------- | ------------- | ------------------------------------- |
| `session_id`        | string        | Internal identifier                   |
| `race_id`           | string        | Parent race                           |
| `session_type`      | enum          | Practice / Qualifying / Sprint / Race |
| `session_name`      | string        | Human-readable name                   |
| `session_date`      | datetime      | Session start/reference time          |
| `session_end`       | datetime/null | Session end                           |
| `source_session_id` | string/null   | Provider-specific identifier          |

A session is the parent entity for most time-series observations.

---

# 10. Result

Represents a driver's official session result.

For the race, this includes final classification.

| Field                | Type         | Description                   |
| -------------------- | ------------ | ----------------------------- |
| `result_id`          | string       | Internal identifier           |
| `session_id`         | string       | Parent session                |
| `driver_id`          | string       | Driver                        |
| `constructor_id`     | string       | Constructor                   |
| `grid_position`      | integer/null | Starting grid position        |
| `finish_position`    | integer/null | Classified finishing position |
| `points`             | float/null   | Championship points           |
| `laps_completed`     | integer/null | Completed laps                |
| `status`             | string/null  | Official result status        |
| `total_time_s`       | float/null   | Total race time               |
| `fastest_lap_number` | integer/null | Fastest lap number            |
| `fastest_lap_time_s` | float/null   | Fastest lap time              |

Classification must remain distinct from physical race position observations.

---

# 11. Lap

Represents a driver's lap-level observation.

This is one of the most important entities for F1-RSAI.

| Field            | Type          | Description         |
| ---------------- | ------------- | ------------------- |
| `lap_id`         | string        | Internal identifier |
| `session_id`     | string        | Session             |
| `driver_id`      | string        | Driver              |
| `lap_number`     | integer       | Lap number          |
| `lap_start_time` | datetime/null | Lap start timestamp |
| `lap_end_time`   | datetime/null | Lap end timestamp   |
| `lap_duration_s` | float/null    | Lap duration        |
| `sector_1_s`     | float/null    | Sector 1 duration   |
| `sector_2_s`     | float/null    | Sector 2 duration   |
| `sector_3_s`     | float/null    | Sector 3 duration   |
| `is_pit_in_lap`  | boolean/null  | Pit-entry indicator |
| `is_pit_out_lap` | boolean/null  | Pit-exit indicator  |

### Important rule

`lap_duration_s` is an observed value.

It must not automatically be interpreted as representative race pace.

Potential confounders include:

* traffic
* safety car
* yellow flags
* weather
* pit entry/exit
* damage
* driver management
* race control events

These factors should be modelled or filtered explicitly during later analysis.

---

# 12. Stint

Represents a continuous period on one tyre set.

| Field               | Type         | Description             |
| ------------------- | ------------ | ----------------------- |
| `stint_id`          | string       | Internal identifier     |
| `session_id`        | string       | Session                 |
| `driver_id`         | string       | Driver                  |
| `stint_number`      | integer      | Sequential stint number |
| `compound`          | enum/string  | Tyre compound           |
| `lap_start`         | integer      | Starting lap            |
| `lap_end`           | integer/null | Ending lap              |
| `tyre_age_at_start` | integer/null | Tyre age at stint start |
| `tyre_age_at_end`   | integer/null | Tyre age at stint end   |
| `source_stint_id`   | string/null  | Provider identifier     |

### Compound normalization

F1-RSAI should use canonical compound labels such as:

```text
SOFT
MEDIUM
HARD
INTERMEDIATE
WET
UNKNOWN
```

Provider-specific labels must be mapped during normalization.

Compound mappings must be versioned because tyre naming and regulations can change across seasons.

---

# 13. PitStop

Represents a pit-stop event.

| Field                | Type          | Description                  |
| -------------------- | ------------- | ---------------------------- |
| `pit_stop_id`        | string        | Internal identifier          |
| `session_id`         | string        | Session                      |
| `driver_id`          | string        | Driver                       |
| `stop_number`        | integer       | Sequential stop number       |
| `lap_number`         | integer       | Pit-stop lap                 |
| `pit_entry_time`     | datetime/null | Pit-entry timestamp          |
| `pit_exit_time`      | datetime/null | Pit-exit timestamp           |
| `lane_duration_s`    | float/null    | Time spent in pit lane       |
| `stop_duration_s`    | float/null    | Stationary pit-stop duration |
| `source_pit_stop_id` | string/null   | Provider identifier          |

`lane_duration_s` and `stop_duration_s` must not be treated as interchangeable.

---

# 14. WeatherObservation

Represents a weather measurement at a point in time.

| Field                 | Type         | Description          |
| --------------------- | ------------ | -------------------- |
| `weather_id`          | string       | Internal identifier  |
| `session_id`          | string       | Session              |
| `timestamp`           | datetime     | Observation time     |
| `air_temperature_c`   | float/null   | Air temperature      |
| `track_temperature_c` | float/null   | Track temperature    |
| `humidity_pct`        | float/null   | Relative humidity    |
| `pressure_hpa`        | float/null   | Atmospheric pressure |
| `rainfall`            | boolean/null | Rain indicator       |
| `wind_direction_deg`  | float/null   | Wind direction       |
| `wind_speed_mps`      | float/null   | Wind speed           |

Weather observations must retain timestamps so that they can be aligned with race state.

---

# 15. RaceControlEvent

Represents an event affecting race conditions or interpretation.

Examples:

```text
SAFETY_CAR
VIRTUAL_SAFETY_CAR
RED_FLAG
YELLOW_FLAG
GREEN_FLAG
CHEQUERED_FLAG
TRACK_STATUS_CHANGE
```

| Field             | Type         | Description         |
| ----------------- | ------------ | ------------------- |
| `event_id`        | string       | Internal identifier |
| `session_id`      | string       | Session             |
| `timestamp`       | datetime     | Event timestamp     |
| `lap_number`      | integer/null | Associated lap      |
| `event_type`      | string       | Event category      |
| `description`     | string/null  | Source description  |
| `driver_id`       | string/null  | Associated driver   |
| `source_event_id` | string/null  | Provider identifier |

---

# 16. PositionObservation

Represents a driver's observed race position at a point in time.

| Field                     | Type         | Description         |
| ------------------------- | ------------ | ------------------- |
| `position_observation_id` | string       | Internal identifier |
| `session_id`              | string       | Session             |
| `driver_id`               | string       | Driver              |
| `timestamp`               | datetime     | Observation time    |
| `lap_number`              | integer/null | Current lap         |
| `position`                | integer      | Race position       |

This should remain separate from official `Result`.

A driver can occupy P3 at several points during a race but finish P7.

---

# 17. IntervalObservation

Represents relative race gaps.

| Field                     | Type         | Description         |
| ------------------------- | ------------ | ------------------- |
| `interval_observation_id` | string       | Internal identifier |
| `session_id`              | string       | Session             |
| `driver_id`               | string       | Driver              |
| `timestamp`               | datetime     | Observation time    |
| `lap_number`              | integer/null | Current lap         |
| `interval_to_ahead_s`     | float/null   | Gap to car ahead    |
| `gap_to_leader_s`         | float/null   | Gap to leader       |

Missing/unknown interval values must remain null rather than being converted to zero.

---

# 18. TelemetryObservation

High-frequency telemetry is deliberately separated from the main lap table.

| Field          | Type         | Description         |
| -------------- | ------------ | ------------------- |
| `telemetry_id` | string       | Internal identifier |
| `session_id`   | string       | Session             |
| `driver_id`    | string       | Driver              |
| `timestamp`    | datetime     | Observation time    |
| `speed_kmh`    | float/null   | Speed               |
| `rpm`          | float/null   | Engine RPM          |
| `gear`         | integer/null | Gear                |
| `throttle_pct` | float/null   | Throttle            |
| `brake_pct`    | float/null   | Brake               |
| `drs_active`   | boolean/null | DRS state           |

The telemetry schema is intentionally extensible because high-frequency sources can contain substantially more signals.

Telemetry should not be loaded into ordinary analytical tables unnecessarily.

---

# 19. Provenance

Every canonical record derived from an external source must preserve provenance.

Minimum provenance fields:

| Field                    | Description                             |
| ------------------------ | --------------------------------------- |
| `source`                 | Source/provider name                    |
| `source_record_id`       | Original provider identifier            |
| `retrieved_at`           | Time F1-RSAI retrieved the record       |
| `source_timestamp`       | Original observation timestamp          |
| `transformation_version` | Version of normalization/transformation |
| `quality_flag`           | Data-quality state                      |

Possible sources include:

```text
jolpica
openf1
fia
formula1
fastf1
meteostat
```

---

# 20. Data Quality Flags

F1-RSAI should support explicit quality states.

Recommended initial values:

```text
VALID
MISSING
SUSPECT
CONFLICTING
DERIVED
INTERPOLATED
UNAVAILABLE
```

A quality flag must describe the state of the data, not silently modify it.

For example:

```text
lap_duration_s = null
quality_flag = UNAVAILABLE
```

is preferable to:

```text
lap_duration_s = 90.0
```

when no valid observation exists.

---

# 21. Raw vs Canonical vs Derived

The distinction must remain explicit.

### Raw

```text
OpenF1 response
Jolpica JSON
FIA source record
```

### Canonical

```text
lap_duration_s
compound
tyre_age_at_start
pit_stop.lap_number
track_temperature_c
```

### Derived

```text
stint_lap_number
rolling_lap_time
degradation_rate
estimated_fuel_load
traffic_indicator
race_phase
tyre_performance_delta
```

Derived variables must include their transformation logic and version.

---

# 22. Decision-Time Data Rule

F1-RSAI is a strategy decision-support system.

Therefore, every feature used to make a simulated decision must satisfy:

```text
feature_timestamp <= decision_timestamp
```

unless the feature is explicitly identified as a forecast.

For example, at Lap 20:

### Allowed

```text
Laps 1–20
Current tyre
Current tyre age
Current position
Current gaps
Observed weather
Previously observed degradation
Forecast weather
```

### Not allowed

```text
Lap 21+ lap times
Actual future pit stop
Final race position
Future observed weather
Actual future tyre degradation
```

unless the system is explicitly running an offline hindsight experiment.

This rule is fundamental to preventing temporal leakage.

---

# 23. Derived Feature Layer

Derived features will not be permanently embedded into the canonical observation tables.

Instead:

```text
canonical/
       ↓
feature engineering
       ↓
feature datasets
```

Examples include:

### Tyre features

```text
stint_lap_number
tyre_age
compound
compound_age_interaction
```

### Pace features

```text
rolling_lap_time
sector_delta
pace_delta_to_reference
```

### Race-state features

```text
position
gap_ahead
gap_behind
laps_remaining
race_phase
```

### Environmental features

```text
track_temperature
air_temperature
rainfall_state
```

### Strategic features

```text
pit_window
estimated_pit_loss
competitor_pit_probability
```

These features should be generated reproducibly rather than manually inserted into raw data.

---

# 24. Temporal Keys

Time-series entities should use timestamps where available.

Where timestamp precision is unavailable, the following hierarchy may be used:

```text
timestamp
    ↓
lap_number
    ↓
session-relative ordering
```

The system must document the temporal precision of each source.

---

# 25. Historical Identity

F1-RSAI must not assume that names and identifiers remain constant across seasons.

Examples of changing entities include:

* constructors
* circuit names
* driver numbers
* tyre regulations
* session formats
* team naming conventions

Canonical identifiers therefore require explicit mapping tables.

---

# 26. Schema Evolution

The schema is versioned.

Example:

```text
v1.0
v1.1
v2.0
```

Breaking changes require a major version increment.

New optional fields should normally use a minor version increment.

Any transformation that changes the meaning of an existing field must be documented.

---

# 27. Initial Implementation Priority

The first implementation should prioritize:

```text
1. Race
2. Circuit
3. Driver
4. Constructor
5. Session
6. Result
7. Lap
8. Stint
9. PitStop
10. WeatherObservation
11. RaceControlEvent
12. PositionObservation
13. IntervalObservation
14. TelemetryObservation
```

However, ingestion does not need to implement every entity simultaneously.

The first ingestion milestone should focus on:

```text
Race
Driver
Constructor
Result
Lap
Stint
PitStop
```

Weather and race-state observations can follow after the core historical pipeline is validated.

---

# 28. Schema Status

**Status:** Version 1.0 — Foundation specification

This schema is intentionally subject to revision after implementation against real source data.

Schema changes must be driven by observed source requirements and documented limitations rather than assumptions about provider APIs.

---

# 29. Next Step

The next implementation milestone is:

```text
SOURCE APIs
    ↓
RAW INGESTION
    ↓
VALIDATION
    ↓
CANONICAL NORMALIZATION
    ↓
PARQUET / DATABASE
```

Before implementing this pipeline, F1-RSAI should perform a small ingestion test using the 2024 Japanese Grand Prix.

The test should verify:

1. API retrieval
2. Raw-data preservation
3. Source provenance
4. Schema mapping
5. Missing-value handling
6. Identifier normalization
7. Duplicate detection
8. Basic cross-source validation

Only after this succeeds should bulk historical ingestion begin.
