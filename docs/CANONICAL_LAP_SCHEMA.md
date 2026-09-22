# Canonical Lap Schema

## Purpose

Define the canonical representation of lap-timing records used by F1-RSAI.

The canonical layer converts source-specific data into a stable internal representation while preserving source provenance and data-quality information.

This schema is specific to the F1-RSAI project and may evolve as additional sources are integrated.

---

## Source

Primary source for the initial implementation:

- Jolpica-F1 API
- Representative dataset: 2024 Japanese Grand Prix
- Endpoint: `2024/4/laps`

The canonical model must not assume that Jolpica is the only future source.

---

## Canonical Lap Record

Each canonical record represents one driver's observed lap timing for one race.

| Field | Type | Required | Unit / Format | Description |
|---|---|---:|---|---|
| `season` | integer | Yes | year | Championship season |
| `round` | integer | Yes | race round | Championship round |
| `driver_id` | string | Yes | canonical identifier | F1-RSAI driver identifier |
| `lap_number` | integer | Yes | lap | Observed lap number |
| `lap_time_seconds` | float | Yes* | seconds | Lap duration converted from source representation |
| `position` | integer | Yes* | ordinal | Driver's recorded position on that lap |
| `source` | string | Yes | identifier | Originating data source |
| `source_record_id` | string | Yes | stable string | Identifier for the source record |
| `retrieved_at` | datetime | Yes | ISO 8601 UTC | Time at which the source data was retrieved |
| `quality_flag` | string | Yes | enum | Data-quality classification |

`*` A field may be unavailable in the source. In that case, the canonical representation must preserve the missing value rather than fabricate one.

---

## Field Mapping: Jolpica → Canonical

### `season`

Source:

```text
MRData.RaceTable.season