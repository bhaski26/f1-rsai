# F1-RSAI Central Historical Database

## Source

The historical database uses Jolpica-F1's official delayed CSV dumps.

Source:
https://github.com/jolpica/jolpica-f1

Dataset terms:
https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md

Data license:
CC BY-NC-SA 4.0
https://creativecommons.org/licenses/by-nc-sa/4.0/

The initial public database is intended for non-commercial research
and educational use. Normalized historical data retains appropriate
source attribution and data licensing.

## Architecture

- Supabase PostgreSQL persistent historical storage.
- Versioned race snapshots linked to official source-dump SHA-256.
- Server-side historical API functions.
- Public read-only access with row-level security.
- Staged imports inaccessible to public readers.
- Atomic archive activation after coverage verification.
- Existing active data preserved until the next import passes.

## Credentials

Vercel uses SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY.

The future GitHub Actions importer uses SUPABASE_URL and
SUPABASE_SECRET_KEY.

Never expose secret database credentials through Git, frontend
environment variables, API responses, or application logs.

## Historical coverage

Recorded results and schedules extend to 1950.

Lap and pit-stop coverage varies by historical era and source.

Jolpica does not establish modern car telemetry, tyre compounds,
weather samples, measured historical availability, or causal replay.
Unavailable capabilities remain explicitly disabled.

FastF1 integration is a separate data-acquisition milestone,
subject to applicable upstream authorization and data-use terms.

## Database acquisition verification

The probe downloads the official delayed CSV dump, independently
verifies its published size and SHA-256, reports actual CSV schemas,
and automatically removes temporary files.

It does not import or publish the dataset.

Operational race strategy deployment authorization remains false.

## Automated historical database synchronization

The GitHub Actions workflow downloads the official delayed
Jolpica CSV export, verifies its published SHA-256 and byte size,
and normalizes completed race sessions into a versioned Supabase
snapshot.

The database activation transaction compares independent source
record counts against staged race, result, numbered lap and pit-stop
records. Public readers cannot access staging snapshots.

Unnumbered historical lap records are retained separately.
Missing car numbers, scheduled distances, compounds, weather,
sector timing and event timestamps remain unknown or unavailable.

The archive does not claim measured causal replay or calibrated
historical counterfactual strategy capability from Jolpica alone.

The original recorded result time is preserved without assuming
that every non-winning result time is a gap to the winner.

Older snapshots are pruned after successful activation, retaining
the active snapshot and one previously activated snapshot.
The database size and hosting quotas must be monitored.

### Operation

* Workflow: Historical Database Synchronization
* Manual execution: GitHub Actions workflow dispatch
* Automatic execution: weekly, Monday at 04:23 UTC
* Database writes: GitHub Actions secret key
* Public queries: Vercel publishable key
* Public data source: Jolpica-F1
* Data license: CC BY-NC-SA 4.0
* Upstream access: delayed noncommercial database dumps
* FastF1 acquisition: not performed
* Local Python deployment server: not required

This integration initially publishes Grand Prix race sessions and
their associated drivers, constructors, classifications, available
lap records and pit stops. Separate championship tables, qualifying
sessions, sprint sessions and penalties are not yet exposed as
dedicated historical workspaces.

Public acceptance remains pending until the real database import
and public deployment checks succeed.

Source: https://github.com/jolpica/jolpica-f1

License: https://creativecommons.org/licenses/by-nc-sa/4.0/
