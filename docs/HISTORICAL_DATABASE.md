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
