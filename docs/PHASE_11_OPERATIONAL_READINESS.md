# Phase 11 - Operational Readiness

## Purpose

Phase 11 advances the existing F1-RSAI Studio application
toward reproducible, bounded, locally operated research use.

This phase does not authorize production deployment,
live race operations, or unrestricted network exposure.

## Configuration and diagnostics

The dashboard supports TOML configuration, environment
overrides, explicit CLI overrides, configuration inspection,
structured operational logging, request correlation,
health reporting, and sanitized error recovery.

The read-only dashboard remains bound to 127.0.0.1.

## Historical archive operations

Historical acquisition supports explicit online mode,
snapshot-only reuse, resumable batch processing,
canonical validation and collection publication.

The validated offline reference is the 2024 Japanese Grand Prix,
with 20 drivers and 907 lap records.

Authenticated online acquisition remains deferred until
Formula 1 authorization services are available.

No synthetic data is presented as an actual historical race.

## Archive scalability

The historical catalog retains lightweight validated metadata.

Full canonical datasets are hydrated on demand.

Default retention limits are four decoded datasets and
64 MiB of canonical encoded-data equivalents.

The byte budget is a retention proxy, not a bound on
process memory or peak decoding memory.

Catalog requests discover new and removed files.
Individual race requests validate only the requested artifact.

Unsupported schema versions, invalid fingerprints and
unsafe filesystem entries are rejected.

## Computation caching

Historical replay journals, replay frames and counterfactual
results use bounded process-local single-flight caches.

Default cached entry limits:

- Replay journals: four.
- Replay frames: 64.
- Counterfactual evaluations: 32.

Distinct concurrent computation limits are two, four
and two respectively.

Identical requests share one calculation.

Calculation failures are not cached.

Ordinary dataset eviction does not invalidate derived
research results for the same verified content identity.

Archive corruption or removal invalidates derived caches.

Saturated computation categories return HTTP 503.

## Local transport security

The local HTTP service enforces:

- Loopback-only binding.
- Read-only resource access.
- Unambiguous local Host and Origin headers.
- Same-origin browser request restrictions.
- Rejection of ambiguous GET request body framing.
- Bounded concurrent connection workers.
- Existing socket inactivity timeout.
- Connection closure after responses.
- Existing Content Security Policy.
- Static path, MIME and filesystem validation.
- Rejection of linked and unsafe static files.
- Static and response size limits.
- Sanitized error handling.

The connection limit is 16 workers. Excess connections
are closed rather than creating additional worker threads.

Static assets are limited to 32 MiB.
Encoded HTTP responses are limited to 64 MiB.

These limits are not a total process memory guarantee.

The application is not a hardened public production server.
Local transport checks are not authentication or authorization.

Fingerprints establish content integrity, not source authenticity.

## Operational monitoring

GET /api/health retains the existing health contract.

GET /api/metrics provides process-local connection statistics,
archive residency, archive validation activity, cache statistics,
and uptime.

Metrics do not include credentials or absolute archive paths.

## Reproducibility

Run:

    python -m f1_rsai.dashboard.dashboard_operations manifest

The reproducibility fingerprint binds Python source and tests,
frontend source, configuration, compiled frontend assets,
dependency versions and validated archive provenance.

Timestamps and absolute race-data paths are excluded.

The fingerprint can change after rebuilding frontend assets,
changing dependencies or modifying source or archive evidence.

## Windows application operation

Launch the compiled application:

    launch_dashboard.cmd

Launch the standard research profile:

    launch_dashboard.cmd --profile standard

Use another local port:

    launch_dashboard.cmd --port 9000

Rebuild installed frontend dependencies:

    build_dashboard.cmd

If dependencies are missing, explicitly run:

    npm --prefix frontend ci

The launcher does not install dependencies or import
additional historical races.

## Historical imports

Offline reference reuse:

    python -m f1_rsai.dashboard.dashboard_library import --season 2024 --round 4 --mode snapshot_only

Inspect the historical catalog:

    python -m f1_rsai.dashboard.dashboard_library catalog

Online authenticated import is intentionally deferred.

## Acceptance verification

The final acceptance workflow executes:

- Ruff and Black checks.
- Strict Mypy checks.
- Python dependency checks.
- Frontend typechecking.
- Frontend lint.
- Existing frontend integration tests.
- Production frontend build.
- Full and production-only npm audits.
- Unfiltered Python regression.
- Real loopback compiled-application smoke test.
- Historical session and replay verification.
- Reference counterfactual verification.
- Read-only and origin policy verification.
- Reproducibility manifest generation.
- Git diff integrity checks.

The HTTP smoke test uses the validated Japanese GP reference.
It does not require fresh online acquisition.

## Measured development benchmarks

Phase 11.4.1 local historical replay benchmark:

- Cold replay: 0.1413321 seconds.
- Warm replay: 0.0014737 seconds.
- Results identical.
- Observed improvement: approximately 95.9x.

Phase 11.4.2 local archive catalog benchmark:

- Cold catalog: 0.261362 seconds.
- Warm catalog: 0.0013422 seconds.
- Catalogs identical.
- Observed improvement: approximately 194.7x.

These are individual measured request benchmarks,
not general application-wide performance guarantees.

## Remaining limitations

The historical archive remains limited by acquired source data.

High-frequency car telemetry and circuit geometry are not
present in the current canonical archive.

Historical availability delays remain explicit assumptions.

Counterfactual outcomes are research simulations and
are not actual historical results.

Authenticated online acquisition remains unverified.

Browser automation through Playwright is not installed.
The acceptance coverage combines frontend integration tests
with a real compiled-application HTTP smoke test.

The frontend design and user preferences remain unchanged.

Production deployment authorization remains false.

## Final Acceptance Results

<!-- PHASE11_ACCEPTANCE_BEGIN -->

- Full Python regression: 8271 passed, 10 skipped, 69 subtests passed in 1052.81s (0:17:32).
- Frontend regression: Tests  18 passed (18).
- Ruff: passed.
- Black: passed.
- Mypy: passed.
- Python dependency integrity: passed.
- Frontend typecheck: passed.
- Frontend lint: passed.
- Compiled frontend build: passed.
- Full npm dependency audit: passed.
- Production npm dependency audit: passed.
- Compiled application HTTP smoke test: passed.
- Historical reference replay: verified.
- Reference counterfactual: verified.
- Local transport security: verified.
- Reproducibility fingerprint: `2f6813250b70931d20b8aefb69ff39e243f3b4801a83a05549f60a6c3fff090b`.
- Git diff integrity: passed.
- Offline Phase 11 research readiness: accepted.
- Authenticated online acquisition: deferred; not verified.
- Production deployment authorization: false.

<!-- PHASE11_ACCEPTANCE_END -->
