# F1-RSAI v1.0.0 — Hosted Research Release

## Release scope

The hosted application is a read-only research preview.

The existing React and TypeScript workstation is preserved.
The Python research engine generates verified synthetic evidence
during the Vercel build.

The deployed runtime uses Node.js functions to provide catalog
and decision-frame endpoints. It does not require a local
Python process or a continuously running research server.

## Historical data

The public historical archive is initially empty.

No local canonical archive, authentication material, provider
credentials, or private historical records are exported.

Historical race ingestion, persistent archives, and fresh
historical counterfactual computation remain subsequent
development milestones.

## Deployment

- GitHub production branch: main
- Framework: Vite
- Root directory: frontend
- Output directory: dist
- Node.js version: 24.x
- Include source files outside the root directory: enabled
- Build and installation commands: frontend/vercel.json

The cloud build generates the synthetic release snapshot,
verifies API behavior, checks frontend types and linting,
runs frontend tests, audits dependencies, and builds the UI.

## Integrity and limitations

All published decision frames derive from the verified
synthetic research engine. Requested cutoffs select the most
recent available decision without introducing future evidence.

The snapshot is protected by a SHA-256 integrity check.

Hosted simulation evidence is precomputed rather than
recalculated for every browser request.

Operational deployment authorization remains false.

## Final Acceptance Results

- Release version: 1.0.0.
- Public URL: https://f1-rsai.vercel.app.
- Verified application commit: 3d104e0.
- Vercel cloud build: passed.
- Public endpoint verification: passed.
- Synthetic drivers verified: 4.
- Decision frames verified: 12.
- Snapshot SHA-256: 8e3534252a6d90179daabcc3db4b66eaef45249cb28162896c718ec216ff0143.
- Historical archive: not published.
- Local Python server required: false.
- Operational deployment authorization: false.
- Release status: accepted as a public research preview.
