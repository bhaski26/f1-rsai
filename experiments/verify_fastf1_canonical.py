from __future__ import annotations

import json
from pathlib import Path

from f1_rsai.data.fastf1_canonical import FastF1CanonicalTransformer
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_publication_identity import FastF1PublicationIdentity
from f1_rsai.data.fastf1_snapshot_catalog import FastF1SnapshotCatalog

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fastf1"


def main() -> None:
    print("=" * 70)
    print("FASTF1 CANONICAL TRANSFORMATION")
    print("=" * 70)
    print("Execution mode: offline snapshot")
    print("Network access required: no")
    print("Authentication required: no")
    print(f"Raw directory: {RAW_DIR}")

    catalog = FastF1SnapshotCatalog(RAW_DIR)

    reference = catalog.select(2024, 4)

    identity = FastF1PublicationIdentity.from_directory(reference.directory)

    print()
    print(f"Snapshot: {reference.directory}")
    print(f"Manifest SHA256: {identity.manifest_sha256}")

    offline = FastF1OfflineClient(RAW_DIR)

    replay = offline.replay(reference)
    data = replay.data

    identity.verify(reference.directory)

    transformer = FastF1CanonicalTransformer(
        season=data.request.season,
        round_number=data.request.round,
        retrieved_at=data.retrieved_at,
        provider_version=data.provider_version,
        manifest_sha256=identity.manifest_sha256,
    )

    dataset = transformer.transform(
        event_name=data.event_name,
        session_name=data.session_name,
        session_date=data.session_date,
        laps=data.laps,
        weather=data.weather,
        race_control_messages=data.race_control_messages,
        results=data.results,
    )

    identity.verify(reference.directory)

    print()
    print("RAW TABLE COVERAGE")
    print("-" * 70)

    print(f"Laps: {len(data.laps)}")
    print(f"Weather: {len(data.weather)}")
    print("Race control messages: " f"{len(data.race_control_messages)}")
    print(f"Results: {len(data.results)}")

    print()
    print("CANONICAL COVERAGE")
    print("-" * 70)

    print(
        json.dumps(
            dataset.coverage_summary(),
            indent=2,
            sort_keys=True,
        )
    )

    checks = {
        "lap row preservation": (dataset.lap_count == len(data.laps)),
        "weather row preservation": (len(dataset.weather) == len(data.weather)),
        "race control row preservation": (
            len(dataset.race_control_events) == len(data.race_control_messages)
        ),
        "result row preservation": (len(dataset.results) == len(data.results)),
        "driver inventory populated": (dataset.driver_count > 0),
        "tyre stints populated": (len(dataset.tyre_stints) > 0),
        "pit stops populated": (len(dataset.pit_stops) > 0),
        "session identity": (dataset.session.session_key == "2024_4_race"),
        "manifest provenance": all(
            record.provenance.snapshot_manifest_sha256 == identity.manifest_sha256
            for record in dataset.records
        ),
        "canonical serialization": (
            type(dataset).model_validate_json(dataset.model_dump_json()) == dataset
        ),
    }

    print()
    print("VERIFICATION")
    print("-" * 70)

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"{status} | {name}")

    passed_count = sum(checks.values())

    print("-" * 70)
    print(f"Passed: {passed_count}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)

    print("CANONICAL TRANSFORMATION: PASS")


if __name__ == "__main__":
    main()
