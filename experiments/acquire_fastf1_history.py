from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import monotonic

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    BatchFailurePolicy,
    ExistingSnapshotPolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_finalize import finalize_batch
from f1_rsai.data.fastf1_batch_manifest_store import (
    FastF1BatchManifestStore,
)
from f1_rsai.data.fastf1_batch_planner import FastF1BatchPlanner
from f1_rsai.data.fastf1_batch_result import (
    FastF1BatchProgress,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_batch_resume import (
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIRECTORY = PROJECT_ROOT / "data" / "raw" / "fastf1"

CACHE_DIRECTORY = PROJECT_ROOT / "data" / "cache" / "fastf1"

CHECKPOINT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "fastf1" / "checkpoints" / "historical_2023_2024"
)

MANIFEST_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "fastf1" / "batch_manifests"

SEASON_RACE_COUNTS = {
    2023: 22,
    2024: 24,
}


def build_request() -> FastF1BatchRequest:
    races = tuple(
        FastF1SessionRequest(
            season,
            round_number,
        )
        for season, count in sorted(SEASON_RACE_COUNTS.items())
        for round_number in range(
            1,
            count + 1,
        )
    )

    return FastF1BatchRequest(races=races)


def build_config(
    mode: AcquisitionMode,
) -> FastF1BatchConfig:
    return FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            mode=mode,
            raw_dir=RAW_DIRECTORY,
            cache_dir=CACHE_DIRECTORY,
            lock_timeout_seconds=60,
        ),
        existing_snapshot_policy=(ExistingSnapshotPolicy.REUSE),
        failure_policy=(BatchFailurePolicy.CONTINUE),
        minimum_interval_seconds=2,
        rate_limit_cooldown_seconds=60,
    )


def report_progress(
    progress: FastF1BatchProgress,
    outcome: FastF1BatchRaceResult,
) -> None:
    request = outcome.request

    failure = f" | failure={outcome.failure_kind.value}" if outcome.failure_kind is not None else ""

    print(
        f"[{progress.completed:02d}/{progress.total:02d}] "
        f"{request.season} "
        f"Round {request.round:02d} "
        f"| {outcome.status.value.upper()} "
        f"| {outcome.elapsed_seconds:.2f}s "
        f"| coverage={progress.coverage_fraction:.1%}"
        f"{failure}",
        flush=True,
    )


def print_plan(
    request: FastF1BatchRequest,
    config: FastF1BatchConfig,
) -> None:
    planner = FastF1BatchPlanner(config)

    plan = planner.build(request)

    counts: dict[str, int] = {}

    print("\nACQUISITION PLAN")
    print("=" * 70)

    for item in plan.items:
        action = item.action.value

        counts[action] = counts.get(action, 0) + 1

        print(f"{item.request.season} " f"Round {item.request.round:02d} " f"| {action.upper()}")

    print("=" * 70)

    print(f"Requested races: {len(request.races)}")

    for action, count in sorted(counts.items()):
        print(f"{action.capitalize()}: {count}")


def execute_batch(
    request: FastF1BatchRequest,
    config: FastF1BatchConfig,
) -> int:
    executor = FastF1ResumableBatchExecutor(
        config,
        checkpoint_dir=CHECKPOINT_DIRECTORY,
    )

    checkpoint = executor.checkpoint_for(request)

    print("\nHISTORICAL ACQUISITION")
    print("=" * 70)

    print(f"Mode: {config.acquisition.mode.value}")

    print(f"Checkpoint: {checkpoint.database_path}")

    print(f"Requested races: {len(request.races)}")

    print("Press Ctrl+C to interrupt safely.")

    print("=" * 70)

    started = monotonic()

    result = executor.execute(
        request,
        progress_callback=report_progress,
    )

    store = FastF1BatchManifestStore(MANIFEST_DIRECTORY)

    manifest, path = finalize_batch(
        result,
        checkpoint,
        store,
    )

    elapsed = monotonic() - started

    print("\nFINAL ACQUISITION SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            manifest.coverage_payload(),
            indent=2,
        )
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")

    print(f"Manifest: {path}")

    print(f"Manifest fingerprint: {manifest.fingerprint}")

    print(f"Dataset fingerprint: {manifest.dataset_fingerprint}")

    if not manifest.complete_success:
        print("\nUNSUCCESSFUL RACES")

        for entry in manifest.entries:
            if entry.successful:
                continue

            failure = entry.failure_kind.value if entry.failure_kind is not None else "-"

            print(
                f"{entry.request.season} "
                f"Round {entry.request.round:02d} "
                f"| {entry.status.value} "
                f"| {failure}"
            )

        print("\nBatch incomplete. Rerun the same command " "to resume unsuccessful races.")

        return 2

    print("\nPASS: All requested races are available " "with verified snapshot provenance.")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=("Acquire the complete 2023 and 2024 " "FastF1 historical dataset.")
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Enable actual acquisition.",
    )

    parser.add_argument(
        "--snapshot-only",
        action="store_true",
        help="Disable provider access.",
    )

    arguments = parser.parse_args()

    mode = AcquisitionMode.SNAPSHOT_ONLY if arguments.snapshot_only else AcquisitionMode.ONLINE

    request = build_request()

    config = build_config(mode)

    print(f"Raw directory: {RAW_DIRECTORY}")

    print(f"Cache directory: {CACHE_DIRECTORY}")

    print_plan(
        request,
        config,
    )

    if not arguments.execute:
        print("\nPlanning only. No provider requests made.")

        return 0

    try:
        return execute_batch(
            request,
            config,
        )

    except KeyboardInterrupt:
        print("\nAcquisition interrupted. " "Committed checkpoint state is preserved.")

        print("Rerun the same command to resume.")

        return 130


if __name__ == "__main__":
    sys.exit(main())
