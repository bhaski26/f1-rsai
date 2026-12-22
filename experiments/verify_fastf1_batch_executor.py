from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_executor import FastF1BatchExecutor
from f1_rsai.data.fastf1_batch_result import (
    FastF1BatchProgress,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)


def report_progress(
    progress: FastF1BatchProgress,
    outcome: FastF1BatchRaceResult,
) -> None:
    print(
        f"[{progress.completed}/{progress.total}] "
        f"{outcome.request.season}/"
        f"{outcome.request.round:02d} | "
        f"{outcome.status.value.upper()} | "
        f"{outcome.elapsed_seconds:.3f}s"
    )


def main() -> None:
    config = FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            mode=AcquisitionMode.SNAPSHOT_ONLY,
        )
    )

    request = FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2023, 1),
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2024, 5),
        )
    )

    executor = FastF1BatchExecutor(config)

    print("=" * 65)
    print("FASTF1 OFFLINE BATCH EXECUTION")
    print("=" * 65)

    result = executor.execute(
        request,
        progress_callback=report_progress,
    )

    print()
    print("Requested:", request.race_count)
    print("Acquired:", result.acquired_count)
    print("Reused:", result.reused_count)
    print("Missing:", result.missing_count)
    print("Failed:", result.failed_count)
    print("Skipped:", result.skipped_count)
    print(
        "Coverage:",
        f"{result.coverage_fraction:.2%}",
    )

    assert result.acquired_count == 0
    assert result.reused_count == 1
    assert result.missing_count == 2
    assert result.failed_count == 0
    assert result.skipped_count == 0

    assert result.progress.completion_fraction == 1.0

    print()
    print("OFFLINE BATCH EXECUTION: PASS")


if __name__ == "__main__":
    main()
