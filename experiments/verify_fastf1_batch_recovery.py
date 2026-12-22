from pathlib import Path
from tempfile import TemporaryDirectory

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchConfig,
    FastF1BatchRequest,
)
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


def main() -> None:
    config = FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            mode=AcquisitionMode.SNAPSHOT_ONLY,
        )
    )

    request = FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2024, 5),
        )
    )

    print("=" * 65)
    print("FASTF1 PERSISTENT BATCH RECOVERY")
    print("=" * 65)

    with TemporaryDirectory(prefix="f1-rsai-recovery-") as directory:
        checkpoint_dir = Path(directory)

        executor = FastF1ResumableBatchExecutor(
            config,
            checkpoint_dir=checkpoint_dir,
        )

        def interrupt(
            progress: FastF1BatchProgress,
            outcome: FastF1BatchRaceResult,
        ) -> None:
            print(
                f"Initial execution: "
                f"{outcome.request.season}/"
                f"{outcome.request.round} "
                f"{outcome.status.value}"
            )

            if progress.completed == 1:
                raise KeyboardInterrupt

        try:
            executor.execute(
                request,
                progress_callback=interrupt,
            )

        except KeyboardInterrupt:
            print("Simulated interruption received.")

        checkpoint = executor.checkpoint_for(request)

        assert len(checkpoint.load()) == 1
        assert len(checkpoint.load_history()) == 1

        print("Committed outcomes before restart: 1")

        reopened = FastF1ResumableBatchExecutor(
            config,
            checkpoint_dir=checkpoint_dir,
        )

        result = reopened.execute(request)

        assert result.reused_count == 1
        assert result.missing_count == 1
        assert result.failed_count == 0

        assert len(checkpoint.load()) == 2
        assert len(checkpoint.load_history()) == 2

        print("Committed outcomes after restart: 2")
        print("Reused:", result.reused_count)
        print("Missing:", result.missing_count)
        print("Failed:", result.failed_count)
        print("Coverage:", f"{result.coverage_fraction:.2%}")

        repeated = reopened.execute(request)

        assert repeated.reused_count == 1
        assert repeated.missing_count == 1

        assert len(checkpoint.load_history()) == 3

        print("Successful snapshot provenance preserved.")
        print("Repeated recovery: PASS")

    print()
    print("PERSISTENT BATCH RECOVERY: PASS")


if __name__ == "__main__":
    main()
