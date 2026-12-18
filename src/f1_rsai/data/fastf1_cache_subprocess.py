from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
    classify_acquisition_failure,
)
from f1_rsai.data.fastf1_lifecycle import (
    LifecycleFailureKind,
    protected_cleanup,
)
from f1_rsai.data.fastf1_offline import (
    FastF1OfflineClient,
)
from f1_rsai.data.fastf1_worker_environment import build_worker_environment
from f1_rsai.data.fastf1_worker_protocol import (
    WORKER_REPORT_FILENAME,
    FastF1WorkerProtocolError,
    WorkerStatus,
    read_worker_report,
)

DEFAULT_WORKER_TIMEOUT_SECONDS = 300.0
MAX_WORKER_TIMEOUT_SECONDS = 3600.0

WORKER_MODULE = "f1_rsai.data.fastf1_cache_worker"


class FastF1CacheSubprocessError(RuntimeError):
    """Raised when isolated cache acquisition fails."""

    def __init__(
        self,
        message: str,
        *,
        kind: AcquisitionFailureKind,
    ) -> None:
        super().__init__(message)

        self.kind = kind


class FastF1CacheSubprocess:
    """Manage isolated cache-only acquisition workers."""

    def __init__(
        self,
        config: FastF1AcquisitionConfig,
        *,
        timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(
            config,
            FastF1AcquisitionConfig,
        ):
            raise TypeError("Invalid acquisition configuration.")

        if config.mode is not AcquisitionMode.CACHE_ONLY:
            raise ValueError("Subprocess acquisition requires cache-only mode.")

        if type(timeout_seconds) not in (int, float):
            raise ValueError("Worker timeout must be numeric.")

        if not 0 < timeout_seconds <= MAX_WORKER_TIMEOUT_SECONDS:
            raise ValueError("Worker timeout exceeds supported bounds.")

        if not math.isfinite(timeout_seconds):
            raise ValueError("Worker timeout must be finite.")

        self.config = config
        self.timeout_seconds = float(timeout_seconds)

    @staticmethod
    def _report_path(output_dir: Path) -> Path:
        return output_dir.parent / WORKER_REPORT_FILENAME

    def _build_command(
        self,
        request: FastF1SessionRequest,
        output_dir: Path,
    ) -> list[str]:
        """Build the worker command without invoking a shell."""

        command = [
            sys.executable,
            "-m",
            WORKER_MODULE,
            "--season",
            str(request.season),
            "--round",
            str(request.round),
            "--cache-dir",
            str(self.config.cache_dir),
            "--output-dir",
            str(output_dir),
            "--report-path",
            str(self._report_path(output_dir)),
            "--lock-timeout",
            str(self.config.lock_timeout_seconds),
        ]

        if self.config.ignore_cache_version:
            command.append("--ignore-cache-version")

        return command

    @staticmethod
    def _validate_completion(
        returncode: int,
        report_path: Path,
    ) -> None:
        """Require agreement between exit status and diagnostic report."""

        try:
            report = read_worker_report(report_path)

        except FastF1WorkerProtocolError as exc:
            raise FastF1CacheSubprocessError(
                "Cache-only worker did not provide a valid diagnostic report.",
                kind=AcquisitionFailureKind.PROVIDER,
            ) from exc

        if returncode == 0:
            if report.status is not WorkerStatus.SUCCESS:
                raise FastF1CacheSubprocessError(
                    "Worker exit status contradicts its diagnostic report.",
                    kind=AcquisitionFailureKind.PROVIDER,
                )

            return

        if (
            returncode != 1
            or report.status is not WorkerStatus.FAILURE
            or report.failure_kind is None
        ):
            raise FastF1CacheSubprocessError(
                "Worker exit status contradicts its diagnostic report.",
                kind=AcquisitionFailureKind.PROVIDER,
            )

        kind = AcquisitionFailureKind(report.failure_kind)

        raise FastF1CacheSubprocessError(
            f"Cache-only worker reported failure: {kind.value}.",
            kind=kind,
        )

    def _run_worker(
        self,
        request: FastF1SessionRequest,
        output_dir: Path,
    ) -> None:
        """Run one bounded subprocess acquisition."""

        command = self._build_command(
            request,
            output_dir,
        )

        try:
            completed = subprocess.run(
                command,
                shell=False,
                env=build_worker_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self.timeout_seconds,
                check=False,
            )

        except subprocess.TimeoutExpired as exc:
            raise FastF1CacheSubprocessError(
                "Cache-only worker exceeded its execution timeout.",
                kind=AcquisitionFailureKind.TIMEOUT,
            ) from exc

        except OSError as exc:
            raise FastF1CacheSubprocessError(
                "Unable to launch cache-only worker.",
                kind=AcquisitionFailureKind.PROVIDER,
            ) from exc

        self._validate_completion(
            completed.returncode,
            self._report_path(output_dir),
        )

    @staticmethod
    def _load_result(
        request: FastF1SessionRequest,
        output_dir: Path,
    ) -> FastF1SessionData:
        """Validate and reconstruct the worker's output."""

        try:
            client = FastF1OfflineClient(output_dir)

            references = client.discover(request)

            if len(references) != 1:
                raise FastF1CacheSubprocessError(
                    "Worker must produce exactly one snapshot.",
                    kind=AcquisitionFailureKind.INVALID_DATA,
                )

            result = client.replay(references[0])

            if result.data.request != request:
                raise FastF1CacheSubprocessError(
                    "Worker returned an unexpected race.",
                    kind=AcquisitionFailureKind.INVALID_DATA,
                )

            return result.data

        except FastF1CacheSubprocessError:
            raise

        except Exception as exc:
            classified = classify_acquisition_failure(exc)

            kind = (
                AcquisitionFailureKind.STORAGE
                if classified is AcquisitionFailureKind.STORAGE
                else AcquisitionFailureKind.INVALID_DATA
            )

            raise FastF1CacheSubprocessError(
                "Unable to validate cache-only worker output.",
                kind=kind,
            ) from exc

    def fetch_race(
        self,
        request: FastF1SessionRequest,
    ) -> FastF1SessionData:
        """Acquire cached race data through an isolated process."""

        if not isinstance(
            request,
            FastF1SessionRequest,
        ):
            raise FastF1CacheSubprocessError(
                "Invalid cache-only acquisition request.",
                kind=AcquisitionFailureKind.INVALID_REQUEST,
            )

        if not Path(self.config.cache_dir).is_dir():
            raise FastF1CacheSubprocessError(
                "Provider cache directory is unavailable.",
                kind=AcquisitionFailureKind.MISSING_DATA,
            )

        try:
            temporary = tempfile.TemporaryDirectory(
                prefix="f1-rsai-cache-worker-",
            )

            with protected_cleanup(
                temporary.cleanup,
                kind=LifecycleFailureKind.WORKER_TEMPORARY_CLEANUP,
                note="Unable to remove worker temporary storage.",
            ):
                output_dir = Path(temporary.name) / "snapshots"

                self._run_worker(
                    request,
                    output_dir,
                )

                return self._load_result(
                    request,
                    output_dir,
                )

        except FastF1CacheSubprocessError:
            raise

        except OSError as exc:
            raise FastF1CacheSubprocessError(
                "Unable to manage worker temporary storage.",
                kind=AcquisitionFailureKind.STORAGE,
            ) from exc
