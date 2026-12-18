from __future__ import annotations

import argparse
from pathlib import Path

from f1_rsai.data.fastf1_auth_guard import (
    FastF1AuthenticationGuard,
    FastF1WorkerAuthenticationError,
)
from f1_rsai.data.fastf1_network_guard import (
    FastF1NetworkAccessError,
    FastF1NetworkGuard,
)
from f1_rsai.data.fastf1_worker_bootstrap import (
    initialize_worker_dependencies,
)
from f1_rsai.data.fastf1_worker_protocol import (
    WorkerReport,
    write_worker_report,
)


class FastF1WorkerMissingCacheError(FileNotFoundError):
    """The requested provider cache is unavailable."""


def acquire_cached_race(
    season: int,
    round_number: int,
    cache_dir: Path,
    output_dir: Path,
    lock_timeout_seconds: float = 60.0,
    ignore_cache_version: bool = False,
) -> Path:
    """Acquire and persist a race inside an isolated worker."""

    initialize_worker_dependencies()

    guard = FastF1NetworkGuard()
    authentication_guard = FastF1AuthenticationGuard()

    try:
        with guard.isolation_context(), authentication_guard.isolation_context():
            from f1_rsai.data.clients.fastf1 import (
                FastF1Client,
                FastF1SessionRequest,
            )
            from f1_rsai.data.fastf1_config import (
                AcquisitionMode,
                FastF1AcquisitionConfig,
            )
            from f1_rsai.data.ingestion.fastf1_raw import (
                FastF1RawIngestor,
            )

            config = FastF1AcquisitionConfig(
                mode=AcquisitionMode.CACHE_ONLY,
                cache_dir=cache_dir,
                raw_dir=output_dir,
                force_renew=False,
                ignore_cache_version=ignore_cache_version,
                use_requests_cache=True,
                lock_timeout_seconds=lock_timeout_seconds,
            )

            request = FastF1SessionRequest(
                season=season,
                round=round_number,
            )

            client = FastF1Client(config=config)

            if not Path(config.cache_dir).is_dir():
                raise FastF1WorkerMissingCacheError("Provider cache directory does not exist.")

            if config.permits_network or config.permits_authentication:
                raise RuntimeError("Invalid cache-only execution policy.")

            data = client._acquire_once(request)

            authentication_guard.require_clean_execution()

            if guard.violation_detected:
                raise FastF1NetworkAccessError(
                    "Cache-only acquisition attempted " "network access."
                )

            ingestor = FastF1RawIngestor(
                client=client,
                raw_dir=output_dir,
            )

            snapshot = ingestor.save(data)

    except Exception as exc:
        if guard.violation_detected:
            if isinstance(exc, FastF1NetworkAccessError):
                raise

            raise FastF1NetworkAccessError(
                "Cache-only acquisition attempted network access."
            ) from exc

        if authentication_guard.violation_detected:
            if isinstance(
                exc,
                FastF1WorkerAuthenticationError,
            ):
                raise

            raise FastF1WorkerAuthenticationError(
                "Cache-only acquisition attempted authentication."
            ) from exc

        raise

    return snapshot


def classify_worker_failure(error: BaseException) -> str:
    """Convert worker failures into safe diagnostic categories."""

    if isinstance(error, FastF1NetworkAccessError):
        return "network"

    if isinstance(error, FastF1WorkerAuthenticationError):
        return "authentication"

    if isinstance(error, FastF1WorkerMissingCacheError):
        return "missing_data"

    if isinstance(error, (KeyboardInterrupt, SystemExit)):
        return "provider"

    from f1_rsai.data.clients.fastf1 import FastF1ClientError
    from f1_rsai.data.fastf1_errors import (
        AcquisitionFailureKind,
        classify_acquisition_failure,
    )

    if isinstance(error, FastF1ClientError) and error.kind is not AcquisitionFailureKind.UNKNOWN:
        return error.kind.value

    return classify_acquisition_failure(error).value


def execute_worker(
    season: int,
    round_number: int,
    cache_dir: Path,
    output_dir: Path,
    *,
    report_path: Path,
    lock_timeout_seconds: float = 60.0,
    ignore_cache_version: bool = False,
) -> int:
    """Execute one acquisition and publish its completion report."""

    try:
        acquire_cached_race(
            season=season,
            round_number=round_number,
            cache_dir=cache_dir,
            output_dir=output_dir,
            lock_timeout_seconds=lock_timeout_seconds,
            ignore_cache_version=ignore_cache_version,
        )

    except (Exception, KeyboardInterrupt, SystemExit) as exc:  # noqa: BLE001
        report = WorkerReport.failure(classify_worker_failure(exc))

        write_worker_report(
            report_path,
            report,
        )

        return 1

    write_worker_report(
        report_path,
        WorkerReport.success(),
    )

    return 0


def main() -> None:
    """Execute a single cache-only acquisition."""

    parser = argparse.ArgumentParser(description="Isolated FastF1 cache-only worker.")

    parser.add_argument(
        "--season",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--round",
        dest="round_number",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=60.0,
    )

    parser.add_argument(
        "--ignore-cache-version",
        action="store_true",
    )

    arguments = parser.parse_args()

    if arguments.report_path is None:
        snapshot = acquire_cached_race(
            season=arguments.season,
            round_number=arguments.round_number,
            cache_dir=arguments.cache_dir,
            output_dir=arguments.output_dir,
            lock_timeout_seconds=arguments.lock_timeout,
            ignore_cache_version=arguments.ignore_cache_version,
        )

        print(f"Snapshot created: {snapshot.name}")

        return

    exit_code = execute_worker(
        season=arguments.season,
        round_number=arguments.round_number,
        cache_dir=arguments.cache_dir,
        output_dir=arguments.output_dir,
        report_path=arguments.report_path,
        lock_timeout_seconds=arguments.lock_timeout,
        ignore_cache_version=arguments.ignore_cache_version,
    )

    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
