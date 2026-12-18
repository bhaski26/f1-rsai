from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_cache_subprocess import (
    FastF1CacheSubprocess,
    FastF1CacheSubprocessError,
)
from f1_rsai.data.fastf1_cache_worker import (
    FastF1WorkerAuthenticationError,
    FastF1WorkerMissingCacheError,
    execute_worker,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
)
from f1_rsai.data.fastf1_network_guard import (
    FastF1NetworkAccessError,
)
from f1_rsai.data.fastf1_worker_protocol import (
    WorkerReport,
    WorkerStatus,
    read_worker_report,
    write_worker_report,
)


@pytest.fixture
def acquisition(monkeypatch):
    mocked = Mock()

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_cache_worker.acquire_cached_race",
        mocked,
    )

    return mocked


@pytest.fixture
def report_path(tmp_path):
    return tmp_path / "report.json"


def run_worker(tmp_path, report_path):
    return execute_worker(
        season=2024,
        round_number=4,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "snapshots",
        report_path=report_path,
    )


def test_successful_worker(
    tmp_path,
    report_path,
    acquisition,
):
    assert run_worker(tmp_path, report_path) == 0

    report = read_worker_report(report_path)

    assert report.status is WorkerStatus.SUCCESS

    acquisition.assert_called_once()


@pytest.mark.parametrize(
    "error,kind",
    [
        (
            FastF1NetworkAccessError("Sensitive details"),
            "network",
        ),
        (
            FastF1WorkerAuthenticationError("Sensitive details"),
            "authentication",
        ),
        (
            FastF1WorkerMissingCacheError("Sensitive details"),
            "missing_data",
        ),
        (
            PermissionError("Sensitive details"),
            "storage",
        ),
        (
            RuntimeError("Sensitive details"),
            "unknown",
        ),
        (
            SystemExit(0),
            "provider",
        ),
        (
            SystemExit(1),
            "provider",
        ),
        (
            KeyboardInterrupt(),
            "provider",
        ),
    ],
)
def test_worker_failure_report(
    tmp_path,
    report_path,
    acquisition,
    error,
    kind,
):
    acquisition.side_effect = error

    assert run_worker(tmp_path, report_path) == 1

    report = read_worker_report(report_path)

    assert report.status is WorkerStatus.FAILURE
    assert report.failure_kind == kind

    assert b"Sensitive details" not in report_path.read_bytes()

    acquisition.assert_called_once()


def test_parent_accepts_success(report_path):
    write_worker_report(
        report_path,
        WorkerReport.success(),
    )

    FastF1CacheSubprocess._validate_completion(
        0,
        report_path,
    )


@pytest.mark.parametrize(
    "kind",
    list(AcquisitionFailureKind),
)
def test_parent_preserves_failure_kind(
    report_path,
    kind,
):
    write_worker_report(
        report_path,
        WorkerReport.failure(kind.value),
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        FastF1CacheSubprocess._validate_completion(
            1,
            report_path,
        )

    assert exc_info.value.kind is kind


@pytest.mark.parametrize(
    "returncode,report",
    [
        (0, WorkerReport.failure("network")),
        (1, WorkerReport.success()),
        (2, WorkerReport.failure("storage")),
        (-9, WorkerReport.failure("provider")),
    ],
)
def test_inconsistent_completion_rejected(
    report_path,
    returncode,
    report,
):
    write_worker_report(
        report_path,
        report,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        FastF1CacheSubprocess._validate_completion(
            returncode,
            report_path,
        )

    assert exc_info.value.kind is AcquisitionFailureKind.PROVIDER


@pytest.mark.parametrize(
    "returncode",
    [0, 1, -9],
)
def test_missing_report_rejected(
    report_path,
    returncode,
):
    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        FastF1CacheSubprocess._validate_completion(
            returncode,
            report_path,
        )

    assert exc_info.value.kind is AcquisitionFailureKind.PROVIDER


def test_malformed_report_rejected(report_path):
    report_path.write_bytes(b"invalid JSON")

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        FastF1CacheSubprocess._validate_completion(
            0,
            report_path,
        )

    assert exc_info.value.kind is AcquisitionFailureKind.PROVIDER
