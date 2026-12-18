from pathlib import Path
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_cache_subprocess import (
    FastF1CacheSubprocess,
    FastF1CacheSubprocessError,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
)
from f1_rsai.data.fastf1_lifecycle import (
    UNSAFE_PROVIDER_FAILURES,
    LifecycleFailureKind,
    collect_lifecycle_failures,
)
from f1_rsai.data.fastf1_worker_protocol import (
    FastF1WorkerProtocolError,
    WorkerReport,
    write_worker_report,
)


@pytest.fixture
def manager(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()

    return FastF1CacheSubprocess(
        FastF1AcquisitionConfig(
            mode=AcquisitionMode.CACHE_ONLY,
            cache_dir=cache,
            raw_dir=tmp_path / "raw",
        )
    )


@pytest.fixture
def temporary(monkeypatch, tmp_path):
    directory = tmp_path / "worker"
    directory.mkdir()

    resource = Mock()
    resource.name = str(directory)

    resource.cleanup.side_effect = PermissionError("Temporary directory is locked.")

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_cache_subprocess." "tempfile.TemporaryDirectory",
        Mock(return_value=resource),
    )

    return resource


@pytest.mark.parametrize(
    "kind",
    [
        AcquisitionFailureKind.TIMEOUT,
        AcquisitionFailureKind.NETWORK,
        AcquisitionFailureKind.AUTHENTICATION,
        AcquisitionFailureKind.INVALID_DATA,
        AcquisitionFailureKind.PROVIDER,
        AcquisitionFailureKind.MISSING_DATA,
    ],
)
def test_cleanup_preserves_primary_failure(
    manager,
    temporary,
    monkeypatch,
    kind,
):
    primary = FastF1CacheSubprocessError(
        "Primary acquisition failure.",
        kind=kind,
    )

    monkeypatch.setattr(
        manager,
        "_run_worker",
        Mock(side_effect=primary),
    )

    loader = Mock()

    monkeypatch.setattr(
        manager,
        "_load_result",
        loader,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(FastF1SessionRequest(2024, 4))

    assert exc_info.value is primary
    assert exc_info.value.kind is kind

    assert LifecycleFailureKind.WORKER_TEMPORARY_CLEANUP in collect_lifecycle_failures(
        exc_info.value
    )

    temporary.cleanup.assert_called_once()
    loader.assert_not_called()


def test_cleanup_failure_after_success(
    manager,
    temporary,
    monkeypatch,
):
    monkeypatch.setattr(
        manager,
        "_run_worker",
        Mock(),
    )

    monkeypatch.setattr(
        manager,
        "_load_result",
        Mock(),
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(FastF1SessionRequest(2024, 4))

    assert exc_info.value.kind is AcquisitionFailureKind.STORAGE

    assert LifecycleFailureKind.WORKER_TEMPORARY_CLEANUP in collect_lifecycle_failures(
        exc_info.value
    )

    temporary.cleanup.assert_called_once()


@pytest.mark.parametrize(
    "error_type",
    [KeyboardInterrupt, SystemExit],
)
def test_cleanup_preserves_interrupt(
    manager,
    temporary,
    monkeypatch,
    error_type,
):
    primary = error_type()

    monkeypatch.setattr(
        manager,
        "_run_worker",
        Mock(side_effect=primary),
    )

    with pytest.raises(error_type) as exc_info:
        manager.fetch_race(FastF1SessionRequest(2024, 4))

    assert exc_info.value is primary

    assert LifecycleFailureKind.WORKER_TEMPORARY_CLEANUP in collect_lifecycle_failures(primary)

    temporary.cleanup.assert_called_once()


def test_cleanup_preserves_result_validation_failure(
    manager,
    temporary,
    monkeypatch,
):
    primary = FastF1CacheSubprocessError(
        "Invalid worker snapshot.",
        kind=AcquisitionFailureKind.INVALID_DATA,
    )

    monkeypatch.setattr(
        manager,
        "_run_worker",
        Mock(),
    )

    monkeypatch.setattr(
        manager,
        "_load_result",
        Mock(side_effect=primary),
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(FastF1SessionRequest(2024, 4))

    assert exc_info.value is primary

    assert LifecycleFailureKind.WORKER_TEMPORARY_CLEANUP in collect_lifecycle_failures(primary)


def test_report_cleanup_preserves_publication_failure(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "report.json"

    primary = PermissionError("Unable to publish report.")

    monkeypatch.setattr(
        Path,
        "replace",
        Mock(side_effect=primary),
    )

    monkeypatch.setattr(
        Path,
        "unlink",
        Mock(side_effect=PermissionError("Unable to remove temporary report.")),
    )

    with pytest.raises(FastF1WorkerProtocolError) as exc_info:
        write_worker_report(
            path,
            WorkerReport.success(),
        )

    assert exc_info.value.__cause__ is primary

    assert LifecycleFailureKind.WORKER_REPORT_CLEANUP in collect_lifecycle_failures(exc_info.value)

    assert not path.exists()


def test_report_publication_failure_cleans_temporary_file(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "report.json"

    monkeypatch.setattr(
        Path,
        "replace",
        Mock(side_effect=PermissionError("Publication denied.")),
    )

    with pytest.raises(FastF1WorkerProtocolError):
        write_worker_report(
            path,
            WorkerReport.success(),
        )

    assert not path.exists()

    assert not (tmp_path / ".report.json.tmp").exists()


@pytest.mark.parametrize(
    "kind",
    [
        LifecycleFailureKind.WORKER_TEMPORARY_CLEANUP,
        LifecycleFailureKind.WORKER_REPORT_CLEANUP,
    ],
)
def test_worker_cleanup_does_not_quarantine_parent_provider(
    kind,
):
    assert kind not in UNSAFE_PROVIDER_FAILURES
