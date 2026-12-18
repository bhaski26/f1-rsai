import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_cache_subprocess import (
    WORKER_MODULE,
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
from f1_rsai.data.fastf1_worker_protocol import (
    WORKER_REPORT_FILENAME,
    WorkerReport,
    write_worker_report,
)


@pytest.fixture
def config(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()

    return FastF1AcquisitionConfig(
        mode=AcquisitionMode.CACHE_ONLY,
        cache_dir=cache,
        raw_dir=tmp_path / "raw",
    )


@pytest.fixture
def manager(config):
    return FastF1CacheSubprocess(config)


@pytest.fixture
def race_request():
    return FastF1SessionRequest(2024, 4)


@pytest.fixture
def runner(monkeypatch):
    mocked = Mock()

    mocked.return_value = subprocess.CompletedProcess(
        args=[],
        returncode=0,
    )

    def execute(command, **kwargs):
        completed = mocked.return_value

        if completed.returncode == 0:
            report_path = Path(command[command.index("--report-path") + 1])

            write_worker_report(
                report_path,
                WorkerReport.success(),
            )

        return completed

    mocked.side_effect = execute

    monkeypatch.setattr(
        subprocess,
        "run",
        mocked,
    )

    return mocked


@pytest.fixture
def loader(monkeypatch):
    mocked = Mock()

    monkeypatch.setattr(
        FastF1CacheSubprocess,
        "_load_result",
        mocked,
    )

    return mocked


def test_default_timeout(manager):
    assert manager.timeout_seconds == 300.0


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        float("inf"),
        float("-inf"),
        float("nan"),
        3601,
        True,
        "60",
        None,
        10**1000,
    ],
)
def test_invalid_timeout(config, timeout):
    with pytest.raises(ValueError):
        FastF1CacheSubprocess(
            config,
            timeout_seconds=timeout,
        )


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.ONLINE,
        AcquisitionMode.SNAPSHOT_ONLY,
    ],
)
def test_invalid_mode(config, mode):
    with pytest.raises(ValueError):
        FastF1CacheSubprocess(replace(config, mode=mode))


def test_invalid_config():
    with pytest.raises(TypeError):
        FastF1CacheSubprocess(None)


def test_worker_command(
    manager,
    race_request,
    tmp_path,
):
    output_dir = tmp_path / "snapshots"

    command = manager._build_command(
        race_request,
        output_dir,
    )

    assert command[:3] == [
        sys.executable,
        "-m",
        WORKER_MODULE,
    ]

    assert command[command.index("--season") + 1] == "2024"

    assert command[command.index("--round") + 1] == "4"

    assert command[command.index("--cache-dir") + 1] == str(manager.config.cache_dir)

    assert command[command.index("--output-dir") + 1] == str(output_dir)

    assert command[command.index("--report-path") + 1] == str(tmp_path / WORKER_REPORT_FILENAME)

    assert command[command.index("--lock-timeout") + 1] == str(manager.config.lock_timeout_seconds)

    assert "--ignore-cache-version" not in command


def test_ignore_version_forwarded(
    config,
    race_request,
    tmp_path,
):
    manager = FastF1CacheSubprocess(
        replace(
            config,
            ignore_cache_version=True,
        )
    )

    command = manager._build_command(
        race_request,
        tmp_path / "snapshots",
    )

    assert "--ignore-cache-version" in command


def test_successful_acquisition(
    manager,
    race_request,
    runner,
    loader,
):
    result = manager.fetch_race(race_request)

    assert result is loader.return_value

    runner.assert_called_once()
    loader.assert_called_once()

    assert runner.call_args.kwargs["shell"] is False

    assert runner.call_args.kwargs["stdin"] == subprocess.DEVNULL

    assert runner.call_args.kwargs["stdout"] == subprocess.DEVNULL

    assert runner.call_args.kwargs["stderr"] == subprocess.DEVNULL

    assert runner.call_args.kwargs["timeout"] == manager.timeout_seconds

    assert runner.call_args.kwargs["check"] is False


def test_temporary_storage_removed(
    manager,
    race_request,
    runner,
    loader,
):
    manager.fetch_race(race_request)

    output_dir = loader.call_args.args[1]

    assert not output_dir.parent.exists()


def test_worker_timeout(
    manager,
    race_request,
    runner,
    loader,
):
    runner.side_effect = subprocess.TimeoutExpired(
        cmd=[],
        timeout=1,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.TIMEOUT

    runner.assert_called_once()
    loader.assert_not_called()

    command = runner.call_args.args[0]

    output = Path(command[command.index("--output-dir") + 1])

    assert not output.parent.exists()


@pytest.mark.parametrize(
    "returncode",
    [1, 2, -1, -9],
)
def test_failed_worker(
    manager,
    race_request,
    runner,
    loader,
    returncode,
):
    runner.return_value = subprocess.CompletedProcess(
        args=[],
        returncode=returncode,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.PROVIDER

    loader.assert_not_called()

    command = runner.call_args.args[0]

    output = Path(command[command.index("--output-dir") + 1])

    assert not output.parent.exists()


def test_worker_launch_failure(
    manager,
    race_request,
    runner,
    loader,
):
    runner.side_effect = OSError("Unable to launch")

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.PROVIDER

    loader.assert_not_called()


def test_missing_cache(
    config,
    race_request,
    runner,
    loader,
):
    Path(config.cache_dir).rmdir()

    manager = FastF1CacheSubprocess(config)

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.MISSING_DATA

    runner.assert_not_called()
    loader.assert_not_called()


def test_invalid_request(
    manager,
    runner,
    loader,
):
    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(None)

    assert exc_info.value.kind is AcquisitionFailureKind.INVALID_REQUEST

    runner.assert_not_called()
    loader.assert_not_called()


def test_missing_worker_output(
    manager,
    race_request,
    runner,
):
    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.INVALID_DATA


def test_success_without_report_rejected(
    manager,
    race_request,
    runner,
    loader,
):
    runner.side_effect = None

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.PROVIDER

    loader.assert_not_called()


def test_malformed_report_rejected(
    manager,
    race_request,
    runner,
    loader,
):
    def execute(command, **kwargs):
        report_path = Path(command[command.index("--report-path") + 1])

        report_path.write_bytes(b"invalid JSON")

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
        )

    runner.side_effect = execute

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.PROVIDER

    loader.assert_not_called()


@pytest.mark.parametrize(
    "kind",
    list(AcquisitionFailureKind),
)
def test_structured_failure_propagation(
    manager,
    race_request,
    runner,
    loader,
    kind,
):
    def execute(command, **kwargs):
        report_path = Path(command[command.index("--report-path") + 1])

        write_worker_report(
            report_path,
            WorkerReport.failure(kind.value),
        )

        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
        )

    runner.side_effect = execute

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is kind

    runner.assert_called_once()
    loader.assert_not_called()

    command = runner.call_args.args[0]

    report_path = Path(command[command.index("--report-path") + 1])

    assert not report_path.parent.exists()


@pytest.mark.parametrize(
    "error_type",
    [KeyboardInterrupt, SystemExit],
)
def test_interrupt_propagates(
    manager,
    race_request,
    runner,
    loader,
    error_type,
):
    runner.side_effect = error_type()

    with pytest.raises(error_type):
        manager.fetch_race(race_request)

    loader.assert_not_called()

    command = runner.call_args.args[0]

    output = Path(command[command.index("--output-dir") + 1])

    assert not output.parent.exists()
