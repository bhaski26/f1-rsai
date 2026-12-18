import subprocess
import sys
import time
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
from f1_rsai.data.fastf1_worker_protocol import (
    WorkerReport,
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
        ),
        timeout_seconds=3.0,
    )


@pytest.fixture
def race_request():
    return FastF1SessionRequest(2024, 4)


def install_command(
    monkeypatch,
    manager,
    script,
):
    """Replace only the command, not subprocess execution."""

    observed = {}

    def build_command(request, output_dir):
        observed["output_dir"] = output_dir

        return [
            sys.executable,
            "-c",
            script,
            str(manager._report_path(output_dir)),
        ]

    monkeypatch.setattr(
        manager,
        "_build_command",
        build_command,
    )

    return observed


def report_script(report, exit_code):
    """Generate a deterministic child-process response."""

    payload = report.to_bytes()

    return (
        "import sys\n"
        "from pathlib import Path\n"
        f"Path(sys.argv[1]).write_bytes({payload!r})\n"
        f"raise SystemExit({exit_code})\n"
    )


def test_real_process_success(
    manager,
    race_request,
    monkeypatch,
):
    observed = install_command(
        monkeypatch,
        manager,
        report_script(
            WorkerReport.success(),
            0,
        ),
    )

    loader = Mock()

    monkeypatch.setattr(
        manager,
        "_load_result",
        loader,
    )

    result = manager.fetch_race(race_request)

    assert result is loader.return_value

    loader.assert_called_once()

    assert not observed["output_dir"].parent.exists()


@pytest.mark.parametrize(
    "kind",
    list(AcquisitionFailureKind),
)
def test_real_process_structured_failure(
    manager,
    race_request,
    monkeypatch,
    kind,
):
    observed = install_command(
        monkeypatch,
        manager,
        report_script(
            WorkerReport.failure(kind.value),
            1,
        ),
    )

    loader = Mock()

    monkeypatch.setattr(
        manager,
        "_load_result",
        loader,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is kind

    loader.assert_not_called()

    assert not observed["output_dir"].parent.exists()


@pytest.mark.parametrize(
    "script",
    [
        "raise SystemExit(0)",
        "raise SystemExit(1)",
        "raise SystemExit(2)",
        (
            "import sys\n"
            "from pathlib import Path\n"
            "Path(sys.argv[1]).write_bytes(b'invalid JSON')\n"
        ),
        report_script(
            WorkerReport.failure("network"),
            0,
        ),
        report_script(
            WorkerReport.success(),
            1,
        ),
    ],
)
def test_real_process_invalid_completion(
    manager,
    race_request,
    monkeypatch,
    script,
):
    observed = install_command(
        monkeypatch,
        manager,
        script,
    )

    loader = Mock()

    monkeypatch.setattr(
        manager,
        "_load_result",
        loader,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.PROVIDER

    loader.assert_not_called()

    assert not observed["output_dir"].parent.exists()


def test_real_timeout_terminates_child(
    manager,
    race_request,
    monkeypatch,
    tmp_path,
):
    started = tmp_path / "started.txt"
    completed = tmp_path / "completed.txt"

    script = (
        "import time\n"
        "from pathlib import Path\n"
        f"Path({str(started)!r}).write_text('started')\n"
        "time.sleep(5)\n"
        f"Path({str(completed)!r}).write_text('completed')\n"
    )

    observed = install_command(
        monkeypatch,
        manager,
        script,
    )

    loader = Mock()

    monkeypatch.setattr(
        manager,
        "_load_result",
        loader,
    )

    before = time.monotonic()

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    elapsed = time.monotonic() - before

    assert exc_info.value.kind is AcquisitionFailureKind.TIMEOUT

    assert isinstance(
        exc_info.value.__cause__,
        subprocess.TimeoutExpired,
    )

    assert started.exists()
    assert elapsed >= 2.5

    loader.assert_not_called()

    assert not observed["output_dir"].parent.exists()

    # Wait beyond the child's intended completion time.
    # A surviving child would create the completion marker.
    time.sleep(max(0.0, 6.0 - elapsed))

    assert not completed.exists()


def test_timeout_rejects_premature_success_report(
    manager,
    race_request,
    monkeypatch,
):
    payload = WorkerReport.success().to_bytes()

    script = (
        "import sys\n"
        "import time\n"
        "from pathlib import Path\n"
        f"Path(sys.argv[1]).write_bytes({payload!r})\n"
        "time.sleep(30)\n"
    )

    observed = install_command(
        monkeypatch,
        manager,
        script,
    )

    loader = Mock()

    monkeypatch.setattr(
        manager,
        "_load_result",
        loader,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.TIMEOUT

    loader.assert_not_called()

    assert not observed["output_dir"].parent.exists()


def test_recovery_after_real_timeout(
    manager,
    race_request,
    monkeypatch,
):
    first = install_command(
        monkeypatch,
        manager,
        "import time; time.sleep(30)",
    )

    loader = Mock()

    monkeypatch.setattr(
        manager,
        "_load_result",
        loader,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.TIMEOUT

    assert not first["output_dir"].parent.exists()

    loader.assert_not_called()

    second = install_command(
        monkeypatch,
        manager,
        report_script(
            WorkerReport.success(),
            0,
        ),
    )

    result = manager.fetch_race(race_request)

    assert result is loader.return_value

    loader.assert_called_once()

    assert first["output_dir"] != second["output_dir"]

    assert not second["output_dir"].parent.exists()


def test_real_process_partial_output_removed(
    manager,
    race_request,
    monkeypatch,
):
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "root = Path(sys.argv[1]).parent\n"
        "output = root / 'snapshots'\n"
        "output.mkdir()\n"
        "(output / 'partial.parquet').write_bytes(b'partial')\n"
        "raise SystemExit(1)\n"
    )

    observed = install_command(
        monkeypatch,
        manager,
        script,
    )

    loader = Mock()

    monkeypatch.setattr(
        manager,
        "_load_result",
        loader,
    )

    with pytest.raises(FastF1CacheSubprocessError) as exc_info:
        manager.fetch_race(race_request)

    assert exc_info.value.kind is AcquisitionFailureKind.PROVIDER

    loader.assert_not_called()

    assert not observed["output_dir"].parent.exists()


def test_real_process_does_not_receive_stdin(
    manager,
    race_request,
    monkeypatch,
):
    payload = WorkerReport.success().to_bytes()

    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "assert sys.stdin.read() == ''\n"
        f"Path(sys.argv[1]).write_bytes({payload!r})\n"
    )

    install_command(
        monkeypatch,
        manager,
        script,
    )

    loader = Mock()

    monkeypatch.setattr(
        manager,
        "_load_result",
        loader,
    )

    assert manager.fetch_race(race_request) is loader.return_value
