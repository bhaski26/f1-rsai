from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from f1_rsai.data.fastf1_provider_scheduler import (
    FastF1ProviderScheduler,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

WORKER_SOURCE = r"""
import os
import sys

from pathlib import Path

from f1_rsai.data.fastf1_provider_scheduler import (
    FastF1ProviderScheduler,
    FastF1ProviderSchedulerLockTimeout,
)

action = sys.argv[1]
cache_dir = Path(sys.argv[2])

scheduler = FastF1ProviderScheduler(
    cache_dir,
    lock_timeout_seconds=0.2,
    interruption_cooldown_seconds=0.2,
)

if action == "crash":
    with scheduler.operation(
        minimum_interval_seconds=0
    ):
        os._exit(91)

elif action == "contend":
    try:
        with scheduler.operation(
            minimum_interval_seconds=0
        ):
            raise AssertionError(
                "Overlapping operation was permitted."
            )

    except FastF1ProviderSchedulerLockTimeout:
        print("LOCK_TIMEOUT", flush=True)

elif action == "extend":
    with scheduler.operation(
        minimum_interval_seconds=0
    ) as operation:
        operation.extend_cooldown(120)

    print("COOLDOWN_PERSISTED", flush=True)

elif action == "recover":
    with scheduler.operation(
        minimum_interval_seconds=0
    ):
        cooldown, active = scheduler.load_state()

        assert active is not None
        assert cooldown is not None

    print("INTERRUPTION_RECOVERED", flush=True)

else:
    raise ValueError(action)
"""


def run_worker(
    action,
    cache_dir,
    *,
    expected_exit_code=0,
):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER_SOURCE,
            action,
            str(cache_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == expected_exit_code, (
        f"Unexpected worker exit: {result.returncode}\n"
        f"Action: {action}\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    return result


def test_cross_process_scheduler_contention(
    tmp_path,
):
    cache_dir = tmp_path / "cache"

    scheduler = FastF1ProviderScheduler(cache_dir)

    with scheduler.operation(minimum_interval_seconds=0):
        result = run_worker(
            "contend",
            cache_dir,
        )

        assert "LOCK_TIMEOUT" in result.stdout


def test_cross_process_cooldown_persistence(
    tmp_path,
):
    cache_dir = tmp_path / "cache"

    result = run_worker(
        "extend",
        cache_dir,
    )

    assert "COOLDOWN_PERSISTED" in result.stdout

    scheduler = FastF1ProviderScheduler(cache_dir)

    cooldown, active = scheduler.load_state()

    assert active is None
    assert cooldown is not None

    assert cooldown >= (datetime.now(UTC) + timedelta(seconds=115))


def test_abrupt_exit_preserves_active_marker(
    tmp_path,
):
    cache_dir = tmp_path / "cache"

    run_worker(
        "crash",
        cache_dir,
        expected_exit_code=91,
    )

    scheduler = FastF1ProviderScheduler(cache_dir)

    cooldown, active = scheduler.load_state()

    assert cooldown is None
    assert active is not None


def test_abrupt_exit_can_be_recovered(
    tmp_path,
):
    cache_dir = tmp_path / "cache"

    run_worker(
        "crash",
        cache_dir,
        expected_exit_code=91,
    )

    result = run_worker(
        "recover",
        cache_dir,
    )

    assert "INTERRUPTION_RECOVERED" in result.stdout

    scheduler = FastF1ProviderScheduler(cache_dir)

    cooldown, active = scheduler.load_state()

    assert cooldown is not None
    assert active is None
