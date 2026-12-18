import subprocess
import sys

import pytest


def run_isolated_script(script):
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr

    return result.stdout


@pytest.mark.parametrize(
    "module",
    ["pandas", "fastf1"],
)
def test_cold_import_inside_network_isolation(module):
    script = f"""
import importlib
import sys

from f1_rsai.data.fastf1_network_guard import (
    FastF1NetworkGuard,
)
from f1_rsai.data.fastf1_worker_bootstrap import (
    initialize_worker_dependencies,
)

assert {module!r} not in sys.modules

initialize_worker_dependencies()

assert {module!r} not in sys.modules

guard = FastF1NetworkGuard()

with guard.isolation_context():
    importlib.import_module({module!r})

assert not guard.violation_detected
assert not guard.active

print("COLD_IMPORT_OK")
"""

    assert "COLD_IMPORT_OK" in run_isolated_script(script)


def test_bootstrap_initializes_required_dependencies():
    script = """
import sys

from f1_rsai.data.fastf1_worker_bootstrap import (
    initialize_worker_dependencies,
)

initialize_worker_dependencies()

assert "urllib3" in sys.modules
assert "fastf1" not in sys.modules

print("BOOTSTRAP_OK")
"""

    assert "BOOTSTRAP_OK" in run_isolated_script(script)


def test_bootstrap_can_be_repeated():
    script = """
from f1_rsai.data.fastf1_worker_bootstrap import (
    initialize_worker_dependencies,
)

for _ in range(3):
    initialize_worker_dependencies()

print("REPEATED_BOOTSTRAP_OK")
"""

    assert "REPEATED_BOOTSTRAP_OK" in run_isolated_script(script)


@pytest.mark.parametrize(
    "operation,event",
    [
        (
            'subprocess.run([sys.executable, "-c", "pass"], check=True)',
            "audit.subprocess.Popen",
        ),
        (
            '_socket.getaddrinfo("localhost", 80)',
            "audit.socket.getaddrinfo",
        ),
        (
            'connection.connect(("127.0.0.1", 1))',
            "audit.socket.connect",
        ),
        (
            'connection.bind(("127.0.0.1", 0))',
            "audit.socket.bind",
        ),
    ],
)
def test_bootstrap_preserves_isolation(operation, event):
    script = f"""
import _socket
import subprocess
import sys
from contextlib import closing

from f1_rsai.data.fastf1_network_guard import (
    FastF1NetworkAccessError,
    FastF1NetworkGuard,
)
from f1_rsai.data.fastf1_worker_bootstrap import (
    initialize_worker_dependencies,
)

initialize_worker_dependencies()

guard = FastF1NetworkGuard()

with closing(_socket.socket()) as connection:
    try:
        with guard.isolation_context():
            {operation}
    except FastF1NetworkAccessError:
        pass
    else:
        raise AssertionError(
            "Prohibited operation was permitted."
        )

assert guard.violation_detected
assert {event!r} in guard.blocked_operations
assert not guard.active

print("ISOLATION_OK")
"""

    assert "ISOLATION_OK" in run_isolated_script(script)
