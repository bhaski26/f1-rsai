import _socket
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from f1_rsai.data.fastf1_network_guard import (
    BLOCKED_AUDIT_EVENTS,
    FastF1NetworkAccessError,
    FastF1NetworkGuard,
    FastF1NetworkGuardError,
)


def test_overlapping_instances_rejected():
    first = FastF1NetworkGuard()
    second = FastF1NetworkGuard()

    with first.isolation_context():
        with pytest.raises(FastF1NetworkGuardError), second.isolation_context():
            pytest.fail("Overlapping isolation was permitted")

        assert first.active
        assert not second.active

    assert not first.active

    with second.isolation_context():
        assert second.active


def test_concurrent_guard_rejected():
    first = FastF1NetworkGuard()
    second = FastF1NetworkGuard()

    def activate_second():
        with pytest.raises(FastF1NetworkGuardError), second.isolation_context():
            pytest.fail("Concurrent isolation was permitted")

    with first.isolation_context():
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(activate_second).result(timeout=5)

        assert first.active

    assert not second.active


def test_low_level_socket_connection_blocked():
    guard = FastF1NetworkGuard()

    with (
        closing(_socket.socket()) as connection,
        pytest.raises(FastF1NetworkAccessError),
        guard.isolation_context(),
    ):
        connection.connect(("127.0.0.1", 1))

    assert "audit.socket.connect" in guard.blocked_operations


def test_low_level_dns_blocked():
    guard = FastF1NetworkGuard()

    with (
        pytest.raises(FastF1NetworkAccessError),
        guard.isolation_context(),
    ):
        _socket.getaddrinfo("localhost", 80)

    assert "audit.socket.getaddrinfo" in guard.blocked_operations


def test_preexisting_connection_alias_blocked():
    guard = FastF1NetworkGuard()

    with socket.socket() as connection:
        connect = connection.connect

        with (
            pytest.raises(FastF1NetworkAccessError),
            guard.isolation_context(),
        ):
            connect(("127.0.0.1", 1))

    assert "audit.socket.connect" in guard.blocked_operations


def test_actual_child_process_launch_blocked():
    guard = FastF1NetworkGuard()

    with (
        pytest.raises(FastF1NetworkAccessError),
        guard.isolation_context(),
    ):
        subprocess.run(
            [sys.executable, "-c", "pass"],
            check=True,
        )

    assert "audit.subprocess.Popen" in guard.blocked_operations


@pytest.mark.parametrize(
    "event",
    sorted(BLOCKED_AUDIT_EVENTS),
)
def test_audit_events_blocked(event):
    guard = FastF1NetworkGuard()

    with (
        pytest.raises(FastF1NetworkAccessError),
        guard.isolation_context(),
    ):
        sys.audit(event)

    assert guard.blocked_operations == (f"audit.{event}",)


def test_swallowed_audit_violation_fails_closed():
    guard = FastF1NetworkGuard()

    with (
        pytest.raises(
            FastF1NetworkAccessError,
            match="attempted network access",
        ),
        guard.isolation_context(),
        pytest.raises(FastF1NetworkAccessError),
    ):
        _socket.getaddrinfo("localhost", 80)

    assert guard.violation_detected


def test_audit_hook_inactive_after_context():
    guard = FastF1NetworkGuard()

    with guard.isolation_context():
        pass

    sys.audit("socket.connect")

    sys.audit("subprocess.Popen")

    assert not guard.violation_detected


def test_real_subprocess_allowed_after_context():
    guard = FastF1NetworkGuard()

    with guard.isolation_context():
        pass

    result = subprocess.run(
        [sys.executable, "-c", "print('recovered')"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )

    assert result.stdout.strip() == "recovered"


def test_repeated_activation_does_not_duplicate_diagnostics():
    guard = FastF1NetworkGuard()

    for _ in range(3):
        with (
            pytest.raises(FastF1NetworkAccessError),
            guard.isolation_context(),
        ):
            sys.audit("socket.connect")

        assert guard.blocked_operations == ("audit.socket.connect",)


def test_audit_violation_preserves_primary_exception():
    guard = FastF1NetworkGuard()

    primary = ValueError("Original acquisition failure")

    with (
        pytest.raises(ValueError) as exc_info,
        guard.isolation_context(),
    ):
        with pytest.raises(FastF1NetworkAccessError):
            sys.audit("socket.connect")

        raise primary

    assert exc_info.value is primary

    assert guard.violation_detected

    assert not guard.active


def test_cross_thread_network_operation_blocked():
    guard = FastF1NetworkGuard()

    def attempt_connection():
        with pytest.raises(FastF1NetworkAccessError):
            _socket.getaddrinfo("localhost", 80)

    with (
        pytest.raises(
            FastF1NetworkAccessError,
            match="attempted network access",
        ),
        guard.isolation_context(),
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        executor.submit(attempt_connection).result(timeout=5)

    assert guard.violation_detected
