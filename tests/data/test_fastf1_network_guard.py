import socket
from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_network_guard import (
    FastF1NetworkAccessError,
    FastF1NetworkGuard,
    FastF1NetworkGuardError,
)


@pytest.fixture
def guard():
    return FastF1NetworkGuard()


def test_initial_state(guard):
    assert not guard.active
    assert not guard.violation_detected
    assert guard.blocked_operations == ()


def test_successful_isolation(guard):
    with guard.isolation_context():
        assert guard.active

    assert not guard.active
    assert not guard.violation_detected


@pytest.mark.parametrize(
    "name,args",
    [
        ("create_connection", (("localhost", 80),)),
        ("getaddrinfo", ("localhost", 80)),
        ("gethostbyname", ("localhost",)),
        ("gethostbyname_ex", ("localhost",)),
        ("gethostbyaddr", ("127.0.0.1",)),
        ("getnameinfo", (("127.0.0.1", 80), 0)),
    ],
)
def test_module_network_operations_blocked(
    guard,
    name,
    args,
):
    with pytest.raises(FastF1NetworkAccessError), guard.isolation_context():
        getattr(socket, name)(*args)

    assert guard.violation_detected
    assert len(guard.blocked_operations) == 1
    assert guard.blocked_operations[0].endswith(name)
    assert not guard.active


@pytest.mark.parametrize(
    "name,args",
    [
        ("connect", (("127.0.0.1", 80),)),
        ("connect_ex", (("127.0.0.1", 80),)),
        ("send", (b"test",)),
        ("sendall", (b"test",)),
        ("sendto", (b"test", ("127.0.0.1", 80))),
    ],
)
def test_socket_operations_blocked(
    guard,
    name,
    args,
):
    with (
        socket.socket() as connection,
        pytest.raises(FastF1NetworkAccessError),
        guard.isolation_context(),
    ):
        getattr(connection, name)(*args)

    assert guard.violation_detected
    assert len(guard.blocked_operations) == 1


def test_swallowed_network_error_still_fails(
    guard,
):
    with (
        pytest.raises(
            FastF1NetworkAccessError,
            match="attempted network access",
        ),
        guard.isolation_context(),
        pytest.raises(FastF1NetworkAccessError),
    ):
        socket.getaddrinfo("localhost", 80)

    assert guard.violation_detected


def test_multiple_violations_recorded(guard):
    with pytest.raises(FastF1NetworkAccessError), guard.isolation_context():
        for _ in range(3):
            with pytest.raises(FastF1NetworkAccessError):
                socket.gethostbyname("localhost")

    assert len(guard.blocked_operations) == 3


def test_original_functions_restored(guard):
    original_dns = socket.getaddrinfo
    original_connect = socket.socket.connect
    original_send = socket.socket.send

    with guard.isolation_context():
        assert socket.getaddrinfo is not original_dns
        assert socket.socket.connect is not original_connect
        assert socket.socket.send is not original_send

    assert socket.getaddrinfo is original_dns
    assert socket.socket.connect is original_connect
    assert socket.socket.send is original_send


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_restoration_after_failure(
    guard,
    error_type,
):
    original = socket.getaddrinfo
    failure = error_type("Original failure")

    with pytest.raises(error_type) as exc_info, guard.isolation_context():
        raise failure

    assert exc_info.value is failure
    assert socket.getaddrinfo is original
    assert not guard.active


def test_primary_exception_preserved(guard):
    original = ValueError("Original failure")

    with pytest.raises(ValueError) as exc_info, guard.isolation_context():
        with pytest.raises(FastF1NetworkAccessError):
            socket.gethostbyname("localhost")

        raise original

    assert exc_info.value is original
    assert guard.violation_detected

    assert any("prohibited network operation" in note for note in original.__notes__)


def test_nested_context_rejected(guard):
    with guard.isolation_context():
        with pytest.raises(FastF1NetworkGuardError), guard.isolation_context():
            pytest.fail("Nested isolation was permitted")

        assert guard.active

    assert not guard.active


def test_guard_reusable_after_failure(guard):
    with pytest.raises(FastF1NetworkAccessError), guard.isolation_context():
        socket.gethostbyname("localhost")

    assert guard.violation_detected

    with guard.isolation_context():
        assert not guard.violation_detected

    assert not guard.violation_detected


def test_original_network_function_never_called(
    guard,
    monkeypatch,
):
    original = Mock()

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        original,
    )

    with pytest.raises(FastF1NetworkAccessError), guard.isolation_context():
        socket.getaddrinfo("localhost", 80)

    original.assert_not_called()

    assert socket.getaddrinfo is original


def test_local_file_access_unaffected(
    guard,
    tmp_path,
):
    path = tmp_path / "offline.txt"

    with guard.isolation_context():
        path.write_text(
            "cached data",
            encoding="utf-8",
        )

        assert path.read_text(encoding="utf-8") == "cached data"

    assert not guard.violation_detected


def test_requests_cannot_connect(guard):
    import requests

    with (
        pytest.raises(FastF1NetworkAccessError),
        guard.isolation_context(),
        requests.Session() as session,
    ):
        session.trust_env = False

        session.get(
            "http://127.0.0.1:1",
            timeout=1,
        )

    assert guard.violation_detected
