from __future__ import annotations

import socket
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from threading import Lock
from typing import NoReturn
from unittest.mock import patch


class FastF1NetworkAccessError(RuntimeError):
    """Raised when prohibited network access is attempted."""


class FastF1NetworkGuardError(RuntimeError):
    """Raised when network isolation cannot be established."""


_PROCESS_GUARD_LOCK = Lock()

_AUDIT_INSTALLATION_LOCK = Lock()

_AUDIT_INSTALLED = False

_ACTIVE_GUARD: FastF1NetworkGuard | None = None


BLOCKED_AUDIT_EVENTS = frozenset(
    {
        "socket.connect",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
        "socket.sendto",
        "socket.sendmsg",
        "socket.bind",
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.spawn",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "os.startfile",
        "os.startfile/2",
    }
)


def _audit_hook(
    event: str,
    args: tuple[object, ...],
) -> None:
    """Reject audited operations during active isolation."""

    guard = _ACTIVE_GUARD

    if guard is not None and event in BLOCKED_AUDIT_EVENTS:
        guard._deny(f"audit.{event}")


def _install_audit_hook() -> None:
    """Install one permanent, normally inactive audit hook."""

    global _AUDIT_INSTALLED

    with _AUDIT_INSTALLATION_LOCK:
        if _AUDIT_INSTALLED:
            return

        sys.addaudithook(_audit_hook)

        _AUDIT_INSTALLED = True


class FastF1NetworkGuard:
    """Provide process-wide Python-level offline isolation.

    The guard blocks common networking and process-launch
    operations. It is not an operating-system security sandbox.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._active = False
        self._blocked_operations: list[str] = []

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def blocked_operations(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._blocked_operations)

    @property
    def violation_detected(self) -> bool:
        return bool(self.blocked_operations)

    def _deny(
        self,
        operation: str,
    ) -> NoReturn:
        """Record and reject a prohibited operation."""

        with self._lock:
            self._blocked_operations.append(operation)

        raise FastF1NetworkAccessError(
            f"Network operation prohibited during " f"cache-only acquisition: {operation}"
        )

    def _build_denial(
        self,
        operation: str,
    ) -> Callable[..., NoReturn]:
        def deny(
            *args: object,
            **kwargs: object,
        ) -> NoReturn:
            self._deny(operation)

        return deny

    def _require_clean_execution(self) -> None:
        if self.violation_detected:
            raise FastF1NetworkAccessError("Cache-only execution attempted network access.")

    @contextmanager
    def isolation_context(self) -> Iterator[None]:
        """Activate exclusive process-wide offline isolation."""

        global _ACTIVE_GUARD

        acquired = _PROCESS_GUARD_LOCK.acquire(
            blocking=False,
        )

        if not acquired:
            raise FastF1NetworkGuardError("Network isolation is already active in this process.")

        try:
            _install_audit_hook()

            with self._lock:
                self._active = True
                self._blocked_operations.clear()

            _ACTIVE_GUARD = self

            with ExitStack() as stack:
                module_operations = (
                    "create_connection",
                    "getaddrinfo",
                    "gethostbyname",
                    "gethostbyname_ex",
                    "gethostbyaddr",
                    "getnameinfo",
                )

                socket_operations = (
                    "connect",
                    "connect_ex",
                    "send",
                    "sendall",
                    "sendto",
                    "sendmsg",
                    "sendfile",
                    "bind",
                    "listen",
                    "accept",
                )

                for target, operations in (
                    (socket, module_operations),
                    (socket.socket, socket_operations),
                ):
                    for name in operations:
                        if not hasattr(target, name):
                            continue

                        operation = f"{target.__name__}.{name}"

                        stack.enter_context(
                            patch.object(
                                target,
                                name,
                                side_effect=self._build_denial(
                                    operation,
                                ),
                            )
                        )

                try:
                    yield

                except BaseException as error:
                    if self.violation_detected:
                        error.add_note(
                            "Cache-only execution attempted a " "prohibited network operation."
                        )

                    raise

                else:
                    self._require_clean_execution()

        finally:
            _ACTIVE_GUARD = None

            with self._lock:
                self._active = False

            _PROCESS_GUARD_LOCK.release()
