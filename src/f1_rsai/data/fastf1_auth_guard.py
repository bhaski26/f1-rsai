from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from threading import Lock
from typing import NoReturn
from unittest.mock import patch


class FastF1WorkerAuthenticationError(RuntimeError):
    """Authentication was attempted during offline acquisition."""


_AUTHENTICATION_LOCK = Lock()


class FastF1AuthenticationGuard:
    """Prevent provider authentication during cache-only acquisition."""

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

    def _deny(self, operation: str) -> NoReturn:
        with self._lock:
            self._blocked_operations.append(operation)

        raise FastF1WorkerAuthenticationError(
            "Authentication is prohibited during " f"cache-only acquisition: {operation}"
        )

    def _build_denial(self, operation: str) -> Callable[..., NoReturn]:
        def deny(*args: object, **kwargs: object) -> NoReturn:
            self._deny(operation)

        return deny

    def require_clean_execution(self) -> None:
        if self.violation_detected:
            raise FastF1WorkerAuthenticationError(
                "Cache-only acquisition attempted authentication."
            )

    @contextmanager
    def isolation_context(self) -> Iterator[None]:
        """Block supported FastF1 authentication entry points."""

        if not _AUTHENTICATION_LOCK.acquire(blocking=False):
            raise FastF1WorkerAuthenticationError("Authentication isolation is already active.")

        try:
            import fastf1
            from fastf1.internals import f1account
            from fastf1.internals.f1account.tokens import TokenManager
            from fastf1.internals.f1account.transport import (
                LivetimingAuthAdapter,
            )

            with self._lock:
                self._active = True
                self._blocked_operations.clear()

            operations = (
                (
                    fastf1,
                    ("set_auth_method",),
                ),
                (
                    f1account,
                    (
                        "set_auth_method",
                        "get_token",
                        "clear_token",
                        "_authenticate",
                        "default_login",
                        "login_browser",
                    ),
                ),
                (
                    TokenManager,
                    (
                        "get",
                        "get_stored",
                        "store",
                        "clear",
                    ),
                ),
                (
                    LivetimingAuthAdapter,
                    ("_get_token",),
                ),
            )

            with ExitStack() as stack:
                for target, names in operations:
                    for name in names:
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

                authenticators = {
                    method: self._build_denial(f"authenticator.{method}")
                    for method in f1account.AUTH_METHODS
                }

                stack.enter_context(
                    patch.dict(
                        f1account._AUTHENTICATORS,
                        authenticators,
                        clear=True,
                    )
                )

                try:
                    yield

                except BaseException as error:
                    if self.violation_detected:
                        error.add_note(
                            "Cache-only execution attempted "
                            "a prohibited authentication operation."
                        )

                    raise

                else:
                    self.require_clean_execution()

        finally:
            with self._lock:
                self._active = False

            _AUTHENTICATION_LOCK.release()
