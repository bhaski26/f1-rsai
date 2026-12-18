from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import fastf1

from f1_rsai.data.fastf1_lifecycle import (
    LifecycleFailureKind,
    copy_lifecycle_failures,
    record_lifecycle_failure,
)

SUPPORTED_PROVIDER_VERSION = "3.10.0"

PROVIDER_STATE_ATTRIBUTES = (
    "_CACHE_DIR",
    "_FORCE_RENEW",
    "_IGNORE_VERSION",
    "_requests_session_cached",
    "_requests_session",
    "_http_tmp_disabled",
    "_func_tmp_disabled",
    "_no_cached_warned",
)

PROVIDER_SESSION_ATTRIBUTES = (
    "_requests_session_cached",
    "_requests_session",
)

PROVIDER_STATE_FAILURE_NOTE = (
    "FastF1 provider resource cleanup or state restoration "
    "also failed. Provider state may be uncertain."
)


class FastF1ProviderStateError(RuntimeError):
    """Raised when provider state management fails."""


@dataclass(frozen=True, slots=True)
class ProviderStateSnapshot:
    """Captured provider configuration and resource references."""

    attributes: tuple[tuple[str, Any], ...]

    @classmethod
    def capture(cls) -> ProviderStateSnapshot:
        """Capture supported FastF1 provider state."""

        if str(fastf1.__version__) != SUPPORTED_PROVIDER_VERSION:
            raise FastF1ProviderStateError(
                "Unsupported FastF1 version for provider state management."
            )

        cache = fastf1.Cache

        missing = [name for name in PROVIDER_STATE_ATTRIBUTES if not hasattr(cache, name)]

        if missing:
            raise FastF1ProviderStateError(
                "Required FastF1 provider state attributes are unavailable."
            )

        return cls(
            attributes=tuple((name, getattr(cache, name)) for name in PROVIDER_STATE_ATTRIBUTES)
        )

    def original_sessions(self) -> tuple[Any, ...]:
        """Return session references that existed before acquisition."""

        return tuple(
            value
            for name, value in self.attributes
            if name in PROVIDER_SESSION_ATTRIBUTES and value is not None
        )

    def restore(self) -> None:
        """Attempt restoration of every captured attribute."""

        failures: list[BaseException] = []

        for name, value in self.attributes:
            try:
                setattr(fastf1.Cache, name, value)

            except BaseException as exc:  # noqa: BLE001
                failures.append(exc)

        if failures:
            failure = FastF1ProviderStateError("Unable to restore all provider state attributes.")

            record_lifecycle_failure(
                failure,
                LifecycleFailureKind.PROVIDER_STATE_RESTORE,
                PROVIDER_STATE_FAILURE_NOTE,
            )

            for original in failures:
                if not isinstance(original, Exception):
                    copy_lifecycle_failures(failure, original)
                    raise original

            raise failure from failures[0]


class FastF1ProviderStateManager:
    """Manage provider state inside a serialized context.

    Original sessions are preserved. Newly observed sessions
    are retained until acquisition cleanup completes.
    """

    def __init__(self) -> None:
        self._snapshot: ProviderStateSnapshot | None = None
        self._sessions: list[Any] = []

    @staticmethod
    def _owned_sessions(
        snapshot: ProviderStateSnapshot,
    ) -> tuple[Any, ...]:
        """Identify current sessions absent from the snapshot."""

        original = snapshot.original_sessions()

        sessions: list[Any] = []

        for name in PROVIDER_SESSION_ATTRIBUTES:
            session = getattr(fastf1.Cache, name, None)

            if session is None:
                continue

            if any(session is previous for previous in original):
                continue

            if any(session is previous for previous in sessions):
                continue

            sessions.append(session)

        return tuple(sessions)

    def observe_sessions(self) -> None:
        """Retain currently visible acquisition-owned sessions."""

        if self._snapshot is None:
            raise FastF1ProviderStateError("Provider state context is not active.")

        for session in self._owned_sessions(self._snapshot):
            if not any(session is previous for previous in self._sessions):
                self._sessions.append(session)

    def isolate_uncached_session(self) -> None:
        """Create an acquisition-local uncached HTTP session.

        Construct the same provider session type so that
        class-level rate limiters remain shared.
        """

        if self._snapshot is None:
            raise FastF1ProviderStateError("Provider state context is not active.")

        self.observe_sessions()

        original = fastf1.Cache._requests_session

        if original is None:
            raise FastF1ProviderStateError("Provider uncached HTTP session is unavailable.")

        session = type(original)()

        if session is original:
            raise FastF1ProviderStateError("Unable to isolate the provider HTTP session.")

        self._sessions.append(session)

        fastf1.Cache._requests_session = session

    @staticmethod
    def _close_session(session: Any) -> None:
        """Close a session and its configured cache backend."""

        close = getattr(session, "close", None)

        if not callable(close):
            raise FastF1ProviderStateError("Provider session does not support resource closure.")

        close()

    def _cleanup(
        self,
        snapshot: ProviderStateSnapshot,
    ) -> None:
        """Close observed resources and restore provider state."""

        failures: list[tuple[LifecycleFailureKind, BaseException]] = []

        try:
            self.observe_sessions()

        except BaseException as exc:  # noqa: BLE001
            failures.append(
                (
                    LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP,
                    exc,
                )
            )

        for session in self._sessions:
            try:
                self._close_session(session)

            except BaseException as exc:  # noqa: BLE001
                failures.append(
                    (
                        LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP,
                        exc,
                    )
                )

        try:
            snapshot.restore()

        except BaseException as exc:  # noqa: BLE001
            failures.append(
                (
                    LifecycleFailureKind.PROVIDER_STATE_RESTORE,
                    exc,
                )
            )

        if not failures:
            return

        failure = FastF1ProviderStateError("Unable to release provider resources or restore state.")

        for kind, original in failures:
            record_lifecycle_failure(
                failure,
                kind,
                PROVIDER_STATE_FAILURE_NOTE,
            )

            copy_lifecycle_failures(original, failure)

        for _, original in failures:
            if not isinstance(original, Exception):
                copy_lifecycle_failures(failure, original)

                if PROVIDER_STATE_FAILURE_NOTE not in getattr(original, "__notes__", ()):
                    original.add_note(PROVIDER_STATE_FAILURE_NOTE)

                raise original

        raise failure from failures[0][1]

    @contextmanager
    def provider_state_context(self) -> Iterator[None]:
        """Manage one acquisition-specific provider lifecycle."""

        if self._snapshot is not None:
            raise FastF1ProviderStateError("Provider state context is already active.")

        snapshot = ProviderStateSnapshot.capture()

        self._snapshot = snapshot
        self._sessions = []

        try:
            try:
                yield

            except BaseException as primary_error:
                try:
                    self._cleanup(snapshot)

                except BaseException as cleanup_error:  # noqa: BLE001
                    copy_lifecycle_failures(
                        cleanup_error,
                        primary_error,
                    )

                    primary_error.add_note(PROVIDER_STATE_FAILURE_NOTE)

                raise

            else:
                self._cleanup(snapshot)

        finally:
            self._snapshot = None
            self._sessions = []
