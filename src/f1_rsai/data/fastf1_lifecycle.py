from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from threading import Lock

LIFECYCLE_FAILURE_ATTRIBUTE = "_f1_rsai_lifecycle_failures"


class LifecycleFailureKind(StrEnum):
    """Machine-readable lifecycle failure categories."""

    AUTHENTICATION_RESET = "authentication_reset"
    PROVIDER_RESOURCE_CLEANUP = "provider_resource_cleanup"
    PROVIDER_STATE_RESTORE = "provider_state_restore"
    FILE_LOCK_RELEASE = "file_lock_release"
    THREAD_LOCK_RELEASE = "thread_lock_release"
    SQLITE_ROLLBACK = "sqlite_rollback"
    SQLITE_CONNECTION_CLOSE = "sqlite_connection_close"
    WORKER_TEMPORARY_CLEANUP = "worker_temporary_cleanup"
    WORKER_REPORT_CLEANUP = "worker_report_cleanup"


class FastF1LifecycleError(RuntimeError):
    """Raised when provider lifecycle safety cannot be guaranteed."""


def get_lifecycle_failures(
    error: BaseException,
) -> tuple[LifecycleFailureKind, ...]:
    """Return lifecycle failures attached directly to an exception."""

    failures = getattr(
        error,
        LIFECYCLE_FAILURE_ATTRIBUTE,
        (),
    )

    if not isinstance(failures, tuple):
        return ()

    return tuple(failure for failure in failures if isinstance(failure, LifecycleFailureKind))


def record_lifecycle_failure(
    error: BaseException,
    kind: LifecycleFailureKind,
    note: str,
) -> None:
    """Attach structured diagnostics without replacing the error."""

    failures = get_lifecycle_failures(error)

    if kind not in failures:
        setattr(
            error,
            LIFECYCLE_FAILURE_ATTRIBUTE,
            (*failures, kind),
        )

    if note not in getattr(error, "__notes__", ()):
        error.add_note(note)


def collect_lifecycle_failures(
    error: BaseException,
) -> tuple[LifecycleFailureKind, ...]:
    """Collect lifecycle failures through explicit exception causes."""

    visited: set[int] = set()
    failures: list[LifecycleFailureKind] = []

    current: BaseException | None = error

    while current is not None:
        identity = id(current)

        if identity in visited:
            break

        visited.add(identity)

        for failure in get_lifecycle_failures(current):
            if failure not in failures:
                failures.append(failure)

        current = current.__cause__

    return tuple(failures)


def has_lifecycle_failure(
    error: BaseException,
) -> bool:
    """Return whether an exception contains lifecycle failures."""

    return bool(collect_lifecycle_failures(error))


def copy_lifecycle_failures(
    source: BaseException,
    target: BaseException,
) -> None:
    """Transfer structured diagnostics between exceptions."""

    failures = tuple(
        dict.fromkeys(
            (
                *get_lifecycle_failures(target),
                *collect_lifecycle_failures(source),
            )
        )
    )

    if failures:
        setattr(
            target,
            LIFECYCLE_FAILURE_ATTRIBUTE,
            failures,
        )


@contextmanager
def protected_cleanup(
    cleanup: Callable[[], None],
    *,
    kind: LifecycleFailureKind,
    note: str,
) -> Iterator[None]:
    """Run cleanup while preserving an existing primary exception."""

    try:
        yield

    except BaseException as primary_error:
        try:
            cleanup()

        except BaseException as cleanup_error:  # noqa: BLE001
            record_lifecycle_failure(
                primary_error,
                kind,
                note,
            )

            copy_lifecycle_failures(
                cleanup_error,
                primary_error,
            )

        raise

    else:
        try:
            cleanup()

        except BaseException as cleanup_error:
            record_lifecycle_failure(
                cleanup_error,
                kind,
                note,
            )

            raise


UNSAFE_PROVIDER_FAILURES = frozenset(
    {
        LifecycleFailureKind.AUTHENTICATION_RESET,
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
        LifecycleFailureKind.FILE_LOCK_RELEASE,
        LifecycleFailureKind.THREAD_LOCK_RELEASE,
        LifecycleFailureKind.SQLITE_ROLLBACK,
        LifecycleFailureKind.SQLITE_CONNECTION_CLOSE,
    }
)


class ProviderHealthGuard:
    """Prevent provider reuse following uncertain lifecycle failures.

    A quarantined provider requires process restart. Clearing
    diagnostic state alone cannot establish resource recovery.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._failures: tuple[LifecycleFailureKind, ...] = ()

    @property
    def failures(self) -> tuple[LifecycleFailureKind, ...]:
        """Return the recorded quarantine reasons."""

        with self._lock:
            return self._failures

    @property
    def is_healthy(self) -> bool:
        """Return whether provider operations remain permitted."""

        return not self.failures

    def record_failure(
        self,
        error: BaseException,
    ) -> None:
        """Quarantine the provider when recovery cannot be established."""

        unsafe = tuple(
            failure
            for failure in collect_lifecycle_failures(error)
            if failure in UNSAFE_PROVIDER_FAILURES
        )

        if not unsafe:
            return

        with self._lock:
            self._failures = tuple(dict.fromkeys((*self._failures, *unsafe)))

    def require_healthy(self) -> None:
        """Reject operations against a quarantined provider."""

        failures = self.failures

        if not failures:
            return

        error = FastF1LifecycleError(
            "Provider state is quarantined. Restart the process "
            "before attempting further provider operations."
        )

        for failure in failures:
            record_lifecycle_failure(
                error,
                failure,
                "Previous provider lifecycle failure requires recovery.",
            )

        raise error

    @contextmanager
    def operation_context(self) -> Iterator[None]:
        """Guard an operation and record unsafe lifecycle failures."""

        self.require_healthy()

        try:
            yield

        except BaseException as error:
            self.record_failure(error)
            raise


PROVIDER_HEALTH = ProviderHealthGuard()
