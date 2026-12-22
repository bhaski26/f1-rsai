from __future__ import annotations

import math
from collections.abc import Callable
from typing import TypeVar

from f1_rsai.data.clients.fastf1 import FastF1ClientError
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
    classify_acquisition_failure,
)
from f1_rsai.data.fastf1_lifecycle import (
    PROVIDER_HEALTH,
    has_lifecycle_failure,
)
from f1_rsai.data.fastf1_provider_scheduler import (
    FastF1ProviderCooldownPending,
    FastF1ProviderScheduler,
    FastF1ProviderSchedulerError,
    FastF1ProviderSchedulerLockTimeout,
)
from f1_rsai.data.fastf1_retry_after import (
    FastF1RetryAfterError,
    extract_retry_after,
)

T = TypeVar("T")

DEFAULT_PROVIDER_INTERVAL_SECONDS = 2.0
DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS = 60.0

MAX_ACCESS_DELAY_SECONDS = 86400.0

FATAL_BATCH_FAILURES = frozenset(
    {
        AcquisitionFailureKind.AUTHENTICATION,
        AcquisitionFailureKind.CONFIGURATION,
    }
)


class FastF1ScheduledAccessError(RuntimeError):
    """Raised when scheduled provider access cannot proceed safely."""

    def __init__(
        self,
        message: str,
        *,
        kind: AcquisitionFailureKind = AcquisitionFailureKind.STORAGE,
    ) -> None:
        super().__init__(message)

        self.kind = kind


def _validate_access_delay(
    value: float,
    *,
    name: str,
    allow_zero: bool,
) -> float:
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or value > MAX_ACCESS_DELAY_SECONDS
        or (not allow_zero and value == 0)
    ):
        raise FastF1ScheduledAccessError(
            f"Invalid {name}.",
            kind=AcquisitionFailureKind.CONFIGURATION,
        )

    return float(value)


def provider_failure_kind(
    error: Exception,
) -> AcquisitionFailureKind:
    if isinstance(error, FastF1ClientError):
        return error.kind

    if isinstance(error, FastF1ScheduledAccessError):
        return error.kind

    if isinstance(error, FastF1ProviderCooldownPending):
        return AcquisitionFailureKind.RATE_LIMIT

    if isinstance(
        error,
        FastF1ProviderSchedulerLockTimeout,
    ):
        return AcquisitionFailureKind.LOCK_TIMEOUT

    if isinstance(error, FastF1ProviderSchedulerError):
        return AcquisitionFailureKind.STORAGE

    return classify_acquisition_failure(error)


def requires_batch_stop(
    error: Exception,
) -> bool:
    return (
        has_lifecycle_failure(error)
        or isinstance(
            error,
            (
                FastF1ProviderSchedulerError,
                FastF1ScheduledAccessError,
            ),
        )
        or provider_failure_kind(error) in FATAL_BATCH_FAILURES
    )


class FastF1ScheduledAccess:
    """Coordinate online operations through a shared scheduler."""

    def __init__(
        self,
        config: FastF1AcquisitionConfig,
        *,
        minimum_interval_seconds: float = DEFAULT_PROVIDER_INTERVAL_SECONDS,
        rate_limit_cooldown_seconds: float = DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
    ) -> None:
        self.config = config

        self.minimum_interval_seconds = _validate_access_delay(
            minimum_interval_seconds,
            name="minimum provider interval",
            allow_zero=True,
        )

        self.rate_limit_cooldown_seconds = _validate_access_delay(
            rate_limit_cooldown_seconds,
            name="rate-limit cooldown",
            allow_zero=False,
        )

        self.scheduler = FastF1ProviderScheduler(
            config.cache_dir,
            lock_timeout_seconds=config.lock_timeout_seconds,
            interruption_cooldown_seconds=max(
                DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
                self.rate_limit_cooldown_seconds,
            ),
        )

    def execute(
        self,
        operation: Callable[[], T],
    ) -> T:
        if not callable(operation):
            raise FastF1ScheduledAccessError(
                "Provider operation must be callable.",
                kind=AcquisitionFailureKind.CONFIGURATION,
            )

        if self.config.mode is not AcquisitionMode.ONLINE:
            return operation()

        with PROVIDER_HEALTH.operation_context():
            return self._execute_online(operation)

    def _execute_online(
        self,
        operation: Callable[[], T],
    ) -> T:
        provider_error: Exception | None = None

        try:
            with self.scheduler.operation(
                minimum_interval_seconds=self.minimum_interval_seconds
            ) as reservation:
                try:
                    return operation()

                except Exception as error:
                    provider_error = error

                    kind = provider_failure_kind(error)

                    if kind is AcquisitionFailureKind.RATE_LIMIT:
                        try:
                            retry_after = extract_retry_after(error)

                        except FastF1RetryAfterError as exc:
                            if exc.deadline is None:
                                raise

                            reservation.extend_until(exc.deadline)

                            raise FastF1ScheduledAccessError(
                                "Provider requested an unsupported " "rate-limit cooldown.",
                                kind=AcquisitionFailureKind.RATE_LIMIT,
                            ) from exc

                        reservation.extend_cooldown(
                            max(
                                self.rate_limit_cooldown_seconds,
                                retry_after or 0.0,
                            )
                        )

                    if requires_batch_stop(error):
                        reservation.extend_cooldown(self.rate_limit_cooldown_seconds)

                    if not has_lifecycle_failure(error):
                        reservation.mark_completed()

                    raise

        except Exception as error:
            if error is provider_error:
                raise

            if isinstance(error, FastF1ScheduledAccessError):
                raise

            if isinstance(error, FastF1ProviderCooldownPending):
                raise FastF1ScheduledAccessError(
                    str(error),
                    kind=AcquisitionFailureKind.RATE_LIMIT,
                ) from error

            kind = (
                AcquisitionFailureKind.LOCK_TIMEOUT
                if isinstance(
                    error,
                    FastF1ProviderSchedulerLockTimeout,
                )
                else AcquisitionFailureKind.STORAGE
            )

            raise FastF1ScheduledAccessError(
                "Shared provider scheduling failed.",
                kind=kind,
            ) from error
