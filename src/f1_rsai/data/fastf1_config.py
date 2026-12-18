from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from threading import TIMEOUT_MAX

from f1_rsai.data.filesystem_safety import (
    FilesystemSafetyError,
    normalize_directory_path,
)

MAX_LOCK_TIMEOUT_SECONDS = min(
    float(TIMEOUT_MAX),
    86400.0,
)

MAX_RETRY_DELAY_SECONDS = 3600.0


class FastF1ConfigurationError(ValueError):
    """Raised when acquisition configuration is invalid."""


class AcquisitionMode(StrEnum):
    """Supported historical data acquisition modes."""

    ONLINE = "online"
    CACHE_ONLY = "cache_only"
    SNAPSHOT_ONLY = "snapshot_only"


class AuthenticationMethod(StrEnum):
    """Supported FastF1 authentication selections."""

    DEFAULT = "default"
    PASSWORD = "password"
    BROWSER = "browser"


def _validate_finite_number(
    name: str,
    value: float,
) -> None:
    """Validate a finite numeric configuration value."""

    if type(value) not in (int, float):
        raise FastF1ConfigurationError(f"{name} must be numeric.")

    try:
        finite = math.isfinite(value)

    except OverflowError as exc:
        raise FastF1ConfigurationError(f"{name} exceeds the supported numeric range.") from exc

    if not finite:
        raise FastF1ConfigurationError(f"{name} must be finite.")


@dataclass(frozen=True, slots=True)
class FastF1RetryConfig:
    """Bounded retry policy for transient acquisition failures."""

    max_attempts: int = 3
    initial_delay_seconds: float = 1.0
    backoff_multiplier: float = 2.0
    maximum_delay_seconds: float = 30.0

    def __post_init__(self) -> None:
        if type(self.max_attempts) is not int:
            raise FastF1ConfigurationError("Maximum attempts must be an integer.")

        if not 1 <= self.max_attempts <= 10:
            raise FastF1ConfigurationError("Maximum attempts must be between 1 and 10.")

        values = {
            "initial_delay_seconds": self.initial_delay_seconds,
            "backoff_multiplier": self.backoff_multiplier,
            "maximum_delay_seconds": self.maximum_delay_seconds,
        }

        for name, value in values.items():
            _validate_finite_number(name, value)

        if self.initial_delay_seconds <= 0:
            raise FastF1ConfigurationError("Initial retry delay must be positive.")

        if self.backoff_multiplier < 1:
            raise FastF1ConfigurationError("Backoff multiplier must be at least 1.")

        if self.maximum_delay_seconds < self.initial_delay_seconds:
            raise FastF1ConfigurationError("Maximum retry delay cannot be below the initial delay.")

        if self.maximum_delay_seconds > MAX_RETRY_DELAY_SECONDS:
            raise FastF1ConfigurationError("Maximum retry delay exceeds the supported limit.")

    def delay_after_failure(
        self,
        failed_attempt: int,
    ) -> float:
        """Calculate the delay before the next permitted attempt."""

        if type(failed_attempt) is not int:
            raise FastF1ConfigurationError("Failed attempt must be an integer.")

        if not 1 <= failed_attempt < self.max_attempts:
            raise FastF1ConfigurationError("No retry is permitted for this attempt.")

        delay = float(self.initial_delay_seconds)
        multiplier = float(self.backoff_multiplier)
        maximum = float(self.maximum_delay_seconds)

        for _ in range(failed_attempt - 1):
            if delay >= maximum / multiplier:
                return maximum

            delay *= multiplier

        return min(delay, maximum)


@dataclass(frozen=True, slots=True)
class FastF1AcquisitionConfig:
    """Immutable configuration for historical acquisition."""

    mode: AcquisitionMode = AcquisitionMode.ONLINE

    authentication_method: AuthenticationMethod = AuthenticationMethod.DEFAULT

    cache_dir: Path | str = Path("data/cache/fastf1")

    raw_dir: Path | str = Path("data/raw/fastf1")

    force_renew: bool = False

    ignore_cache_version: bool = False

    use_requests_cache: bool = True

    lock_timeout_seconds: float = 60.0

    retry: FastF1RetryConfig = FastF1RetryConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.mode, AcquisitionMode):
            raise FastF1ConfigurationError("Invalid acquisition mode.")

        if not isinstance(
            self.authentication_method,
            AuthenticationMethod,
        ):
            raise FastF1ConfigurationError("Invalid authentication method.")

        for name in (
            "force_renew",
            "ignore_cache_version",
            "use_requests_cache",
        ):
            if type(getattr(self, name)) is not bool:
                raise FastF1ConfigurationError(f"{name} must be a boolean.")

        _validate_finite_number(
            "Lock timeout",
            self.lock_timeout_seconds,
        )

        if self.lock_timeout_seconds <= 0:
            raise FastF1ConfigurationError("Lock timeout must be finite and positive.")

        if self.lock_timeout_seconds > MAX_LOCK_TIMEOUT_SECONDS:
            raise FastF1ConfigurationError("Lock timeout exceeds the supported limit.")

        if not isinstance(
            self.retry,
            FastF1RetryConfig,
        ):
            raise FastF1ConfigurationError("Invalid retry configuration.")

        if self.mode != AcquisitionMode.ONLINE:
            if self.force_renew:
                raise FastF1ConfigurationError("Cache renewal requires online acquisition.")

            if self.authentication_method != AuthenticationMethod.DEFAULT:
                raise FastF1ConfigurationError(
                    "Explicit authentication requires online acquisition."
                )

        if self.mode == AcquisitionMode.CACHE_ONLY and not self.use_requests_cache:
            raise FastF1ConfigurationError("Cache-only acquisition requires HTTP caching.")

        for name in ("cache_dir", "raw_dir"):
            value = getattr(self, name)

            try:
                normalized = normalize_directory_path(value)

            except (
                FilesystemSafetyError,
                OSError,
                RuntimeError,
            ) as exc:
                raise FastF1ConfigurationError(f"Invalid or unsafe {name}.") from exc

            object.__setattr__(
                self,
                name,
                normalized,
            )

        cache_path = Path(self.cache_dir)
        raw_path = Path(self.raw_dir)

        if (
            cache_path == raw_path
            or cache_path.is_relative_to(raw_path)
            or raw_path.is_relative_to(cache_path)
        ):
            raise FastF1ConfigurationError("Cache and raw storage directories must not overlap.")

    @property
    def uses_provider(self) -> bool:
        return self.mode != AcquisitionMode.SNAPSHOT_ONLY

    @property
    def permits_network(self) -> bool:
        """Return the intended network-access policy."""

        return self.mode == AcquisitionMode.ONLINE

    @property
    def permits_authentication(self) -> bool:
        return self.mode == AcquisitionMode.ONLINE
