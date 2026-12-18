from __future__ import annotations

import sqlite3
from enum import StrEnum

import requests
from fastf1.exceptions import (
    DataNotLoadedError,
    ErgastInvalidRequestError,
    ErgastJsonError,
    F1AuthError,
    FastF1CriticalError,
    FuzzyMatchError,
    NoLapDataError,
    RateLimitExceededError,
)
from filelock import Timeout

from f1_rsai.data.fastf1_auth import (
    FastF1AuthenticationError,
)
from f1_rsai.data.fastf1_cache_cleanup import (
    FastF1CleanupError,
)
from f1_rsai.data.fastf1_config import (
    FastF1ConfigurationError,
)
from f1_rsai.data.fastf1_contract import (
    FastF1ContractError,
)
from f1_rsai.data.fastf1_lifecycle import (
    FastF1LifecycleError,
)
from f1_rsai.data.fastf1_provider_state import (
    FastF1ProviderStateError,
)
from f1_rsai.data.fastf1_snapshot_errors import (
    FastF1SnapshotIdentityError,
    FastF1SnapshotMissingError,
    FastF1SnapshotRequestError,
    FastF1SnapshotSelectionError,
    FastF1SnapshotStorageError,
)


class AcquisitionFailureKind(StrEnum):
    """Machine-readable acquisition failure categories."""

    CONFIGURATION = "configuration"
    AUTHENTICATION = "authentication"
    RATE_LIMIT = "rate_limit"
    NETWORK = "network"
    TIMEOUT = "timeout"
    INVALID_REQUEST = "invalid_request"
    MISSING_DATA = "missing_data"
    INVALID_DATA = "invalid_data"
    STORAGE = "storage"
    LOCK_TIMEOUT = "lock_timeout"
    PROVIDER = "provider"
    UNKNOWN = "unknown"


class FastF1AcquisitionError(RuntimeError):
    """Acquisition failure with structured diagnostic information."""

    def __init__(
        self,
        message: str,
        *,
        kind: AcquisitionFailureKind,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)

        self.kind = kind
        self.retryable = retryable


def _classify_single_exception(
    error: BaseException,
) -> AcquisitionFailureKind:
    from f1_rsai.data.validation.fastf1_raw import (
        FastF1RawStorageError,
        FastF1RawValidationError,
    )

    if isinstance(error, FastF1RawStorageError):
        return AcquisitionFailureKind.STORAGE

    if isinstance(error, FastF1RawValidationError):
        return AcquisitionFailureKind.INVALID_DATA

    if isinstance(error, FastF1AcquisitionError):
        return error.kind

    if isinstance(
        error,
        (
            FastF1ConfigurationError,
            FastF1SnapshotSelectionError,
        ),
    ):
        return AcquisitionFailureKind.CONFIGURATION

    if isinstance(error, FastF1SnapshotRequestError):
        return AcquisitionFailureKind.INVALID_REQUEST

    if isinstance(error, FastF1SnapshotMissingError):
        return AcquisitionFailureKind.MISSING_DATA

    if isinstance(error, FastF1SnapshotIdentityError):
        return AcquisitionFailureKind.INVALID_DATA

    if isinstance(error, FastF1SnapshotStorageError):
        return AcquisitionFailureKind.STORAGE

    if isinstance(
        error,
        (
            F1AuthError,
            FastF1AuthenticationError,
        ),
    ):
        return AcquisitionFailureKind.AUTHENTICATION

    if isinstance(error, RateLimitExceededError):
        return AcquisitionFailureKind.RATE_LIMIT

    if isinstance(error, Timeout):
        return AcquisitionFailureKind.LOCK_TIMEOUT

    if isinstance(error, requests.exceptions.Timeout):
        return AcquisitionFailureKind.TIMEOUT

    if isinstance(error, requests.exceptions.SSLError):
        return AcquisitionFailureKind.PROVIDER

    if isinstance(error, requests.exceptions.ConnectionError):
        return AcquisitionFailureKind.NETWORK

    if isinstance(error, requests.exceptions.HTTPError):
        response = error.response

        if response is None:
            return AcquisitionFailureKind.PROVIDER

        status = response.status_code

        if status in (401, 403):
            return AcquisitionFailureKind.AUTHENTICATION

        if status == 429:
            return AcquisitionFailureKind.RATE_LIMIT

        if status == 408:
            return AcquisitionFailureKind.TIMEOUT

        if status in (500, 502, 503, 504):
            return AcquisitionFailureKind.NETWORK

        if 400 <= status < 500:
            return AcquisitionFailureKind.INVALID_REQUEST

        return AcquisitionFailureKind.PROVIDER

    if isinstance(
        error,
        (
            ErgastInvalidRequestError,
            FuzzyMatchError,
        ),
    ):
        return AcquisitionFailureKind.INVALID_REQUEST

    if isinstance(
        error,
        (
            NoLapDataError,
            DataNotLoadedError,
        ),
    ):
        return AcquisitionFailureKind.MISSING_DATA

    if isinstance(
        error,
        (
            FastF1ContractError,
            ErgastJsonError,
        ),
    ):
        return AcquisitionFailureKind.INVALID_DATA

    if isinstance(error, FastF1CriticalError):
        return AcquisitionFailureKind.PROVIDER

    if isinstance(error, requests.exceptions.RequestException):
        return AcquisitionFailureKind.PROVIDER

    if isinstance(
        error,
        (
            FastF1ProviderStateError,
            FastF1LifecycleError,
        ),
    ):
        return AcquisitionFailureKind.PROVIDER

    if isinstance(
        error,
        (
            OSError,
            sqlite3.Error,
            FastF1CleanupError,
        ),
    ):
        return AcquisitionFailureKind.STORAGE

    return AcquisitionFailureKind.UNKNOWN


def classify_acquisition_failure(
    error: BaseException,
) -> AcquisitionFailureKind:
    """Classify a failure, including explicitly chained causes."""

    visited: set[int] = set()

    current: BaseException | None = error

    while current is not None:
        identity = id(current)

        if identity in visited:
            break

        visited.add(identity)

        kind = _classify_single_exception(current)

        if kind != AcquisitionFailureKind.UNKNOWN:
            return kind

        current = current.__cause__

    return AcquisitionFailureKind.UNKNOWN


def is_retryable_failure(
    kind: AcquisitionFailureKind,
) -> bool:
    """Allow automatic retries only for selected transient failures."""

    return kind in {
        AcquisitionFailureKind.NETWORK,
        AcquisitionFailureKind.TIMEOUT,
    }
