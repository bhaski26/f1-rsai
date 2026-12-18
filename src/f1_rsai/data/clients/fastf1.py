from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import sleep

import fastf1
import pandas as pd

from f1_rsai.data.fastf1_auth import (
    AUTHENTICATION_RESET_FAILURE_NOTE,
    FastF1AuthenticationManager,
)
from f1_rsai.data.fastf1_cache import FastF1CacheManager
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_contract import (
    FASTF1_REQUIRED_COLUMNS,
    FastF1ContractError,
    validate_fastf1_table,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
    classify_acquisition_failure,
    is_retryable_failure,
)
from f1_rsai.data.fastf1_lifecycle import (
    copy_lifecycle_failures,
    has_lifecycle_failure,
)
from f1_rsai.data.fastf1_snapshot_catalog import SnapshotSelection


class FastF1ClientError(RuntimeError):
    """Raised when FastF1 session acquisition fails."""

    def __init__(
        self,
        message: str,
        *,
        kind: AcquisitionFailureKind = AcquisitionFailureKind.UNKNOWN,
        retryable: bool = False,
        attempts: int = 1,
    ) -> None:
        super().__init__(message)

        self.kind = kind
        self.retryable = retryable
        self.attempts = attempts


@dataclass(frozen=True, slots=True)
class FastF1SessionRequest:
    """Identify a historical Formula 1 race session."""

    season: int
    round: int

    def __post_init__(self) -> None:
        if type(self.season) is not int:
            raise ValueError("Season must be an integer.")

        if not 2018 <= self.season <= datetime.now(UTC).year:
            raise ValueError("Season must be within the supported historical range.")

        if type(self.round) is not int or self.round < 1:
            raise ValueError("Round must be a positive integer.")


@dataclass(frozen=True, slots=True)
class FastF1SessionData:
    """Provider-level historical race data.

    session_date preserves the provider's session date.
    retrieved_at records when the client acquired the data,
    including acquisitions served from the provider cache.
    """

    request: FastF1SessionRequest
    event_name: str
    session_name: str
    session_date: datetime
    retrieved_at: datetime
    provider_version: str

    laps: pd.DataFrame
    weather: pd.DataFrame
    race_control_messages: pd.DataFrame
    results: pd.DataFrame


class FastF1Client:
    """Client for historical Formula 1 race session data.

    Provider operations are serialized through the shared
    cache manager.

    Automatic retries are restricted to transient failures
    during online acquisition.
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        *,
        config: FastF1AcquisitionConfig | None = None,
    ) -> None:
        if cache_dir is not None and config is not None:
            raise ValueError("Provide either cache_dir or config, not both.")

        if config is None:
            config = FastF1AcquisitionConfig(
                cache_dir=(cache_dir if cache_dir is not None else Path("data/cache/fastf1"))
            )

        if not isinstance(
            config,
            FastF1AcquisitionConfig,
        ):
            raise TypeError("config must be a FastF1AcquisitionConfig.")

        self.config = config
        self.cache_dir = Path(config.cache_dir)

        self.cache_manager = FastF1CacheManager(config)

        self.authentication_manager = FastF1AuthenticationManager()

    @staticmethod
    def _validate_table(
        name: str,
        table: pd.DataFrame,
        required_columns: set[str],
    ) -> None:
        """Validate a provider table before conversion."""

        if not isinstance(table, pd.DataFrame):
            raise FastF1ClientError(
                f"{name} must be a pandas DataFrame.",
                kind=AcquisitionFailureKind.INVALID_DATA,
            )

        if table.empty:
            raise FastF1ClientError(
                f"{name} contains no records.",
                kind=AcquisitionFailureKind.MISSING_DATA,
            )

        if not table.columns.is_unique:
            raise FastF1ClientError(
                f"{name} contains duplicate columns.",
                kind=AcquisitionFailureKind.INVALID_DATA,
            )

        missing_columns = required_columns.difference(table.columns)

        if missing_columns:
            raise FastF1ClientError(
                f"{name} is missing required columns: " + ", ".join(sorted(missing_columns)),
                kind=AcquisitionFailureKind.INVALID_DATA,
            )

    def _prepare_table(
        self,
        name: str,
        display_name: str,
        table: pd.DataFrame,
    ) -> pd.DataFrame:
        """Validate and defensively copy a provider table."""

        self._validate_table(
            display_name,
            table,
            set(FASTF1_REQUIRED_COLUMNS[name]),
        )

        try:
            validate_fastf1_table(name, table)

        except FastF1ContractError as exc:
            raise FastF1ClientError(
                f"{display_name}: {exc}",
                kind=AcquisitionFailureKind.INVALID_DATA,
            ) from exc

        return pd.DataFrame(table).copy(deep=True)

    @staticmethod
    def _failure_kind(
        error: BaseException,
    ) -> AcquisitionFailureKind:
        """Preserve structured client errors and provider causes."""

        if isinstance(error, FastF1ClientError) and error.kind != AcquisitionFailureKind.UNKNOWN:
            return error.kind

        return classify_acquisition_failure(error)

    @staticmethod
    def _authentication_reset_failed(
        error: BaseException,
    ) -> bool:
        """Detect uncertain authentication state after failure."""

        return AUTHENTICATION_RESET_FAILURE_NOTE in getattr(
            error,
            "__notes__",
            (),
        )

    def fetch_race(
        self,
        request: FastF1SessionRequest,
        *,
        selection: SnapshotSelection | None = None,
    ) -> FastF1SessionData:
        """Acquire historical race data using configured policies."""

        if not isinstance(
            request,
            FastF1SessionRequest,
        ):
            raise FastF1ClientError(
                "Invalid race acquisition request.",
                kind=AcquisitionFailureKind.INVALID_REQUEST,
                attempts=0,
            )

        if self.config.mode is AcquisitionMode.SNAPSHOT_ONLY:
            from f1_rsai.data.fastf1_snapshot_dispatch import (
                acquire_snapshot,
            )

            try:
                return acquire_snapshot(
                    request,
                    self.config.raw_dir,
                    selection,
                )

            except Exception as exc:
                raise FastF1ClientError(
                    "Unable to acquire historical snapshot.",
                    kind=self._failure_kind(exc),
                    retryable=False,
                    attempts=1,
                ) from exc

        if selection is not None:
            raise FastF1ClientError(
                "Snapshot selection requires snapshot-only mode.",
                kind=AcquisitionFailureKind.CONFIGURATION,
                retryable=False,
                attempts=0,
            )

        if self.config.mode is AcquisitionMode.CACHE_ONLY:
            from f1_rsai.data.fastf1_cache_dispatch import (
                acquire_cached_session,
            )
            from f1_rsai.data.fastf1_cache_subprocess import (
                FastF1CacheSubprocessError,
            )

            try:
                return acquire_cached_session(
                    request,
                    self.config,
                )

            except FastF1CacheSubprocessError as exc:
                raise FastF1ClientError(
                    str(exc),
                    kind=exc.kind,
                    retryable=False,
                    attempts=1,
                ) from exc

            except Exception as exc:
                raise FastF1ClientError(
                    "Cache-only acquisition failed.",
                    kind=self._failure_kind(exc),
                    retryable=False,
                    attempts=1,
                ) from exc

        max_attempts = self.config.retry.max_attempts

        for attempt in range(1, max_attempts + 1):
            try:
                return self._acquire_once(request)

            except Exception as exc:
                kind = self._failure_kind(exc)

                reset_failed = self._authentication_reset_failed(exc)

                retryable = (
                    self.config.mode == AcquisitionMode.ONLINE
                    and is_retryable_failure(kind)
                    and not self.config.force_renew
                    and not reset_failed
                    and not has_lifecycle_failure(exc)
                )

                if not retryable or attempt == max_attempts:
                    if isinstance(exc, FastF1ClientError):
                        exc.kind = kind
                        exc.attempts = attempt
                        exc.retryable = retryable
                        copy_lifecycle_failures(exc, exc)

                        raise

                    failure = FastF1ClientError(
                        f"Failed to acquire race session " f"{request.season}/{request.round}.",
                        kind=kind,
                        retryable=retryable,
                        attempts=attempt,
                    )

                    copy_lifecycle_failures(exc, failure)

                    if reset_failed:
                        failure.add_note(AUTHENTICATION_RESET_FAILURE_NOTE)

                    raise failure from exc

                delay = self.config.retry.delay_after_failure(attempt)

                sleep(delay)

        raise AssertionError("Acquisition retry loop terminated unexpectedly.")

    def _acquire_once(
        self,
        request: FastF1SessionRequest,
    ) -> FastF1SessionData:
        """Perform one serialized provider acquisition attempt."""

        with (
            self.cache_manager.provider_context(),
            self.authentication_manager.authentication_context(self.config),
        ):
            return self._fetch_race(request)

    def _fetch_race(
        self,
        request: FastF1SessionRequest,
    ) -> FastF1SessionData:
        """Acquire a race while holding provider locks."""

        session = fastf1.get_session(
            request.season,
            request.round,
            "R",
        )

        session.load(
            laps=True,
            telemetry=False,
            weather=True,
            messages=True,
        )

        raw_event_name = session.event["EventName"]

        if not isinstance(raw_event_name, str) or not raw_event_name.strip():
            raise FastF1ClientError(
                "Event name is unavailable.",
                kind=AcquisitionFailureKind.MISSING_DATA,
            )

        event_name = raw_event_name

        actual_round = int(session.event["RoundNumber"])

        session_name = str(session.name)

        if actual_round != request.round:
            raise FastF1ClientError(
                "Retrieved event round does not match the request.",
                kind=AcquisitionFailureKind.INVALID_DATA,
            )

        if session_name != "Race":
            raise FastF1ClientError(
                "Retrieved session is not a race.",
                kind=AcquisitionFailureKind.INVALID_DATA,
            )

        session_timestamp = pd.Timestamp(session.date)

        if pd.isna(session_timestamp):
            raise FastF1ClientError(
                "Session date is unavailable.",
                kind=AcquisitionFailureKind.MISSING_DATA,
            )

        if session_timestamp.year != request.season:
            raise FastF1ClientError(
                "Retrieved season does not match the request.",
                kind=AcquisitionFailureKind.INVALID_DATA,
            )

        laps = self._prepare_table(
            "laps",
            "Lap data",
            session.laps,
        )

        weather = self._prepare_table(
            "weather",
            "Weather data",
            session.weather_data,
        )

        messages = self._prepare_table(
            "race_control_messages",
            "Race-control messages",
            session.race_control_messages,
        )

        results = self._prepare_table(
            "results",
            "Session results",
            session.results,
        )

        provider_version = str(fastf1.__version__)

        if not provider_version.strip():
            raise FastF1ClientError(
                "Provider version is unavailable.",
                kind=AcquisitionFailureKind.INVALID_DATA,
            )

        return FastF1SessionData(
            request=request,
            event_name=event_name,
            session_name=session_name,
            session_date=session_timestamp.to_pydatetime(),
            retrieved_at=datetime.now(UTC),
            provider_version=provider_version,
            laps=laps,
            weather=weather,
            race_control_messages=messages,
            results=results,
        )
