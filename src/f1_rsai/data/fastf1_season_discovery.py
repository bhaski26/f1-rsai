from __future__ import annotations

from datetime import UTC, datetime
from numbers import Integral
from time import sleep

import fastf1
import pandas as pd

from f1_rsai.data.clients.fastf1 import (
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_auth import FastF1AuthenticationManager
from f1_rsai.data.fastf1_cache import FastF1CacheManager
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
    is_retryable_failure,
)
from f1_rsai.data.fastf1_lifecycle import (
    copy_lifecycle_failures,
    has_lifecycle_failure,
)
from f1_rsai.data.fastf1_race_catalog import (
    FastF1RaceCatalog,
    FastF1RaceCatalogError,
    FastF1RaceEvent,
)
from f1_rsai.data.fastf1_scheduled_access import (
    FastF1ScheduledAccess,
    provider_failure_kind,
    requires_batch_stop,
)

MAX_DISCOVERY_SEASONS = 50

REQUIRED_SCHEDULE_COLUMNS = frozenset(
    {
        "RoundNumber",
        "EventName",
        "Country",
        "Location",
        "EventFormat",
        "F1ApiSupport",
        *(f"Session{number}" for number in range(1, 6)),
        *(f"Session{number}DateUtc" for number in range(1, 6)),
    }
)


class FastF1SeasonDiscoveryError(FastF1ClientError):
    """Structured season discovery failure."""


class FastF1SeasonDiscovery:
    """Discover historical race schedules using managed provider access."""

    def __init__(
        self,
        config: FastF1AcquisitionConfig,
    ) -> None:
        if not isinstance(
            config,
            FastF1AcquisitionConfig,
        ):
            raise FastF1SeasonDiscoveryError(
                "Invalid acquisition configuration.",
                kind=AcquisitionFailureKind.CONFIGURATION,
                attempts=0,
            )

        if config.mode is not AcquisitionMode.ONLINE:
            raise FastF1SeasonDiscoveryError(
                "Provider-backed discovery requires online mode.",
                kind=AcquisitionFailureKind.CONFIGURATION,
                attempts=0,
            )

        if config.force_renew:
            raise FastF1SeasonDiscoveryError(
                "Season discovery prohibits destructive cache renewal.",
                kind=AcquisitionFailureKind.CONFIGURATION,
                attempts=0,
            )

        self.config = config

        self.cache_manager = FastF1CacheManager(config)

        self.authentication_manager = FastF1AuthenticationManager()

        self.scheduled_access = FastF1ScheduledAccess(config)

    @staticmethod
    def _validate_season(season: int) -> None:
        try:
            FastF1SessionRequest(
                season=season,
                round=1,
            )

        except ValueError as exc:
            raise FastF1SeasonDiscoveryError(
                "Invalid discovery season.",
                kind=AcquisitionFailureKind.INVALID_REQUEST,
                attempts=0,
            ) from exc

    @staticmethod
    def _normalize_cutoff(
        cutoff: datetime | None,
    ) -> datetime:
        if cutoff is None:
            return datetime.now(UTC)

        if not isinstance(cutoff, datetime) or cutoff.utcoffset() is None:
            raise FastF1SeasonDiscoveryError(
                "Discovery cutoff must be timezone-aware.",
                kind=AcquisitionFailureKind.INVALID_REQUEST,
                attempts=0,
            )

        return cutoff.astimezone(UTC)

    @staticmethod
    def _race_start(
        row: pd.Series,
    ) -> datetime:
        slots = [
            number
            for number in range(1, 6)
            if isinstance(row[f"Session{number}"], str) and row[f"Session{number}"] == "Race"
        ]

        if len(slots) != 1:
            raise FastF1RaceCatalogError("Schedule event must identify exactly one race session.")

        value = row[f"Session{slots[0]}DateUtc"]

        if pd.isna(value):
            raise FastF1RaceCatalogError("Race start timestamp is missing.")

        try:
            timestamp = pd.Timestamp(value)

        except (ValueError, TypeError, OverflowError) as exc:
            raise FastF1RaceCatalogError("Invalid race start timestamp.") from exc

        if pd.isna(timestamp):
            raise FastF1RaceCatalogError("Invalid race start timestamp.")

        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")

        return timestamp.to_pydatetime()

    @classmethod
    def parse_schedule(
        cls,
        season: int,
        schedule: pd.DataFrame,
        *,
        cutoff: datetime | None = None,
    ) -> FastF1RaceCatalog:
        """Validate and convert provider schedule data."""

        cls._validate_season(season)
        normalized_cutoff = cls._normalize_cutoff(cutoff)

        if not isinstance(schedule, pd.DataFrame):
            raise FastF1RaceCatalogError("Schedule must be a DataFrame.")

        if schedule.empty:
            raise FastF1RaceCatalogError("Provider schedule is empty.")

        if not schedule.columns.is_unique:
            raise FastF1RaceCatalogError("Schedule contains duplicate columns.")

        missing = REQUIRED_SCHEDULE_COLUMNS.difference(schedule.columns)

        if missing:
            raise FastF1RaceCatalogError("Missing schedule columns: " + ", ".join(sorted(missing)))

        events: list[FastF1RaceEvent] = []
        seen_rounds: set[int] = set()

        for _, row in schedule.iterrows():
            event_format = row["EventFormat"]

            if not isinstance(event_format, str) or not event_format.strip():
                raise FastF1RaceCatalogError("Invalid event format.")

            if event_format == "testing":
                continue

            raw_round = row["RoundNumber"]

            if isinstance(raw_round, bool) or not isinstance(raw_round, Integral):
                raise FastF1RaceCatalogError("Invalid schedule round number.")

            round_number = int(raw_round)

            if round_number < 1:
                raise FastF1RaceCatalogError("Race round must be positive.")

            if round_number in seen_rounds:
                raise FastF1RaceCatalogError("Duplicate schedule race round.")

            seen_rounds.add(round_number)

            scheduled_at = cls._race_start(row)

            event = FastF1RaceEvent(
                season=season,
                round_number=round_number,
                event_name=row["EventName"],
                country=row["Country"],
                location=row["Location"],
                scheduled_at=scheduled_at,
            )

            if event.scheduled_at >= normalized_cutoff:
                continue

            events.append(event)

        return FastF1RaceCatalog(events=tuple(events))

    def _discover_once(
        self,
        season: int,
        cutoff: datetime,
    ) -> FastF1RaceCatalog:
        with (
            self.cache_manager.provider_context(),
            self.authentication_manager.authentication_context(self.config),
        ):
            schedule = fastf1.get_event_schedule(
                season,
                include_testing=False,
                backend="fastf1",
            )

            if getattr(schedule, "year", None) != season:
                raise FastF1RaceCatalogError("Provider schedule season does not match request.")

            return self.parse_schedule(
                season,
                schedule,
                cutoff=cutoff,
            )

    def _scheduled_discovery(
        self,
        season: int,
        cutoff: datetime,
    ) -> FastF1RaceCatalog:
        return self.scheduled_access.execute(
            lambda: self._discover_once(
                season,
                cutoff,
            )
        )

    def discover(
        self,
        season: int,
        *,
        cutoff: datetime | None = None,
    ) -> FastF1RaceCatalog:
        """Discover scheduled races before the supplied cutoff."""

        self._validate_season(season)

        normalized_cutoff = self._normalize_cutoff(cutoff)

        maximum = self.config.retry.max_attempts

        for attempt in range(1, maximum + 1):
            try:
                return self._scheduled_discovery(
                    season,
                    normalized_cutoff,
                )

            except Exception as exc:
                if isinstance(exc, FastF1RaceCatalogError):
                    kind = AcquisitionFailureKind.INVALID_DATA

                else:
                    kind = provider_failure_kind(exc)

                retryable = (
                    is_retryable_failure(kind)
                    and not has_lifecycle_failure(exc)
                    and not requires_batch_stop(exc)
                )

                if not retryable or attempt == maximum:
                    failure = FastF1SeasonDiscoveryError(
                        f"Unable to discover season {season}.",
                        kind=kind,
                        retryable=retryable,
                        attempts=attempt,
                    )

                    copy_lifecycle_failures(
                        exc,
                        failure,
                    )

                    raise failure from exc

                sleep(self.config.retry.delay_after_failure(attempt))

        raise AssertionError("Discovery retry loop terminated unexpectedly.")

    def discover_many(
        self,
        seasons: tuple[int, ...],
        *,
        cutoff: datetime | None = None,
    ) -> FastF1RaceCatalog:
        """Discover multiple seasons in deterministic order."""

        if not isinstance(seasons, tuple) or not seasons or len(seasons) > MAX_DISCOVERY_SEASONS:
            raise FastF1SeasonDiscoveryError(
                "Invalid discovery season collection.",
                kind=AcquisitionFailureKind.INVALID_REQUEST,
                attempts=0,
            )

        for season in seasons:
            self._validate_season(season)

        if len(set(seasons)) != len(seasons):
            raise FastF1SeasonDiscoveryError(
                "Duplicate discovery seasons.",
                kind=AcquisitionFailureKind.INVALID_REQUEST,
                attempts=0,
            )

        normalized_cutoff = self._normalize_cutoff(cutoff)

        events: list[FastF1RaceEvent] = []

        for season in sorted(seasons):
            catalog = self.discover(
                season,
                cutoff=normalized_cutoff,
            )

            events.extend(catalog.events)

        return FastF1RaceCatalog(events=tuple(events))
