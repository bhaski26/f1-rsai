from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock

import fastf1
import pandas as pd

from f1_rsai.data.fastf1_contract import (
    FASTF1_REQUIRED_COLUMNS,
    FastF1ContractError,
    validate_fastf1_table,
)

_PROVIDER_LOCK = RLock()


class FastF1ClientError(RuntimeError):
    """Raised when FastF1 session acquisition fails."""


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
    """Client for historical Formula 1 race session data."""

    def __init__(
        self,
        cache_dir: Path | str = "data/cache/fastf1",
    ) -> None:
        self.cache_dir = Path(cache_dir).resolve()

    def _configure_cache(self) -> None:
        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        fastf1.Cache.configure(
            cache_dir=str(self.cache_dir),
        )

    @staticmethod
    def _validate_table(
        name: str,
        table: pd.DataFrame,
        required_columns: set[str],
    ) -> None:
        """Validate a provider table before conversion."""

        if not isinstance(table, pd.DataFrame):
            raise FastF1ClientError(f"{name} must be a pandas DataFrame.")

        if table.empty:
            raise FastF1ClientError(f"{name} contains no records.")

        if not table.columns.is_unique:
            raise FastF1ClientError(f"{name} contains duplicate columns.")

        missing_columns = required_columns.difference(table.columns)

        if missing_columns:
            raise FastF1ClientError(
                f"{name} is missing required columns: " + ", ".join(sorted(missing_columns))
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
            validate_fastf1_table(
                name,
                table,
            )

        except FastF1ContractError as exc:
            raise FastF1ClientError(f"{display_name}: {exc}") from exc

        return pd.DataFrame(table).copy(deep=True)

    def fetch_race(
        self,
        request: FastF1SessionRequest,
    ) -> FastF1SessionData:
        """Acquire timing and contextual data for a race."""

        try:
            with _PROVIDER_LOCK:
                return self._fetch_race(request)

        except FastF1ClientError:
            raise

        except Exception as exc:
            raise FastF1ClientError(
                f"Failed to acquire race session " f"{request.season}/{request.round}."
            ) from exc

    def _fetch_race(
        self,
        request: FastF1SessionRequest,
    ) -> FastF1SessionData:
        """Acquire a race while holding the provider lock."""

        self._configure_cache()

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
            raise FastF1ClientError("Event name is unavailable.")

        event_name = raw_event_name

        actual_round = int(session.event["RoundNumber"])

        session_name = str(session.name)

        if actual_round != request.round:
            raise FastF1ClientError("Retrieved event round does not match the request.")

        if session_name != "Race":
            raise FastF1ClientError("Retrieved session is not a race.")

        session_timestamp = pd.Timestamp(session.date)

        if pd.isna(session_timestamp):
            raise FastF1ClientError("Session date is unavailable.")

        if session_timestamp.year != request.season:
            raise FastF1ClientError("Retrieved season does not match the request.")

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
            raise FastF1ClientError("Provider version is unavailable.")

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
