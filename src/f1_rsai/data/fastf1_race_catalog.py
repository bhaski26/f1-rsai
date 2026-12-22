from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest


class FastF1RaceCatalogError(ValueError):
    """Raised when race catalog information is invalid."""


@dataclass(frozen=True, slots=True)
class FastF1RaceEvent:
    """Historical race identity and schedule metadata."""

    season: int
    round_number: int
    event_name: str
    country: str
    location: str
    scheduled_at: datetime

    def __post_init__(self) -> None:
        FastF1SessionRequest(
            season=self.season,
            round=self.round_number,
        )

        for name in (
            "event_name",
            "country",
            "location",
        ):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise FastF1RaceCatalogError(f"{name} must be a nonempty string.")

            object.__setattr__(
                self,
                name,
                value.strip(),
            )

        if not isinstance(self.scheduled_at, datetime):
            raise FastF1RaceCatalogError("Scheduled time must be a datetime.")

        if self.scheduled_at.utcoffset() is None:
            raise FastF1RaceCatalogError("Scheduled time must be timezone-aware.")

        normalized = self.scheduled_at.astimezone(UTC)

        if normalized.year != self.season:
            raise FastF1RaceCatalogError("Scheduled time does not match the race season.")

        object.__setattr__(
            self,
            "scheduled_at",
            normalized,
        )

    @property
    def request(self) -> FastF1SessionRequest:
        return FastF1SessionRequest(
            season=self.season,
            round=self.round_number,
        )

    @property
    def race_key(self) -> str:
        return f"{self.season}_{self.round_number}_race"


@dataclass(frozen=True, slots=True)
class FastF1RaceCatalog:
    """Immutable collection of validated historical races."""

    events: tuple[FastF1RaceEvent, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.events, tuple):
            raise FastF1RaceCatalogError("Catalog events must be a tuple.")

        identities: set[tuple[int, int]] = set()

        for event in self.events:
            if not isinstance(event, FastF1RaceEvent):
                raise FastF1RaceCatalogError("Invalid catalog event.")

            identity = (
                event.season,
                event.round_number,
            )

            if identity in identities:
                raise FastF1RaceCatalogError(f"Duplicate race identity: {identity}.")

            identities.add(identity)

        ordered = tuple(
            sorted(
                self.events,
                key=lambda event: (
                    event.season,
                    event.round_number,
                ),
            )
        )

        object.__setattr__(
            self,
            "events",
            ordered,
        )

    @property
    def seasons(self) -> tuple[int, ...]:
        return tuple(sorted({event.season for event in self.events}))

    @property
    def requests(self) -> tuple[FastF1SessionRequest, ...]:
        return tuple(event.request for event in self.events)

    def for_season(
        self,
        season: int,
    ) -> FastF1RaceCatalog:
        FastF1SessionRequest(
            season=season,
            round=1,
        )

        return FastF1RaceCatalog(
            events=tuple(event for event in self.events if event.season == season)
        )

    def get(
        self,
        request: FastF1SessionRequest,
    ) -> FastF1RaceEvent:
        if not isinstance(
            request,
            FastF1SessionRequest,
        ):
            raise FastF1RaceCatalogError("Invalid race request.")

        for event in self.events:
            if event.request == request:
                return event

        raise FastF1RaceCatalogError(f"Race not found: " f"{request.season}/{request.round}.")

    def before(
        self,
        cutoff: datetime,
    ) -> FastF1RaceCatalog:
        if not isinstance(cutoff, datetime):
            raise FastF1RaceCatalogError("Cutoff must be a datetime.")

        if cutoff.utcoffset() is None:
            raise FastF1RaceCatalogError("Cutoff must be timezone-aware.")

        normalized = cutoff.astimezone(UTC)

        return FastF1RaceCatalog(
            events=tuple(event for event in self.events if event.scheduled_at < normalized)
        )
