from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
)


class FastF1BatchIntentError(ValueError):
    """Raised when an acquisition intent is invalid."""


class AcquisitionIntentStage(StrEnum):
    """Durable stages of an individual acquisition."""

    STARTED = "started"
    PUBLICATION_PENDING = "publication_pending"


def normalize_intent_timestamp(
    value: datetime,
) -> datetime:
    """Validate and normalize an intent timestamp."""

    if not isinstance(value, datetime):
        raise FastF1BatchIntentError("Intent timestamp must be a datetime.")

    if value.tzinfo is None or value.utcoffset() is None:
        raise FastF1BatchIntentError("Intent timestamp must be timezone-aware.")

    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class FastF1AcquisitionIntent:
    """Persistent identity of an unfinished acquisition."""

    request: FastF1SessionRequest
    started_at: datetime

    stage: AcquisitionIntentStage = AcquisitionIntentStage.STARTED

    expected_retrieved_at: datetime | None = None

    manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(
            self.request,
            FastF1SessionRequest,
        ):
            raise FastF1BatchIntentError("Invalid acquisition request.")

        if not isinstance(
            self.stage,
            AcquisitionIntentStage,
        ):
            raise FastF1BatchIntentError("Invalid acquisition intent stage.")

        object.__setattr__(
            self,
            "started_at",
            normalize_intent_timestamp(self.started_at),
        )

        if self.stage is AcquisitionIntentStage.STARTED:
            if self.expected_retrieved_at is not None:
                raise FastF1BatchIntentError(
                    "Started intent cannot contain " "a publication timestamp."
                )

            if self.manifest_sha256 is not None:
                raise FastF1BatchIntentError(
                    "Started intent cannot contain " "a publication digest."
                )

            return

        if self.expected_retrieved_at is None:
            raise FastF1BatchIntentError("Publication intent requires " "a retrieval timestamp.")

        object.__setattr__(
            self,
            "expected_retrieved_at",
            normalize_intent_timestamp(self.expected_retrieved_at),
        )

        if self.manifest_sha256 is not None:
            try:
                FastF1PublicationIdentity(self.manifest_sha256)

            except ValueError as exc:
                raise FastF1BatchIntentError("Invalid publication manifest digest.") from exc

    @classmethod
    def begin(
        cls,
        request: FastF1SessionRequest,
    ) -> FastF1AcquisitionIntent:
        """Create an acquisition intent."""

        return cls(
            request=request,
            started_at=datetime.now(UTC),
        )

    def prepare_publication(
        self,
        retrieved_at: datetime,
        *,
        manifest_sha256: str | None = None,
    ) -> FastF1AcquisitionIntent:
        """Transition to the publication-pending stage."""

        if self.stage is not AcquisitionIntentStage.STARTED:
            raise FastF1BatchIntentError("Publication has already been prepared.")

        return replace(
            self,
            stage=AcquisitionIntentStage.PUBLICATION_PENDING,
            expected_retrieved_at=retrieved_at,
            manifest_sha256=manifest_sha256,
        )

    @property
    def expected_manifest_sha256(self) -> str | None:
        """Return the expected publication manifest digest."""
        return self.manifest_sha256

    @property
    def has_publication_identity(self) -> bool:
        """Whether the intent is bound to a manifest."""
        return self.manifest_sha256 is not None

    @property
    def publication_identity(
        self,
    ) -> FastF1PublicationIdentity | None:
        """Return the captured publication identity."""

        if self.manifest_sha256 is None:
            return None

        return FastF1PublicationIdentity(self.manifest_sha256)

    @property
    def expected_snapshot_name(self) -> str | None:
        """Return the exact expected snapshot directory name."""

        if self.expected_retrieved_at is None:
            return None

        timestamp = self.expected_retrieved_at.strftime("%Y%m%dT%H%M%S%fZ")

        return f"retrieved_{timestamp}"

    def to_payload(self) -> dict[str, object]:
        """Serialize the acquisition intent."""

        payload: dict[str, object] = {
            "season": self.request.season,
            "round_number": self.request.round,
            "started_at": self.started_at.isoformat(),
            "stage": self.stage.value,
            "expected_retrieved_at": (
                self.expected_retrieved_at.isoformat()
                if self.expected_retrieved_at is not None
                else None
            ),
        }

        if self.manifest_sha256 is not None:
            payload["manifest_sha256"] = self.manifest_sha256

        return payload

    @classmethod
    def from_payload(
        cls,
        payload: object,
    ) -> FastF1AcquisitionIntent:
        """Reconstruct and validate a persisted intent."""

        if not isinstance(payload, dict):
            raise FastF1BatchIntentError("Invalid acquisition intent payload.")

        legacy_keys = {
            "season",
            "round_number",
            "started_at",
            "stage",
            "expected_retrieved_at",
        }

        bound_keys = legacy_keys | {"manifest_sha256"}

        if set(payload) not in (
            legacy_keys,
            bound_keys,
        ):
            raise FastF1BatchIntentError("Unexpected acquisition intent fields.")

        try:
            season = payload["season"]
            round_number = payload["round_number"]

            if type(season) is not int:
                raise FastF1BatchIntentError("Invalid intent season.")

            if type(round_number) is not int:
                raise FastF1BatchIntentError("Invalid intent race round.")

            started_at = payload["started_at"]

            if not isinstance(started_at, str):
                raise FastF1BatchIntentError("Invalid intent start timestamp.")

            raw_retrieved_at = payload["expected_retrieved_at"]

            retrieved_at = None

            if raw_retrieved_at is not None:
                if not isinstance(raw_retrieved_at, str):
                    raise FastF1BatchIntentError("Invalid publication timestamp.")

                retrieved_at = datetime.fromisoformat(raw_retrieved_at)

            digest = payload.get("manifest_sha256")

            if "manifest_sha256" in payload and not isinstance(digest, str):
                raise FastF1BatchIntentError("Invalid publication manifest digest.")

            return cls(
                request=FastF1SessionRequest(
                    season=season,
                    round=round_number,
                ),
                started_at=datetime.fromisoformat(started_at),
                stage=AcquisitionIntentStage(payload["stage"]),
                expected_retrieved_at=retrieved_at,
                manifest_sha256=digest,
            )

        except (TypeError, ValueError) as exc:
            raise FastF1BatchIntentError("Invalid persisted acquisition intent.") from exc
