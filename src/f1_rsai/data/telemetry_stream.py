"""Immutable telemetry journals, as-of views and bounded JSON-lines replay."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator

from pydantic import ValidationError, model_validator

from f1_rsai.data.canonical_race import (
    NonNegativeInteger,
    PositiveInteger,
    SessionIdentity,
)
from f1_rsai.data.telemetry_contract import (
    TelemetryEnvelope,
    TelemetryIdentity,
    TelemetryModel,
    TelemetryStreamKey,
    telemetry_fingerprint,
)

DEFAULT_MAXIMUM_RECORDS = 100_000

DEFAULT_MAXIMUM_LINE_BYTES = 65_536

DEFAULT_MAXIMUM_INPUT_BYTES = 64 * 1024 * 1024


class TelemetryStreamError(ValueError):
    """Invalid or conflicting telemetry history."""


def validate_clock(value: int) -> None:
    if type(value) is not int or value < 0:
        raise TelemetryStreamError("Telemetry clock must be a nonnegative integer.")


def validate_history(
    session: SessionIdentity,
    records: tuple[TelemetryEnvelope, ...],
) -> None:
    identities: set[TelemetryIdentity] = set()

    sequences: set[tuple[str, int]] = set()

    previous = -1

    for record in records:
        if record.session != session:
            raise TelemetryStreamError("Telemetry session mismatch.")

        if record.available_time_ms < previous:
            raise TelemetryStreamError("Telemetry history is not in availability order.")

        if record.identity in identities:
            raise TelemetryStreamError("Duplicate telemetry record identity.")

        identities.add(record.identity)

        if record.source_sequence is not None:
            sequence = (
                record.source,
                record.source_sequence,
            )

            if sequence in sequences:
                raise TelemetryStreamError("Duplicate telemetry source sequence.")

            sequences.add(sequence)

        previous = record.available_time_ms


class TelemetryView(TelemetryModel):
    """All observations known at a particular availability cutoff."""

    session: SessionIdentity

    cutoff_ms: NonNegativeInteger

    records: tuple[TelemetryEnvelope, ...]

    @model_validator(mode="after")
    def validate_view(self) -> TelemetryView:
        validate_history(
            self.session,
            self.records,
        )

        if any(record.available_time_ms > self.cutoff_ms for record in self.records):
            raise TelemetryStreamError("View contains information unavailable at its cutoff.")

        return self

    @property
    def stream_keys(self) -> tuple[TelemetryStreamKey, ...]:
        return tuple(sorted({record.stream_key for record in self.records}))

    def history_for(
        self,
        key: TelemetryStreamKey,
    ) -> tuple[TelemetryEnvelope, ...]:
        """Retain receipt ordering, including events arriving late."""

        return tuple(record for record in self.records if record.stream_key == key)

    def latest_candidates(
        self,
        key: TelemetryStreamKey,
    ) -> tuple[TelemetryEnvelope, ...]:
        """Return every visible observation at the latest event time."""

        history = self.history_for(key)

        if not history:
            return ()

        newest = max(record.event_time_ms for record in history)

        return tuple(record for record in history if record.event_time_ms == newest)

    def latest(
        self,
        key: TelemetryStreamKey,
    ) -> TelemetryEnvelope | None:
        """Reject disagreement rather than silently assigning source precedence."""

        candidates = self.latest_candidates(key)

        if not candidates:
            return None

        first = candidates[0]

        if any(
            record.observation != first.observation or record.quality_flag != first.quality_flag
            for record in candidates
        ):
            raise TelemetryStreamError(f"Conflicting latest telemetry for {key!r}.")

        return first

    def fingerprint(self) -> str:
        return telemetry_fingerprint(
            self.model_dump(
                mode="json",
            )
        )


class TelemetryJournal(TelemetryModel):
    """Bounded in-memory append-only record history in first-receipt order."""

    session: SessionIdentity

    maximum_records: PositiveInteger = DEFAULT_MAXIMUM_RECORDS

    records: tuple[TelemetryEnvelope, ...] = ()

    @model_validator(mode="after")
    def validate_journal(self) -> TelemetryJournal:
        if len(self.records) > self.maximum_records:
            raise TelemetryStreamError("Telemetry record budget exceeded.")

        validate_history(
            self.session,
            self.records,
        )

        return self

    @property
    def last_available_time_ms(self) -> int | None:
        return self.records[-1].available_time_ms if self.records else None

    def ingest(
        self,
        incoming: tuple[TelemetryEnvelope, ...],
    ) -> TelemetryJournal:
        """Atomically accept new records; identical retransmissions are no-ops.

        Late event times are legitimate. A novel receipt cannot be backdated.
        A retransmission cannot claim earlier availability than the first copy.
        """

        if not isinstance(incoming, tuple):
            raise TelemetryStreamError("Telemetry ingestion requires an immutable batch.")

        accepted = list(self.records)

        prior = {record.identity: record for record in accepted}

        sequences = {
            (
                record.source,
                record.source_sequence,
            )
            for record in accepted
            if record.source_sequence is not None
        }

        last_available = self.last_available_time_ms

        for record in incoming:
            if not isinstance(record, TelemetryEnvelope):
                raise TelemetryStreamError("Invalid telemetry envelope.")

            try:
                record = TelemetryEnvelope.model_validate(record)

            except ValidationError as exc:
                raise TelemetryStreamError("Invalid telemetry envelope.") from exc

            if record.session != self.session:
                raise TelemetryStreamError("Telemetry session mismatch.")

            existing = prior.get(record.identity)

            if existing is not None:
                if (
                    existing.content_fingerprint() != record.content_fingerprint()
                    or record.available_time_ms < existing.available_time_ms
                ):
                    raise TelemetryStreamError("Conflicting telemetry retransmission.")

                continue

            if last_available is not None and record.available_time_ms < last_available:
                raise TelemetryStreamError("New telemetry receipt cannot be backdated.")

            if record.source_sequence is not None:
                sequence = (
                    record.source,
                    record.source_sequence,
                )

                if sequence in sequences:
                    raise TelemetryStreamError("Conflicting telemetry source sequence.")

                sequences.add(sequence)

            if len(accepted) >= self.maximum_records:
                raise TelemetryStreamError("Telemetry record budget exceeded.")

            accepted.append(record)

            prior[record.identity] = record

            last_available = record.available_time_ms

        if len(accepted) == len(self.records):
            return self

        return TelemetryJournal(
            session=self.session,
            maximum_records=self.maximum_records,
            records=tuple(accepted),
        )

    def as_of(
        self,
        cutoff_ms: int,
    ) -> TelemetryView:
        validate_clock(cutoff_ms)

        return TelemetryView(
            session=self.session,
            cutoff_ms=cutoff_ms,
            records=tuple(
                record for record in self.records if record.available_time_ms <= cutoff_ms
            ),
        )

    def fingerprint(self) -> str:
        return telemetry_fingerprint(
            self.model_dump(
                mode="json",
            )
        )


def encode_telemetry_lines(
    journal: TelemetryJournal,
) -> Iterator[str]:
    """Serialize accepted observations, not duplicate delivery attempts."""

    for record in journal.records:
        yield record.model_dump_json() + "\n"


def unique_json_object(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}

    for key, value in pairs:
        if key in result:
            raise TelemetryStreamError("Duplicate telemetry JSON key.")

        result[key] = value

    return result


def reject_json_constant(
    value: str,
) -> None:
    raise TelemetryStreamError(f"Non-finite telemetry JSON constant: {value}")


def replay_telemetry_lines(
    session: SessionIdentity,
    lines: Iterable[str],
    *,
    maximum_records: int = DEFAULT_MAXIMUM_RECORDS,
    maximum_line_bytes: int = DEFAULT_MAXIMUM_LINE_BYTES,
    maximum_input_lines: int = DEFAULT_MAXIMUM_RECORDS,
    maximum_input_bytes: int = DEFAULT_MAXIMUM_INPUT_BYTES,
) -> TelemetryJournal:
    """Decode bounded newline-delimited JSON without sorting or backdating it."""

    for name, limit in (
        (
            "records",
            maximum_records,
        ),
        (
            "line size",
            maximum_line_bytes,
        ),
        (
            "input lines",
            maximum_input_lines,
        ),
        (
            "input bytes",
            maximum_input_bytes,
        ),
    ):
        if type(limit) is not int or limit < 1:
            raise TelemetryStreamError(f"Invalid telemetry {name} budget.")

    incoming = []

    total_bytes = 0

    for index, line in enumerate(
        lines,
        start=1,
    ):
        if index > maximum_input_lines:
            raise TelemetryStreamError("Telemetry input-line budget exceeded.")

        if not isinstance(line, str) or not line.strip():
            raise TelemetryStreamError(f"Missing telemetry JSON at line {index}.")

        try:
            size = len(line.encode("utf-8"))

        except UnicodeError as exc:
            raise TelemetryStreamError(f"Invalid telemetry encoding at line {index}.") from exc

        if size > maximum_line_bytes:
            raise TelemetryStreamError(f"Telemetry line {index} exceeds size budget.")

        total_bytes += size

        if total_bytes > maximum_input_bytes:
            raise TelemetryStreamError("Telemetry input-byte budget exceeded.")

        try:
            decoded = json.loads(
                line,
                object_pairs_hook=unique_json_object,
                parse_constant=reject_json_constant,
            )

            incoming.append(TelemetryEnvelope.model_validate(decoded))

        except (ValueError, RecursionError) as exc:
            raise TelemetryStreamError(f"Invalid telemetry JSON at line {index}.") from exc

    return TelemetryJournal(
        session=session,
        maximum_records=maximum_records,
    ).ingest(tuple(incoming))
