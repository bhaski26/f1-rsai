from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass

CANONICAL_COLLECTION_VERSION = 1

_DIGEST = re.compile(r"[0-9a-f]{64}")


class CanonicalCollectionError(ValueError):
    pass


def validate_collection_digest(
    value: str,
) -> None:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise CanonicalCollectionError("Invalid collection SHA-256 digest.")


def encode_collection_payload(
    payload: dict[str, object],
) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class CanonicalCollectionEntry:
    season: int

    round_number: int

    snapshot_manifest_sha256: str

    canonical_fingerprint: str

    lap_count: int

    driver_count: int

    def __post_init__(self) -> None:
        if type(self.season) is not int or self.season < 1950:
            raise CanonicalCollectionError("Invalid collection season.")

        for name in (
            "round_number",
            "lap_count",
            "driver_count",
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 1:
                raise CanonicalCollectionError(f"Invalid collection entry: {name}.")

        validate_collection_digest(self.snapshot_manifest_sha256)

        validate_collection_digest(self.canonical_fingerprint)

    @property
    def race_key(self) -> tuple[int, int]:
        return self.season, self.round_number

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CanonicalCollectionManifest:
    acquisition_manifest_fingerprint: str

    acquisition_dataset_fingerprint: str

    canonical_dataset_fingerprint: str

    requested_races: int

    entries: tuple[CanonicalCollectionEntry, ...]

    def __post_init__(self) -> None:
        for digest in (
            self.acquisition_manifest_fingerprint,
            self.acquisition_dataset_fingerprint,
            self.canonical_dataset_fingerprint,
        ):
            validate_collection_digest(digest)

        if type(self.requested_races) is not int or self.requested_races < 1:
            raise CanonicalCollectionError("Invalid requested race count.")

        if not self.entries:
            raise CanonicalCollectionError("Canonical collection cannot be empty.")

        if len(self.entries) > self.requested_races:
            raise CanonicalCollectionError("Collection exceeds requested race inventory.")

        keys = tuple(entry.race_key for entry in self.entries)

        if len(set(keys)) != len(keys):
            raise CanonicalCollectionError("Duplicate canonical collection race.")

        if keys != tuple(sorted(keys)):
            raise CanonicalCollectionError("Canonical collection must be chronological.")

        fingerprints = tuple(entry.canonical_fingerprint for entry in self.entries)

        if len(set(fingerprints)) != len(fingerprints):
            raise CanonicalCollectionError("Duplicate canonical dataset fingerprint.")

    @property
    def race_count(self) -> int:
        return len(self.entries)

    @property
    def lap_count(self) -> int:
        return sum(entry.lap_count for entry in self.entries)

    @property
    def seasons(self) -> tuple[int, ...]:
        return tuple(sorted({entry.season for entry in self.entries}))

    @property
    def complete(self) -> bool:
        return self.race_count == self.requested_races

    @property
    def coverage_fraction(self) -> float:
        return self.race_count / self.requested_races

    @property
    def canonical_fingerprints(
        self,
    ) -> tuple[str, ...]:
        return tuple(entry.canonical_fingerprint for entry in self.entries)

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": (CANONICAL_COLLECTION_VERSION),
            "acquisition_manifest_fingerprint": (self.acquisition_manifest_fingerprint),
            "acquisition_dataset_fingerprint": (self.acquisition_dataset_fingerprint),
            "canonical_dataset_fingerprint": (self.canonical_dataset_fingerprint),
            "requested_races": self.requested_races,
            "race_count": self.race_count,
            "lap_count": self.lap_count,
            "seasons": list(self.seasons),
            "complete": self.complete,
            "coverage_fraction": self.coverage_fraction,
            "entries": [entry.payload() for entry in self.entries],
        }

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(encode_collection_payload(self.payload())).hexdigest()
