from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
    CanonicalRaceDataset,
)
from f1_rsai.data.canonical_race_quality import (
    CanonicalRaceQualityValidator,
)
from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
    normalize_directory_path,
)

CANONICAL_SCHEMA_VERSION = 3

MAX_CANONICAL_DATASET_BYTES = 256 * 1024 * 1024

DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


class CanonicalRaceStoreError(RuntimeError):
    """Canonical dataset persistence or integrity failure."""


class CanonicalRaceDatasetNotFound(CanonicalRaceStoreError):
    """Requested canonical dataset does not exist."""


def _canonical_json(
    payload: dict[str, Any],
) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _reject_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise CanonicalRaceStoreError(f"Duplicate JSON key: {key}.")

        result[key] = value

    return result


def _reject_nonfinite(value: str) -> None:
    raise CanonicalRaceStoreError(f"Invalid JSON numeric constant: {value}.")


def _digest(encoded: bytes) -> str:
    return hashlib.sha256(encoded).hexdigest()


def encode_canonical_race(
    dataset: CanonicalRaceDataset,
) -> bytes:
    if not isinstance(
        dataset,
        CanonicalRaceDataset,
    ):
        raise TypeError("Expected CanonicalRaceDataset.")

    payload = {
        "schema_version": CANONICAL_SCHEMA_VERSION,
        "dataset_type": "canonical_race",
        "dataset": dataset.model_dump(mode="json"),
    }

    encoded = _canonical_json(payload)

    if len(encoded) > MAX_CANONICAL_DATASET_BYTES:
        raise CanonicalRaceStoreError("Canonical dataset exceeds storage limit.")

    return encoded


def canonical_race_fingerprint(
    dataset: CanonicalRaceDataset,
) -> str:
    return _digest(encode_canonical_race(dataset))


def decode_canonical_race(
    encoded: bytes,
) -> CanonicalRaceDataset:
    if not isinstance(encoded, bytes):
        raise TypeError("Expected encoded dataset bytes.")

    if not encoded or len(encoded) > MAX_CANONICAL_DATASET_BYTES:
        raise CanonicalRaceStoreError("Invalid canonical dataset size.")

    try:
        payload = json.loads(
            encoded,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )

        if not isinstance(payload, dict):
            raise CanonicalRaceStoreError("Canonical dataset must be a JSON object.")

        expected_keys = {
            "schema_version",
            "dataset_type",
            "dataset",
        }

        if set(payload) != expected_keys:
            raise CanonicalRaceStoreError("Invalid canonical dataset envelope.")

        version = payload["schema_version"]

        if type(version) is not int or version != CANONICAL_SCHEMA_VERSION:
            raise CanonicalRaceStoreError("Unsupported canonical schema version.")

        if payload["dataset_type"] != "canonical_race":
            raise CanonicalRaceStoreError("Unexpected canonical dataset type.")

        dataset = CanonicalRaceDataset.model_validate(payload["dataset"])

        if encode_canonical_race(dataset) != encoded:
            raise CanonicalRaceStoreError("Dataset encoding is not canonical.")

        return dataset

    except CanonicalRaceStoreError:
        raise

    except (
        ValueError,
        TypeError,
        UnicodeError,
        RecursionError,
        OverflowError,
    ) as error:
        raise CanonicalRaceStoreError("Unable to decode canonical dataset.") from error


def canonical_multi_race_fingerprint(
    dataset: CanonicalMultiRaceDataset,
) -> str:
    entries = [
        {
            "session_key": race.session.session_key,
            "fingerprint": canonical_race_fingerprint(race),
        }
        for race in dataset.chronological_sessions()
    ]

    return _digest(
        _canonical_json(
            {
                "schema_version": CANONICAL_SCHEMA_VERSION,
                "dataset_type": "canonical_multi_race",
                "races": entries,
            }
        )
    )


class CanonicalRaceStore:
    """Content-addressed canonical race dataset storage."""

    def __init__(
        self,
        directory: Path | str,
    ) -> None:
        self.directory = normalize_directory_path(directory)

        self.lock_path = self.directory / ".canonical-store.lock"

        self.validator = CanonicalRaceQualityValidator()

    def path_for(
        self,
        fingerprint: str,
    ) -> Path:
        if not isinstance(fingerprint, str) or DIGEST_PATTERN.fullmatch(fingerprint) is None:
            raise CanonicalRaceStoreError("Invalid canonical dataset fingerprint.")

        return self.directory / f"{fingerprint}.json"

    def _prepare_directory(self) -> None:
        ensure_safe_ancestry(self.directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        ensure_safe_ancestry(self.directory)

        if not self.directory.is_dir():
            raise CanonicalRaceStoreError("Canonical store path is not a directory.")

        ensure_safe_ancestry(self.lock_path)

        if self.lock_path.exists():
            ensure_regular_file(self.lock_path)

    def _read_bytes(
        self,
        path: Path,
    ) -> bytes:
        ensure_safe_ancestry(path)

        if not path.exists():
            raise CanonicalRaceDatasetNotFound(f"Canonical dataset not found: {path.name}")

        ensure_regular_file(path)

        with path.open("rb") as stream:
            encoded = stream.read(MAX_CANONICAL_DATASET_BYTES + 1)

        if not encoded or len(encoded) > MAX_CANONICAL_DATASET_BYTES:
            raise CanonicalRaceStoreError("Invalid stored canonical dataset size.")

        return encoded

    def _load_path(
        self,
        path: Path,
        fingerprint: str,
    ) -> CanonicalRaceDataset:
        encoded = self._read_bytes(path)

        if _digest(encoded) != fingerprint:
            raise CanonicalRaceStoreError("Canonical dataset fingerprint mismatch.")

        return decode_canonical_race(encoded)

    def load(
        self,
        fingerprint: str,
    ) -> CanonicalRaceDataset:
        path = self.path_for(fingerprint)

        try:
            return self._load_path(
                path,
                fingerprint,
            )

        except CanonicalRaceStoreError:
            raise

        except (OSError, ValueError) as error:
            raise CanonicalRaceStoreError("Unable to load canonical dataset.") from error

    def _publish(
        self,
        destination: Path,
        encoded: bytes,
        fingerprint: str,
    ) -> None:
        staging: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".canonical-",
                suffix=".tmp",
                dir=self.directory,
                delete=False,
            ) as stream:
                staging = Path(stream.name)

                stream.write(encoded)
                stream.flush()

                os.fsync(stream.fileno())

            staged_dataset = self._load_path(
                staging,
                fingerprint,
            )

            if encode_canonical_race(staged_dataset) != encoded:
                raise CanonicalRaceStoreError("Staged canonical dataset verification failed.")

            ensure_safe_ancestry(destination)

            if destination.exists():
                raise CanonicalRaceStoreError("Canonical destination already exists.")

            staging.rename(destination)

        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)

    def save(
        self,
        dataset: CanonicalRaceDataset,
        *,
        require_valid: bool = True,
    ) -> Path:
        if type(require_valid) is not bool:
            raise TypeError("require_valid must be Boolean.")

        if require_valid:
            report = self.validator.validate(dataset)

            if not report.structurally_valid:
                errors = [issue.code for issue in report.issues if issue.severity.value == "error"]

                raise CanonicalRaceStoreError(
                    "Dataset failed quality validation: " + ", ".join(errors)
                )

        encoded = encode_canonical_race(dataset)

        fingerprint = _digest(encoded)

        destination = self.path_for(fingerprint)

        try:
            self._prepare_directory()

            with FileLock(
                str(self.lock_path),
                timeout=60,
            ):
                if destination.exists():
                    existing = self._load_path(
                        destination,
                        fingerprint,
                    )

                    if existing != dataset:
                        raise CanonicalRaceStoreError("Existing dataset differs from input.")

                    return destination

                self._publish(
                    destination,
                    encoded,
                    fingerprint,
                )

                restored = self._load_path(
                    destination,
                    fingerprint,
                )

                if restored != dataset:
                    raise CanonicalRaceStoreError("Published dataset differs from input.")

                return destination

        except CanonicalRaceStoreError:
            raise

        except (OSError, ValueError, Timeout) as error:
            raise CanonicalRaceStoreError("Unable to persist canonical dataset.") from error

    def load_many(
        self,
        fingerprints: tuple[str, ...],
    ) -> CanonicalMultiRaceDataset:
        if not fingerprints:
            raise CanonicalRaceStoreError("At least one fingerprint is required.")

        if len(set(fingerprints)) != len(fingerprints):
            raise CanonicalRaceStoreError("Duplicate dataset fingerprints.")

        try:
            return CanonicalMultiRaceDataset(
                races=tuple(self.load(fingerprint) for fingerprint in fingerprints)
            )

        except CanonicalRaceStoreError:
            raise

        except ValueError as error:
            raise CanonicalRaceStoreError("Invalid multi-race dataset collection.") from error
