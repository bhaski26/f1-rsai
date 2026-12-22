from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import FastF1BatchRequest
from f1_rsai.data.fastf1_batch_manifest import (
    BATCH_MANIFEST_SCHEMA_VERSION,
    FastF1BatchManifest,
    FastF1BatchManifestEntry,
    FastF1BatchManifestError,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
    canonical_provenance_json,
)
from f1_rsai.data.fastf1_batch_result import BatchRaceStatus
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind

MAX_BATCH_MANIFEST_BYTES = 16 * 1024 * 1024

MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "execution_fingerprint",
        "dataset_fingerprint",
        "created_at",
        "coverage",
        "entries",
    }
)

ENTRY_KEYS = frozenset(
    {
        "season",
        "round_number",
        "status",
        "failure_kind",
        "provenance",
    }
)


def _reject_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise FastF1BatchManifestError(f"Duplicate manifest key: {key}")

        result[key] = value

    return result


def _reject_nonfinite(value: str) -> None:
    raise FastF1BatchManifestError(f"Non-finite manifest value: {value}")


def _require_object(
    value: object,
    expected_keys: frozenset[str],
    description: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FastF1BatchManifestError(f"{description} must be an object.")

    if set(value) != expected_keys:
        raise FastF1BatchManifestError(f"{description} has unexpected or missing fields.")

    return value


def _require_string(
    value: object,
    description: str,
) -> str:
    if not isinstance(value, str):
        raise FastF1BatchManifestError(f"{description} must be a string.")

    return value


def _decode_entry(
    value: object,
) -> FastF1BatchManifestEntry:
    payload = _require_object(
        value,
        ENTRY_KEYS,
        "Manifest entry",
    )

    season = payload["season"]
    round_number = payload["round_number"]

    if type(season) is not int:
        raise FastF1BatchManifestError("Entry season must be an integer.")

    if type(round_number) is not int:
        raise FastF1BatchManifestError("Entry round number must be an integer.")

    request = FastF1SessionRequest(
        season,
        round_number,
    )

    status = BatchRaceStatus(
        _require_string(
            payload["status"],
            "Entry status",
        )
    )

    failure_value = payload["failure_kind"]

    failure_kind = (
        None
        if failure_value is None
        else AcquisitionFailureKind(
            _require_string(
                failure_value,
                "Entry failure kind",
            )
        )
    )

    provenance_value = payload["provenance"]

    provenance = None

    if provenance_value is not None:
        if not isinstance(provenance_value, dict):
            raise FastF1BatchManifestError("Entry provenance must be an object.")

        provenance = FastF1SnapshotProvenance.from_payload(provenance_value)

    return FastF1BatchManifestEntry(
        request=request,
        status=status,
        provenance=provenance,
        failure_kind=failure_kind,
    )


def manifest_from_payload(
    value: object,
) -> FastF1BatchManifest:
    """Reconstruct and validate a complete batch manifest."""

    try:
        payload = _require_object(
            value,
            MANIFEST_KEYS,
            "Batch manifest",
        )

        version = payload["schema_version"]

        if type(version) is not int or version != BATCH_MANIFEST_SCHEMA_VERSION:
            raise FastF1BatchManifestError("Unsupported batch manifest schema version.")

        raw_entries = payload["entries"]

        if not isinstance(raw_entries, list):
            raise FastF1BatchManifestError("Manifest entries must be an array.")

        if not 1 <= len(raw_entries) <= 1000:
            raise FastF1BatchManifestError("Manifest entry count is invalid.")

        entries = tuple(_decode_entry(entry) for entry in raw_entries)

        request = FastF1BatchRequest(races=tuple(entry.request for entry in entries))

        created_at = datetime.fromisoformat(
            _require_string(
                payload["created_at"],
                "Manifest creation timestamp",
            )
        )

        execution_fingerprint = _require_string(
            payload["execution_fingerprint"],
            "Execution fingerprint",
        )

        manifest = FastF1BatchManifest(
            request=request,
            execution_fingerprint=execution_fingerprint,
            created_at=created_at,
            entries=entries,
        )

        if canonical_provenance_json(payload) != canonical_provenance_json(manifest.to_payload()):
            raise FastF1BatchManifestError("Manifest payload is inconsistent or non-canonical.")

        return manifest

    except FastF1BatchManifestError:
        raise

    except (TypeError, ValueError, OverflowError) as error:
        raise FastF1BatchManifestError("Invalid batch manifest payload.") from error


def encode_batch_manifest(
    manifest: FastF1BatchManifest,
) -> bytes:
    """Encode a manifest as deterministic UTF-8 JSON."""

    if not isinstance(manifest, FastF1BatchManifest):
        raise FastF1BatchManifestError("Expected a FastF1BatchManifest.")

    encoded = canonical_provenance_json(manifest.to_payload()).encode("utf-8")

    if len(encoded) > MAX_BATCH_MANIFEST_BYTES:
        raise FastF1BatchManifestError("Batch manifest exceeds the size limit.")

    return encoded


def decode_batch_manifest(
    encoded: bytes,
) -> FastF1BatchManifest:
    """Decode strictly canonical, bounded manifest bytes."""

    if not isinstance(encoded, bytes):
        raise FastF1BatchManifestError("Manifest input must be bytes.")

    if not encoded:
        raise FastF1BatchManifestError("Manifest input is empty.")

    if len(encoded) > MAX_BATCH_MANIFEST_BYTES:
        raise FastF1BatchManifestError("Batch manifest exceeds the size limit.")

    try:
        payload = json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )

        manifest = manifest_from_payload(payload)

        if encode_batch_manifest(manifest) != encoded:
            raise FastF1BatchManifestError("Manifest encoding is not canonical.")

        return manifest

    except FastF1BatchManifestError:
        raise

    except (
        UnicodeError,
        ValueError,
        TypeError,
        RecursionError,
    ) as error:
        raise FastF1BatchManifestError("Cannot decode batch manifest.") from error
