import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import FastF1BatchRequest
from f1_rsai.data.fastf1_batch_manifest import (
    FastF1BatchManifest,
    FastF1BatchManifestEntry,
    FastF1BatchManifestError,
)
from f1_rsai.data.fastf1_batch_manifest_codec import (
    MAX_BATCH_MANIFEST_BYTES,
    decode_batch_manifest,
    encode_batch_manifest,
    manifest_from_payload,
)
from f1_rsai.data.fastf1_batch_manifest_store import (
    FastF1BatchManifestNotFound,
    FastF1BatchManifestStore,
    FastF1BatchManifestStoreError,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
)
from f1_rsai.data.fastf1_batch_result import BatchRaceStatus
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)

CREATED_AT = datetime(
    2026,
    12,
    21,
    12,
    tzinfo=UTC,
)


@pytest.fixture
def reference(tmp_path):
    directory = tmp_path / "raw" / "2024_4_race" / "retrieved_20261221T120000000000Z"

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_bytes(b'{"snapshot":"original"}')

    return FastF1SnapshotReference(
        season=2024,
        round_number=4,
        retrieved_at=CREATED_AT,
        directory=directory,
    )


@pytest.fixture
def manifest(reference):
    first = FastF1SessionRequest(2024, 4)
    second = FastF1SessionRequest(2024, 5)

    return FastF1BatchManifest(
        request=FastF1BatchRequest(races=(first, second)),
        execution_fingerprint="a" * 64,
        created_at=CREATED_AT,
        entries=(
            FastF1BatchManifestEntry(
                request=first,
                status=BatchRaceStatus.REUSED,
                provenance=(FastF1SnapshotProvenance.capture(reference)),
            ),
            FastF1BatchManifestEntry(
                request=second,
                status=BatchRaceStatus.MISSING,
                failure_kind=(AcquisitionFailureKind.MISSING_DATA),
            ),
        ),
    )


@pytest.fixture
def store(tmp_path):
    return FastF1BatchManifestStore(tmp_path / "manifests")


# ------------------------------------------------------------
# Canonical encoding and round-trip validation
# ------------------------------------------------------------


def test_manifest_codec_round_trip(manifest):
    encoded = encode_batch_manifest(manifest)

    restored = decode_batch_manifest(encoded)

    assert restored == manifest
    assert restored.fingerprint == manifest.fingerprint

    assert restored.dataset_fingerprint == manifest.dataset_fingerprint


def test_payload_round_trip(manifest):
    assert manifest_from_payload(manifest.to_payload()) == manifest


def test_encoding_is_deterministic(manifest):
    assert encode_batch_manifest(manifest) == encode_batch_manifest(manifest)


def test_encoding_matches_fingerprint(manifest):
    encoded = encode_batch_manifest(manifest)

    assert hashlib.sha256(encoded).hexdigest() == manifest.fingerprint


@pytest.mark.parametrize(
    "encoded",
    [
        b"",
        b"not-json",
        b"[]",
        b"null",
        b"\xff",
        b'{"schema_version":1,"schema_version":1}',
        b'{"value":NaN}',
        b'{"value":Infinity}',
        b'{"value":-Infinity}',
    ],
)
def test_invalid_encoded_manifest_rejected(encoded):
    with pytest.raises(FastF1BatchManifestError):
        decode_batch_manifest(encoded)


def test_oversized_manifest_rejected():
    encoded = b"x" * (MAX_BATCH_MANIFEST_BYTES + 1)

    with pytest.raises(
        FastF1BatchManifestError,
        match="size limit",
    ):
        decode_batch_manifest(encoded)


def test_noncanonical_encoding_rejected(manifest):
    encoded = json.dumps(
        manifest.to_payload(),
        indent=2,
    ).encode("utf-8")

    with pytest.raises(
        FastF1BatchManifestError,
        match="not canonical",
    ):
        decode_batch_manifest(encoded)


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "execution_fingerprint",
        "dataset_fingerprint",
        "created_at",
        "coverage",
        "entries",
    ],
)
def test_missing_manifest_field_rejected(
    manifest,
    field,
):
    payload = manifest.to_payload()

    del payload[field]

    with pytest.raises(FastF1BatchManifestError):
        manifest_from_payload(payload)


def test_unknown_manifest_field_rejected(manifest):
    payload = manifest.to_payload()

    payload["unexpected"] = True

    with pytest.raises(FastF1BatchManifestError):
        manifest_from_payload(payload)


@pytest.mark.parametrize(
    "version",
    [0, 2, True, "1", None],
)
def test_invalid_schema_version_rejected(
    manifest,
    version,
):
    payload = manifest.to_payload()

    payload["schema_version"] = version

    with pytest.raises(FastF1BatchManifestError):
        manifest_from_payload(payload)


def test_modified_dataset_fingerprint_rejected(manifest):
    payload = manifest.to_payload()

    payload["dataset_fingerprint"] = "b" * 64

    with pytest.raises(FastF1BatchManifestError):
        manifest_from_payload(payload)


def test_modified_coverage_rejected(manifest):
    payload = manifest.to_payload()

    payload["coverage"] = {}

    with pytest.raises(FastF1BatchManifestError):
        manifest_from_payload(payload)


def test_reordered_entries_rejected(manifest):
    payload = manifest.to_payload()

    payload["entries"] = list(reversed(payload["entries"]))

    with pytest.raises(FastF1BatchManifestError):
        manifest_from_payload(payload)


def test_duplicate_race_rejected(manifest):
    payload = manifest.to_payload()

    payload["entries"].append(payload["entries"][0])

    with pytest.raises(FastF1BatchManifestError):
        manifest_from_payload(payload)


def test_invalid_entry_status_rejected(manifest):
    payload = manifest.to_payload()

    payload["entries"][0]["status"] = "unknown"

    with pytest.raises(FastF1BatchManifestError):
        manifest_from_payload(payload)


def test_missing_success_provenance_rejected(manifest):
    payload = manifest.to_payload()

    payload["entries"][0]["provenance"] = None

    with pytest.raises(FastF1BatchManifestError):
        manifest_from_payload(payload)


def test_nested_duplicate_key_rejected(manifest):
    encoded = encode_batch_manifest(manifest)

    encoded = encoded.replace(
        b'"season":2024',
        b'"season":2024,"season":2024',
        1,
    )

    with pytest.raises(
        FastF1BatchManifestError,
        match="Duplicate",
    ):
        decode_batch_manifest(encoded)


# ------------------------------------------------------------
# Immutable storage
# ------------------------------------------------------------


def test_save_and_load(store, manifest):
    path = store.save(manifest)

    assert path.is_file()

    assert path.name == (f"{manifest.fingerprint}.json")

    assert store.load(manifest.fingerprint) == manifest


def test_store_reopening(store, manifest):
    store.save(manifest)

    reopened = FastF1BatchManifestStore(store.directory)

    assert reopened.load(manifest.fingerprint) == manifest


def test_repeated_save_is_idempotent(store, manifest):
    first = store.save(manifest)

    before = first.stat().st_mtime_ns

    second = store.save(manifest)

    assert first == second
    assert second.stat().st_mtime_ns == before

    assert len(list(store.directory.glob("*.json"))) == 1


def test_distinct_manifests_have_distinct_paths(
    store,
    manifest,
):
    second = replace(
        manifest,
        created_at=(manifest.created_at + timedelta(seconds=1)),
    )

    first_path = store.save(manifest)
    second_path = store.save(second)

    assert first_path != second_path

    assert manifest.dataset_fingerprint == second.dataset_fingerprint

    assert store.load(manifest.fingerprint) == manifest

    assert store.load(second.fingerprint) == second


def test_missing_manifest_rejected(store):
    with pytest.raises(FastF1BatchManifestNotFound):
        store.load("a" * 64)


@pytest.mark.parametrize(
    "fingerprint",
    [
        "",
        "a" * 63,
        "A" * 64,
        "g" * 64,
        "../manifest",
        "../../manifest.json",
    ],
)
def test_invalid_fingerprint_rejected(
    store,
    fingerprint,
):
    with pytest.raises(FastF1BatchManifestStoreError):
        store.path_for(fingerprint)


def test_modified_stored_manifest_rejected(
    store,
    manifest,
):
    path = store.save(manifest)

    path.write_bytes(b'{"modified":true}')

    with pytest.raises(
        FastF1BatchManifestStoreError,
        match="fingerprint mismatch",
    ):
        store.load(manifest.fingerprint)


def test_corrupt_manifest_is_not_overwritten(
    store,
    manifest,
):
    path = store.save(manifest)

    corrupted = b'{"corrupt":true}'

    path.write_bytes(corrupted)

    with pytest.raises(FastF1BatchManifestStoreError):
        store.save(manifest)

    assert path.read_bytes() == corrupted


def test_wrong_filename_rejected(
    store,
    manifest,
):
    path = store.save(manifest)

    wrong = store.path_for("b" * 64)

    path.rename(wrong)

    with pytest.raises(
        FastF1BatchManifestStoreError,
        match="fingerprint mismatch",
    ):
        store.load("b" * 64)


def test_oversized_stored_manifest_rejected(
    store,
    manifest,
):
    path = store.save(manifest)

    path.write_bytes(b"x" * (MAX_BATCH_MANIFEST_BYTES + 1))

    with pytest.raises(
        FastF1BatchManifestStoreError,
        match="size limit",
    ):
        store.load(manifest.fingerprint)


def test_empty_stored_manifest_rejected(
    store,
    manifest,
):
    path = store.save(manifest)

    path.write_bytes(b"")

    with pytest.raises(
        FastF1BatchManifestStoreError,
        match="empty",
    ):
        store.load(manifest.fingerprint)


# ------------------------------------------------------------
# Snapshot identity verification
# ------------------------------------------------------------


def test_verified_load(store, manifest):
    store.save(manifest)

    assert (
        store.load(
            manifest.fingerprint,
            verify_publications=True,
        )
        == manifest
    )


def test_changed_snapshot_rejected_on_save(
    store,
    manifest,
    reference,
):
    (reference.directory / "manifest.json").write_bytes(b'{"snapshot":"changed"}')

    with pytest.raises(FastF1BatchManifestStoreError):
        store.save(manifest)

    assert not store.path_for(manifest.fingerprint).exists()


def test_changed_snapshot_rejected_on_verified_load(
    store,
    manifest,
    reference,
):
    store.save(manifest)

    (reference.directory / "manifest.json").write_bytes(b'{"snapshot":"changed"}')

    with pytest.raises(FastF1BatchManifestStoreError):
        store.load(
            manifest.fingerprint,
            verify_publications=True,
        )


def test_metadata_load_without_publication_verification(
    store,
    manifest,
    reference,
):
    store.save(manifest)

    (reference.directory / "manifest.json").unlink()

    assert (
        store.load(
            manifest.fingerprint,
            verify_publications=False,
        )
        == manifest
    )


def test_verified_repeated_save_rejects_changed_snapshot(
    store,
    manifest,
    reference,
):
    path = store.save(manifest)

    original = path.read_bytes()

    (reference.directory / "manifest.json").write_bytes(b'{"snapshot":"changed"}')

    with pytest.raises(FastF1BatchManifestStoreError):
        store.save(manifest)

    assert path.read_bytes() == original


# ------------------------------------------------------------
# Publication safety
# ------------------------------------------------------------


def test_concurrent_identical_publication(
    store,
    manifest,
):
    def publish(_index):
        return store.save(manifest)

    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = list(
            executor.map(
                publish,
                range(8),
            )
        )

    assert len(set(paths)) == 1

    assert store.load(manifest.fingerprint) == manifest

    assert len(list(store.directory.glob("*.json"))) == 1

    assert not list(store.directory.glob(".manifest-*.tmp"))


def test_failed_publication_cleans_staging(
    store,
    manifest,
    monkeypatch,
):
    def reject_rename(_self, _destination):
        raise OSError("Simulated publication failure.")

    monkeypatch.setattr(
        "pathlib.Path.rename",
        reject_rename,
    )

    with pytest.raises(FastF1BatchManifestStoreError):
        store.save(manifest)

    assert not store.path_for(manifest.fingerprint).exists()

    assert not list(store.directory.glob(".manifest-*.tmp"))


def test_successful_publication_cleans_staging(
    store,
    manifest,
):
    store.save(manifest)

    assert not list(store.directory.glob(".manifest-*.tmp"))


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        True,
        float("inf"),
        float("nan"),
        86401,
    ],
)
def test_invalid_lock_timeout_rejected(
    tmp_path,
    timeout,
):
    with pytest.raises(FastF1BatchManifestStoreError):
        FastF1BatchManifestStore(
            tmp_path / "manifests",
            lock_timeout_seconds=timeout,
        )


def test_invalid_save_verification_flag(
    store,
    manifest,
):
    with pytest.raises(FastF1BatchManifestStoreError):
        store.save(
            manifest,
            verify_publications=1,
        )


def test_invalid_load_verification_flag(
    store,
    manifest,
):
    with pytest.raises(FastF1BatchManifestStoreError):
        store.load(
            manifest.fingerprint,
            verify_publications=1,
        )
