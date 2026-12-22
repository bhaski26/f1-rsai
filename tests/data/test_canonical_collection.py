from dataclasses import replace

import pytest

from f1_rsai.data.canonical_collection_manifest import (
    CanonicalCollectionEntry,
    CanonicalCollectionError,
    CanonicalCollectionManifest,
    encode_collection_payload,
)
from f1_rsai.data.canonical_collection_store import (
    decode_collection_manifest,
)


@pytest.fixture
def entry():
    return CanonicalCollectionEntry(
        season=2024,
        round_number=4,
        snapshot_manifest_sha256="1" * 64,
        canonical_fingerprint="2" * 64,
        lap_count=907,
        driver_count=20,
    )


@pytest.fixture
def manifest(entry):
    return CanonicalCollectionManifest(
        acquisition_manifest_fingerprint="3" * 64,
        acquisition_dataset_fingerprint="4" * 64,
        canonical_dataset_fingerprint="5" * 64,
        requested_races=1,
        entries=(entry,),
    )


def test_entry_identity(entry):
    assert entry.race_key == (2024, 4)


@pytest.mark.parametrize(
    "changes",
    [
        {"season": 1949},
        {"season": True},
        {"round_number": 0},
        {"lap_count": 0},
        {"driver_count": -1},
        {"snapshot_manifest_sha256": "invalid"},
        {"canonical_fingerprint": "../escape"},
    ],
)
def test_invalid_entry(entry, changes):
    with pytest.raises(CanonicalCollectionError):
        replace(entry, **changes)


def test_collection_inventory(manifest):
    assert manifest.race_count == 1
    assert manifest.lap_count == 907
    assert manifest.seasons == (2024,)
    assert manifest.complete
    assert manifest.coverage_fraction == 1


def test_partial_collection(manifest):
    partial = replace(
        manifest,
        requested_races=46,
    )

    assert not partial.complete

    assert partial.coverage_fraction == pytest.approx(1 / 46)


def test_empty_collection(manifest):
    with pytest.raises(
        CanonicalCollectionError,
        match="empty",
    ):
        replace(
            manifest,
            entries=(),
        )


def test_duplicate_race(
    manifest,
    entry,
):
    with pytest.raises(
        CanonicalCollectionError,
        match="Duplicate",
    ):
        replace(
            manifest,
            requested_races=2,
            entries=(
                entry,
                entry,
            ),
        )


def test_chronological_order(
    manifest,
    entry,
):
    earlier = replace(
        entry,
        round_number=3,
        canonical_fingerprint="6" * 64,
    )

    with pytest.raises(
        CanonicalCollectionError,
        match="chronological",
    ):
        replace(
            manifest,
            requested_races=2,
            entries=(
                entry,
                earlier,
            ),
        )


def test_duplicate_dataset(
    manifest,
    entry,
):
    later = replace(
        entry,
        round_number=5,
    )

    with pytest.raises(
        CanonicalCollectionError,
        match="Duplicate canonical dataset",
    ):
        replace(
            manifest,
            requested_races=2,
            entries=(
                entry,
                later,
            ),
        )


def test_manifest_round_trip(manifest):
    encoded = encode_collection_payload(manifest.payload())

    restored = decode_collection_manifest(encoded)

    assert restored == manifest

    assert restored.fingerprint == manifest.fingerprint


def test_fingerprint_changes(manifest):
    modified = replace(
        manifest,
        requested_races=2,
    )

    assert modified.fingerprint != manifest.fingerprint


def test_noncanonical_json(manifest):
    encoded = encode_collection_payload(manifest.payload())

    with pytest.raises(
        CanonicalCollectionError,
        match="Noncanonical",
    ):
        decode_collection_manifest(encoded + b" ")


def test_duplicate_json_keys():
    with pytest.raises(
        CanonicalCollectionError,
        match="Duplicate",
    ):
        decode_collection_manifest(b'{"a":1,"a":2}')


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not-json",
        b"[]",
        b"{}",
        b'{"a":NaN}',
    ],
)
def test_invalid_manifest_json(data):
    with pytest.raises(CanonicalCollectionError):
        decode_collection_manifest(data)
