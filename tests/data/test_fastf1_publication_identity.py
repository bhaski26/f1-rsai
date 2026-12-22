from __future__ import annotations

import hashlib
from dataclasses import FrozenInstanceError

import pytest

from f1_rsai.data.fastf1_publication_identity import (
    MAX_MANIFEST_BYTES,
    FastF1PublicationIdentity,
    FastF1PublicationIdentityError,
    calculate_manifest_digest,
    validate_manifest_digest,
)


@pytest.fixture
def snapshot(tmp_path):
    directory = tmp_path / "snapshot"
    directory.mkdir()

    manifest = directory / "manifest.json"

    manifest.write_bytes(b'{"season":2024,"round":4}')

    return directory


def test_calculate_exact_manifest_digest(snapshot):
    manifest = snapshot / "manifest.json"

    expected = hashlib.sha256(manifest.read_bytes()).hexdigest()

    assert calculate_manifest_digest(manifest) == expected


def test_capture_publication_identity(snapshot):
    identity = FastF1PublicationIdentity.from_directory(snapshot)

    assert len(identity.manifest_sha256) == 64

    assert identity.matches(snapshot)

    identity.verify(snapshot)


def test_identity_is_immutable(snapshot):
    identity = FastF1PublicationIdentity.from_directory(snapshot)

    with pytest.raises(FrozenInstanceError):
        identity.manifest_sha256 = "a" * 64


def test_manifest_content_change_detected(snapshot):
    identity = FastF1PublicationIdentity.from_directory(snapshot)

    (snapshot / "manifest.json").write_bytes(b'{"season":2024,"round":5}')

    assert not identity.matches(snapshot)


def test_manifest_content_change_rejected(snapshot):
    identity = FastF1PublicationIdentity.from_directory(snapshot)

    (snapshot / "manifest.json").write_bytes(b'{"season":2024,"round":5}')

    with pytest.raises(
        FastF1PublicationIdentityError,
        match="digest mismatch",
    ):
        identity.verify(snapshot)


def test_manifest_whitespace_change_detected(snapshot):
    identity = FastF1PublicationIdentity.from_directory(snapshot)

    manifest = snapshot / "manifest.json"

    manifest.write_bytes(manifest.read_bytes() + b"\n")

    assert not identity.matches(snapshot)


def test_identity_survives_directory_rename(
    snapshot,
    tmp_path,
):
    identity = FastF1PublicationIdentity.from_directory(snapshot)

    destination = tmp_path / "published"

    snapshot.rename(destination)

    identity.verify(destination)


def test_identical_manifest_has_identical_identity(
    snapshot,
    tmp_path,
):
    second = tmp_path / "second"
    second.mkdir()

    (second / "manifest.json").write_bytes((snapshot / "manifest.json").read_bytes())

    first_identity = FastF1PublicationIdentity.from_directory(snapshot)

    second_identity = FastF1PublicationIdentity.from_directory(second)

    assert first_identity == second_identity


def test_different_manifest_has_different_identity(
    snapshot,
    tmp_path,
):
    second = tmp_path / "second"
    second.mkdir()

    (second / "manifest.json").write_bytes(b'{"season":2023,"round":4}')

    first_identity = FastF1PublicationIdentity.from_directory(snapshot)

    second_identity = FastF1PublicationIdentity.from_directory(second)

    assert first_identity != second_identity


def test_empty_manifest_rejected(snapshot):
    manifest = snapshot / "manifest.json"

    manifest.write_bytes(b"")

    with pytest.raises(
        FastF1PublicationIdentityError,
        match="empty",
    ):
        calculate_manifest_digest(manifest)


def test_oversized_manifest_rejected(snapshot):
    manifest = snapshot / "manifest.json"

    manifest.write_bytes(b"x" * (MAX_MANIFEST_BYTES + 1))

    with pytest.raises(
        FastF1PublicationIdentityError,
        match="supported size",
    ):
        calculate_manifest_digest(manifest)


def test_missing_directory_rejected(tmp_path):
    with pytest.raises(
        FastF1PublicationIdentityError,
        match="does not exist",
    ):
        FastF1PublicationIdentity.from_directory(tmp_path / "missing")


def test_non_directory_rejected(snapshot):
    with pytest.raises(
        FastF1PublicationIdentityError,
        match="does not exist",
    ):
        FastF1PublicationIdentity.from_directory(snapshot / "manifest.json")


def test_unexpected_manifest_filename_rejected(
    snapshot,
):
    other = snapshot / "other.json"

    other.write_bytes(b"{}")

    with pytest.raises(
        FastF1PublicationIdentityError,
        match="requires manifest.json",
    ):
        calculate_manifest_digest(other)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
        " " * 64,
        "a" * 64 + "\n",
        None,
        True,
        123,
        b"a" * 64,
    ],
)
def test_invalid_digest_rejected(value):
    with pytest.raises(FastF1PublicationIdentityError):
        validate_manifest_digest(value)


@pytest.mark.parametrize(
    "value",
    [
        "0" * 64,
        "a" * 64,
        "0123456789abcdef" * 4,
    ],
)
def test_valid_digest_accepted(value):
    assert validate_manifest_digest(value) == value


def test_invalid_identity_construction_rejected():
    with pytest.raises(FastF1PublicationIdentityError):
        FastF1PublicationIdentity(manifest_sha256="invalid")
