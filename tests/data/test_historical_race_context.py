from dataclasses import replace
from types import SimpleNamespace

import pytest

from f1_rsai.data.canonical_collection_manifest import (
    CanonicalCollectionEntry,
    CanonicalCollectionError,
    CanonicalCollectionManifest,
)
from f1_rsai.data.historical_race_context import (
    verify_acquisition_collection,
)


class AcquisitionStub:
    def __init__(self):
        self.fingerprint = "1" * 64

        self.dataset_fingerprint = "2" * 64

        self.total_races = 2

        self.successful_count = 1

        self.complete_success = False

        self.verifications = 0

        self.entries = (
            SimpleNamespace(
                request=SimpleNamespace(
                    season=2024,
                    round=4,
                ),
                successful=True,
                provenance=SimpleNamespace(
                    manifest_sha256="3" * 64,
                ),
            ),
            SimpleNamespace(
                request=SimpleNamespace(
                    season=2024,
                    round=5,
                ),
                successful=False,
                provenance=None,
            ),
        )

    def verify_publications(self):
        self.verifications += 1


@pytest.fixture
def acquisition():
    return AcquisitionStub()


@pytest.fixture
def collection():
    return CanonicalCollectionManifest(
        acquisition_manifest_fingerprint="1" * 64,
        acquisition_dataset_fingerprint="2" * 64,
        canonical_dataset_fingerprint="4" * 64,
        requested_races=2,
        entries=(
            CanonicalCollectionEntry(
                season=2024,
                round_number=4,
                snapshot_manifest_sha256="3" * 64,
                canonical_fingerprint="5" * 64,
                lap_count=907,
                driver_count=20,
            ),
        ),
    )


def test_verified_partial_collection(
    acquisition,
    collection,
):
    verify_acquisition_collection(
        acquisition,
        collection,
        require_complete=False,
    )

    assert acquisition.verifications == 1


def test_partial_collection_rejected_by_default(
    acquisition,
    collection,
):
    with pytest.raises(
        CanonicalCollectionError,
        match="Complete historical acquisition",
    ):
        verify_acquisition_collection(
            acquisition,
            collection,
        )

    assert acquisition.verifications == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (
            "acquisition_manifest_fingerprint",
            "9" * 64,
        ),
        (
            "acquisition_dataset_fingerprint",
            "9" * 64,
        ),
        (
            "requested_races",
            3,
        ),
    ],
)
def test_acquisition_identity_mismatch(
    acquisition,
    collection,
    field,
    value,
):
    incorrect = replace(
        collection,
        **{field: value},
    )

    with pytest.raises(CanonicalCollectionError):
        verify_acquisition_collection(
            acquisition,
            incorrect,
            require_complete=False,
        )

    assert acquisition.verifications == 0


def test_snapshot_digest_mismatch(
    acquisition,
    collection,
):
    incorrect = replace(
        collection,
        entries=(
            replace(
                collection.entries[0],
                snapshot_manifest_sha256="9" * 64,
            ),
        ),
    )

    with pytest.raises(
        CanonicalCollectionError,
        match="snapshot inventory mismatch",
    ):
        verify_acquisition_collection(
            acquisition,
            incorrect,
            require_complete=False,
        )


def test_race_identity_mismatch(
    acquisition,
    collection,
):
    incorrect = replace(
        collection,
        entries=(
            replace(
                collection.entries[0],
                round_number=5,
            ),
        ),
    )

    with pytest.raises(
        CanonicalCollectionError,
        match="snapshot inventory mismatch",
    ):
        verify_acquisition_collection(
            acquisition,
            incorrect,
            require_complete=False,
        )


def test_missing_successful_provenance(
    acquisition,
    collection,
):
    acquisition.entries[0].provenance = None

    with pytest.raises(
        CanonicalCollectionError,
        match="lacks provenance",
    ):
        verify_acquisition_collection(
            acquisition,
            collection,
            require_complete=False,
        )


def test_successful_count_mismatch(
    acquisition,
    collection,
):
    acquisition.successful_count = 2

    with pytest.raises(
        CanonicalCollectionError,
        match="successful race count mismatch",
    ):
        verify_acquisition_collection(
            acquisition,
            collection,
            require_complete=False,
        )
