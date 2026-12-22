from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_manifest import (
    FastF1BatchManifest,
    FastF1BatchManifestEntry,
    FastF1BatchManifestError,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1BatchProvenanceError,
    FastF1SnapshotProvenance,
    canonical_provenance_json,
    provenance_fingerprint,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
    FastF1BatchResult,
)
from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)

RACE = FastF1SessionRequest(2024, 4)
SECOND_RACE = FastF1SessionRequest(2024, 5)

TIMESTAMP = datetime(
    2026,
    12,
    21,
    12,
    tzinfo=UTC,
)

EXECUTION_FINGERPRINT = "a" * 64


@pytest.fixture
def reference(tmp_path):
    directory = tmp_path / "2024_4_race" / "retrieved_20261221T120000000000Z"

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_bytes(b'{"publication":"original"}')

    return FastF1SnapshotReference(
        season=2024,
        round_number=4,
        retrieved_at=TIMESTAMP,
        directory=directory,
    )


@pytest.fixture
def provenance(reference):
    return FastF1SnapshotProvenance.capture(reference)


def make_result(
    reference,
    status=BatchRaceStatus.ACQUIRED,
):
    return FastF1BatchResult(
        request=FastF1BatchRequest(races=(RACE,)),
        outcomes=(
            FastF1BatchRaceResult(
                request=RACE,
                status=status,
                reference=reference,
            ),
        ),
    )


def make_manifest(
    reference,
    status=BatchRaceStatus.ACQUIRED,
):
    return FastF1BatchManifest.from_result(
        make_result(reference, status),
        execution_fingerprint=EXECUTION_FINGERPRINT,
        created_at=TIMESTAMP,
    )


def test_canonical_json_is_deterministic():
    first = {"b": 2, "a": 1}
    second = {"a": 1, "b": 2}

    assert canonical_provenance_json(first) == (canonical_provenance_json(second))

    assert provenance_fingerprint(first) == (provenance_fingerprint(second))


def test_nonfinite_json_rejected():
    with pytest.raises(FastF1BatchProvenanceError):
        canonical_provenance_json({"value": float("nan")})


def test_capture_preserves_reference(
    reference,
    provenance,
):
    assert provenance.reference == reference
    assert provenance.request == RACE
    assert len(provenance.manifest_sha256) == 64

    provenance.verify()


def test_provenance_is_immutable(provenance):
    with pytest.raises(FrozenInstanceError):
        provenance.manifest_sha256 = "b" * 64


def test_provenance_round_trip(provenance):
    restored = FastF1SnapshotProvenance.from_payload(provenance.to_payload())

    assert restored == provenance
    assert restored.fingerprint == provenance.fingerprint


@pytest.mark.parametrize(
    "digest",
    [
        "",
        "a" * 63,
        "A" * 64,
        "z" * 64,
        None,
        True,
    ],
)
def test_invalid_digest_rejected(
    provenance,
    digest,
):
    with pytest.raises(FastF1BatchProvenanceError):
        replace(
            provenance,
            manifest_sha256=digest,
        )


def test_relative_directory_rejected(provenance):
    with pytest.raises(
        FastF1BatchProvenanceError,
        match="absolute",
    ):
        replace(
            provenance,
            directory=provenance.directory.relative_to(provenance.directory.parent),
        )


def test_wrong_race_directory_rejected(provenance):
    with pytest.raises(
        FastF1BatchProvenanceError,
        match="race directory mismatch",
    ):
        replace(
            provenance,
            request=SECOND_RACE,
        )


def test_wrong_timestamp_rejected(provenance):
    with pytest.raises(
        FastF1BatchProvenanceError,
        match="snapshot directory mismatch",
    ):
        replace(
            provenance,
            retrieved_at=TIMESTAMP + timedelta(seconds=1),
        )


def test_naive_timestamp_rejected(provenance):
    with pytest.raises(
        FastF1BatchProvenanceError,
        match="timezone-aware",
    ):
        replace(
            provenance,
            retrieved_at=TIMESTAMP.replace(tzinfo=None),
        )


def test_manifest_mutation_detected(provenance):
    manifest = provenance.directory / "manifest.json"

    manifest.write_bytes(b'{"publication":"replacement"}')

    with pytest.raises(FastF1BatchProvenanceError):
        provenance.verify()


def test_missing_manifest_detected(provenance):
    (provenance.directory / "manifest.json").unlink()

    with pytest.raises(FastF1BatchProvenanceError):
        provenance.verify()


def test_extra_payload_field_rejected(provenance):
    payload = provenance.to_payload()
    payload["unexpected"] = True

    with pytest.raises(FastF1BatchProvenanceError):
        FastF1SnapshotProvenance.from_payload(payload)


def test_missing_payload_field_rejected(provenance):
    payload = provenance.to_payload()
    del payload["manifest_sha256"]

    with pytest.raises(FastF1BatchProvenanceError):
        FastF1SnapshotProvenance.from_payload(payload)


@pytest.mark.parametrize(
    "version",
    [0, 2, True, "1", None],
)
def test_invalid_schema_version_rejected(
    provenance,
    version,
):
    payload = provenance.to_payload()
    payload["schema_version"] = version

    with pytest.raises(FastF1BatchProvenanceError):
        FastF1SnapshotProvenance.from_payload(payload)


def test_complete_batch_manifest(reference):
    manifest = make_manifest(reference)

    assert manifest.total_races == 1
    assert manifest.successful_count == 1
    assert manifest.coverage_fraction == 1.0
    assert manifest.complete_success

    assert manifest.count(BatchRaceStatus.ACQUIRED) == 1

    manifest.verify_publications()


def test_dataset_identity_survives_reuse(reference):
    acquired = make_manifest(
        reference,
        BatchRaceStatus.ACQUIRED,
    )

    reused = make_manifest(
        reference,
        BatchRaceStatus.REUSED,
    )

    assert acquired.dataset_fingerprint == (reused.dataset_fingerprint)

    assert acquired.fingerprint != reused.fingerprint


def test_dataset_identity_independent_of_creation_time(
    reference,
):
    first = make_manifest(reference)

    second = replace(
        first,
        created_at=TIMESTAMP + timedelta(seconds=10),
    )

    assert first.dataset_fingerprint == (second.dataset_fingerprint)

    assert first.fingerprint != second.fingerprint


def test_changed_snapshot_changes_dataset_identity(
    reference,
):
    first = make_manifest(reference)

    (reference.directory / "manifest.json").write_bytes(b'{"publication":"different"}')

    second = make_manifest(reference)

    assert first.dataset_fingerprint != (second.dataset_fingerprint)


def test_partial_batch_coverage(reference):
    result = FastF1BatchResult(
        request=FastF1BatchRequest(races=(RACE, SECOND_RACE)),
        outcomes=(
            FastF1BatchRaceResult(
                request=RACE,
                status=BatchRaceStatus.REUSED,
                reference=reference,
            ),
            FastF1BatchRaceResult(
                request=SECOND_RACE,
                status=BatchRaceStatus.MISSING,
                failure_kind=AcquisitionFailureKind.MISSING_DATA,
            ),
        ),
    )

    manifest = FastF1BatchManifest.from_result(
        result,
        execution_fingerprint=EXECUTION_FINGERPRINT,
        created_at=TIMESTAMP,
    )

    assert manifest.total_races == 2
    assert manifest.successful_count == 1
    assert manifest.coverage_fraction == 0.5
    assert not manifest.complete_success

    assert manifest.coverage_payload() == {
        "total": 2,
        "successful": 1,
        "acquired": 0,
        "reused": 1,
        "missing": 1,
        "failed": 0,
        "skipped": 0,
        "coverage_fraction": 0.5,
        "complete_success": False,
    }


def test_success_requires_provenance():
    with pytest.raises(FastF1BatchManifestError):
        FastF1BatchManifestEntry(
            request=RACE,
            status=BatchRaceStatus.ACQUIRED,
        )


def test_failed_entry_requires_classification():
    with pytest.raises(FastF1BatchManifestError):
        FastF1BatchManifestEntry(
            request=RACE,
            status=BatchRaceStatus.FAILED,
        )


def test_failed_entry_cannot_contain_provenance(
    provenance,
):
    with pytest.raises(FastF1BatchManifestError):
        FastF1BatchManifestEntry(
            request=RACE,
            status=BatchRaceStatus.FAILED,
            provenance=provenance,
            failure_kind=AcquisitionFailureKind.STORAGE,
        )


def test_wrong_provenance_race_rejected(provenance):
    with pytest.raises(FastF1BatchManifestError):
        FastF1BatchManifestEntry(
            request=SECOND_RACE,
            status=BatchRaceStatus.REUSED,
            provenance=provenance,
        )


def test_incomplete_manifest_entries_rejected(reference):
    manifest = make_manifest(reference)

    with pytest.raises(FastF1BatchManifestError):
        replace(
            manifest,
            entries=(),
        )


def test_invalid_execution_fingerprint_rejected(reference):
    manifest = make_manifest(reference)

    with pytest.raises(FastF1BatchManifestError):
        replace(
            manifest,
            execution_fingerprint="invalid",
        )


def test_batch_manifest_detects_modified_publication(
    reference,
):
    manifest = make_manifest(reference)

    (reference.directory / "manifest.json").write_bytes(b'{"publication":"modified"}')

    with pytest.raises(FastF1BatchProvenanceError):
        manifest.verify_publications()


def test_manifest_payload_contains_fingerprints(reference):
    manifest = make_manifest(reference)

    payload = manifest.to_payload()

    assert payload["dataset_fingerprint"] == (manifest.dataset_fingerprint)

    assert payload["execution_fingerprint"] == (EXECUTION_FINGERPRINT)

    assert len(manifest.fingerprint) == 64
