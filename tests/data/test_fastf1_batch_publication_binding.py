from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_batch_checkpoint import (
    FastF1BatchCheckpoint,
    FastF1BatchCheckpointError,
)
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_intent import (
    AcquisitionIntentStage,
    FastF1AcquisitionIntent,
    FastF1BatchIntentError,
)
from f1_rsai.data.fastf1_batch_reconciliation import (
    FastF1BatchReconciler,
    FastF1BatchReconciliationError,
    ReconciliationStatus,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)

REQUEST = FastF1SessionRequest(
    season=2024,
    round=4,
)

RETRIEVED_AT = datetime(
    2026,
    12,
    21,
    12,
    tzinfo=UTC,
)

DIGEST = "a" * 64


@pytest.fixture
def checkpoint(tmp_path):
    instance = FastF1BatchCheckpoint(
        tmp_path / "checkpoint",
        FastF1BatchRequest(races=(REQUEST,)),
    )

    instance.initialize()

    return instance


@pytest.fixture
def publication(tmp_path):
    directory = tmp_path / "2024_4_race" / "retrieved_20261221T120000000000Z"

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_bytes(b'{"publication":"original"}')

    reference = FastF1SnapshotReference(
        season=2024,
        round_number=4,
        retrieved_at=RETRIEVED_AT,
        directory=directory,
    )

    identity = FastF1PublicationIdentity.from_directory(directory)

    return reference, identity


@pytest.fixture
def reconciliation(publication):
    reference, _ = publication

    catalog = Mock()
    catalog.discover.return_value = (reference,)

    offline = Mock()
    offline.replay.return_value.data.request = REQUEST

    reconciler = FastF1BatchReconciler(
        catalog,
        offline,
        require_publication_identity=True,
    )

    return reconciler, catalog, offline


def test_started_intent_has_no_identity():
    intent = FastF1AcquisitionIntent.begin(REQUEST)

    assert not intent.has_publication_identity
    assert intent.manifest_sha256 is None


def test_started_intent_rejects_digest():
    with pytest.raises(FastF1BatchIntentError):
        FastF1AcquisitionIntent(
            request=REQUEST,
            started_at=RETRIEVED_AT,
            manifest_sha256=DIGEST,
        )


def test_prepared_intent_captures_digest():
    intent = FastF1AcquisitionIntent.begin(REQUEST)

    prepared = intent.prepare_publication(
        RETRIEVED_AT,
        manifest_sha256=DIGEST,
    )

    assert prepared.has_publication_identity
    assert prepared.manifest_sha256 == DIGEST

    assert prepared.stage is AcquisitionIntentStage.PUBLICATION_PENDING

    assert intent.manifest_sha256 is None


def test_bound_payload_round_trip():
    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(
        RETRIEVED_AT,
        manifest_sha256=DIGEST,
    )

    payload = intent.to_payload()

    assert payload["manifest_sha256"] == DIGEST

    assert FastF1AcquisitionIntent.from_payload(payload) == intent


def test_legacy_payload_remains_canonical():
    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(RETRIEVED_AT)

    payload = intent.to_payload()

    assert "manifest_sha256" not in payload

    restored = FastF1AcquisitionIntent.from_payload(payload)

    assert restored == intent
    assert restored.to_payload() == payload


@pytest.mark.parametrize(
    "digest",
    [
        "",
        "a" * 63,
        "A" * 64,
        "z" * 64,
        True,
        123,
    ],
)
def test_invalid_prepared_digest_rejected(digest):
    intent = FastF1AcquisitionIntent.begin(REQUEST)

    with pytest.raises(FastF1BatchIntentError):
        intent.prepare_publication(
            RETRIEVED_AT,
            manifest_sha256=digest,
        )


def test_explicit_null_digest_rejected():
    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(RETRIEVED_AT)

    payload = intent.to_payload()
    payload["manifest_sha256"] = None

    with pytest.raises(FastF1BatchIntentError):
        FastF1AcquisitionIntent.from_payload(payload)


def test_checkpoint_persists_publication_digest(
    checkpoint,
):
    started = checkpoint.begin_intent(REQUEST)

    prepared = checkpoint.prepare_publication(
        started,
        RETRIEVED_AT,
        manifest_sha256=DIGEST,
    )

    restored = FastF1BatchCheckpoint(
        checkpoint.directory,
        checkpoint.request,
    )

    restored.initialize()

    assert restored.load_intent() == prepared

    assert restored.load_intent().manifest_sha256 == DIGEST


def test_checkpoint_rejects_invalid_digest(
    checkpoint,
):
    started = checkpoint.begin_intent(REQUEST)

    with pytest.raises(FastF1BatchIntentError):
        checkpoint.prepare_publication(
            started,
            RETRIEVED_AT,
            manifest_sha256="invalid",
        )

    assert checkpoint.load_intent() == started


def test_checkpoint_resolves_matching_publication(
    checkpoint,
    publication,
):
    reference, identity = publication

    started = checkpoint.begin_intent(REQUEST)

    prepared = checkpoint.prepare_publication(
        started,
        RETRIEVED_AT,
        manifest_sha256=identity.manifest_sha256,
    )

    checkpoint.record(
        FastF1BatchRaceResult(
            request=REQUEST,
            status=BatchRaceStatus.ACQUIRED,
            reference=reference,
        ),
        resolve_intent=prepared,
    )

    assert checkpoint.load_intent() is None
    assert len(checkpoint.load()) == 1
    assert len(checkpoint.load_history()) == 1


def test_checkpoint_rejects_mismatched_publication(
    checkpoint,
    publication,
):
    reference, _ = publication

    started = checkpoint.begin_intent(REQUEST)

    prepared = checkpoint.prepare_publication(
        started,
        RETRIEVED_AT,
        manifest_sha256=DIGEST,
    )

    with pytest.raises(
        FastF1BatchCheckpointError,
        match="identity mismatch",
    ):
        checkpoint.record(
            FastF1BatchRaceResult(
                request=REQUEST,
                status=BatchRaceStatus.ACQUIRED,
                reference=reference,
            ),
            resolve_intent=prepared,
        )

    assert checkpoint.load_intent() == prepared
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()


def test_reconciler_recovers_matching_publication(
    publication,
    reconciliation,
):
    reference, identity = publication
    reconciler, _, offline = reconciliation

    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(
        RETRIEVED_AT,
        manifest_sha256=identity.manifest_sha256,
    )

    result = reconciler.reconcile(intent)

    assert result.status is ReconciliationStatus.RECOVERED

    assert result.reference == reference

    offline.replay.assert_called_once_with(reference)


def test_reconciler_rejects_wrong_publication(
    reconciliation,
):
    reconciler, _, offline = reconciliation

    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(
        RETRIEVED_AT,
        manifest_sha256=DIGEST,
    )

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="identity verification failed",
    ):
        reconciler.reconcile(intent)

    offline.replay.assert_not_called()


def test_strict_reconciler_rejects_legacy_publication(
    reconciliation,
):
    reconciler, _, offline = reconciliation

    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(RETRIEVED_AT)

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="digest is missing",
    ):
        reconciler.reconcile(intent)

    offline.replay.assert_not_called()


def test_missing_publication_remains_retryable(
    reconciliation,
):
    reconciler, catalog, offline = reconciliation

    catalog.discover.return_value = ()

    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(
        RETRIEVED_AT,
        manifest_sha256=DIGEST,
    )

    result = reconciler.reconcile(intent)

    assert result.status is ReconciliationStatus.NOT_PUBLISHED

    offline.replay.assert_not_called()


def test_manifest_change_during_replay_rejected(
    publication,
    reconciliation,
):
    reference, identity = publication
    reconciler, _, offline = reconciliation

    def replay(_reference):
        (reference.directory / "manifest.json").write_bytes(b'{"publication":"replacement"}')

        result = Mock()
        result.data.request = REQUEST

        return result

    offline.replay.side_effect = replay

    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(
        RETRIEVED_AT,
        manifest_sha256=identity.manifest_sha256,
    )

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="changed during replay",
    ):
        reconciler.reconcile(intent)


def test_checkpoint_restart_preserves_legacy_intent(
    checkpoint,
):
    started = checkpoint.begin_intent(REQUEST)

    prepared = checkpoint.prepare_publication(
        started,
        RETRIEVED_AT,
    )

    restored = FastF1BatchCheckpoint(
        checkpoint.directory,
        checkpoint.request,
    )

    restored.initialize()

    assert restored.load_intent() == prepared

    assert not (restored.load_intent().has_publication_identity)
