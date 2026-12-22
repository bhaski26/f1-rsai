from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchConfig,
)
from f1_rsai.data.fastf1_batch_intent import (
    FastF1AcquisitionIntent,
)
from f1_rsai.data.fastf1_batch_reconciliation import (
    FastF1BatchReconciler,
    FastF1BatchReconciliationError,
    ReconciliationStatus,
)
from f1_rsai.data.fastf1_batch_resume import (
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_config import (
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)

REQUEST = FastF1SessionRequest(2024, 4)

RETRIEVED_AT = datetime(
    2026,
    12,
    21,
    12,
    tzinfo=UTC,
)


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


def make_reconciler(
    references=(),
    *,
    strict=True,
):
    catalog = Mock()

    catalog.discover.return_value = references

    offline = Mock()

    offline.replay.return_value.data.request = REQUEST

    reconciler = FastF1BatchReconciler(
        catalog,
        offline,
        require_publication_identity=strict,
    )

    return reconciler, catalog, offline


def make_bound_intent(identity):
    return FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(
        RETRIEVED_AT,
        manifest_sha256=identity.manifest_sha256,
    )


@pytest.mark.parametrize(
    "invalid",
    [None, 0, 1, "true", [], {}],
)
def test_invalid_strict_configuration_rejected(invalid):
    with pytest.raises(
        FastF1BatchReconciliationError,
        match="boolean",
    ):
        FastF1BatchReconciler(
            Mock(),
            Mock(),
            require_publication_identity=invalid,
        )


def test_resumable_executor_enables_strict_mode(tmp_path):
    executor = FastF1ResumableBatchExecutor(
        FastF1BatchConfig(
            acquisition=FastF1AcquisitionConfig(
                raw_dir=tmp_path / "raw",
                cache_dir=tmp_path / "cache",
            )
        ),
        checkpoint_dir=tmp_path / "checkpoints",
    )

    reconcilers = [
        value for value in vars(executor).values() if isinstance(value, FastF1BatchReconciler)
    ]

    assert len(reconcilers) == 1

    assert reconcilers[0].require_publication_identity is True


def test_started_intent_does_not_discover():
    reconciler, catalog, offline = make_reconciler()

    result = reconciler.reconcile(FastF1AcquisitionIntent.begin(REQUEST))

    assert result.status is ReconciliationStatus.NOT_PUBLISHED

    catalog.discover.assert_not_called()
    offline.replay.assert_not_called()


def test_unpublished_legacy_intent_can_retry():
    reconciler, _, offline = make_reconciler()

    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(RETRIEVED_AT)

    result = reconciler.reconcile(intent)

    assert result.status is ReconciliationStatus.NOT_PUBLISHED

    offline.replay.assert_not_called()


def test_published_legacy_intent_fails_closed(publication):
    reference, _ = publication

    reconciler, _, offline = make_reconciler((reference,))

    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(RETRIEVED_AT)

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="digest is missing",
    ):
        reconciler.reconcile(intent)

    offline.replay.assert_not_called()


def test_explicit_legacy_compatibility(publication):
    reference, _ = publication

    reconciler, _, offline = make_reconciler(
        (reference,),
        strict=False,
    )

    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(RETRIEVED_AT)

    result = reconciler.reconcile(intent)

    assert result.status is ReconciliationStatus.RECOVERED

    offline.replay.assert_called_once_with(reference)


def test_bound_publication_recovered(publication):
    reference, identity = publication

    reconciler, _, offline = make_reconciler((reference,))

    result = reconciler.reconcile(make_bound_intent(identity))

    assert result.status is ReconciliationStatus.RECOVERED
    assert result.reference == reference

    offline.replay.assert_called_once_with(reference)


def test_wrong_reference_race_rejected(publication):
    reference, identity = publication

    wrong = FastF1SnapshotReference(
        season=2024,
        round_number=5,
        retrieved_at=reference.retrieved_at,
        directory=reference.directory,
    )

    reconciler, _, offline = make_reconciler((wrong,))

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="race identity mismatch",
    ):
        reconciler.reconcile(make_bound_intent(identity))

    offline.replay.assert_not_called()


def test_ambiguous_publication_rejected(publication):
    reference, identity = publication

    reconciler, _, offline = make_reconciler((reference, reference))

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="ambiguous",
    ):
        reconciler.reconcile(make_bound_intent(identity))

    offline.replay.assert_not_called()


def test_manifest_removed_before_replay(publication):
    reference, identity = publication

    reconciler, _, offline = make_reconciler((reference,))

    (reference.directory / "manifest.json").unlink()

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="identity verification failed",
    ):
        reconciler.reconcile(make_bound_intent(identity))

    offline.replay.assert_not_called()


def test_manifest_removed_during_replay(publication):
    reference, identity = publication

    reconciler, _, offline = make_reconciler((reference,))

    def replay(_reference):
        (reference.directory / "manifest.json").unlink()

        return Mock(data=Mock(request=REQUEST))

    offline.replay.side_effect = replay

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="changed during replay",
    ):
        reconciler.reconcile(make_bound_intent(identity))


def test_manifest_replaced_before_replay(publication):
    reference, identity = publication

    reconciler, _, offline = make_reconciler((reference,))

    (reference.directory / "manifest.json").write_bytes(b'{"publication":"replacement"}')

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="identity verification failed",
    ):
        reconciler.reconcile(make_bound_intent(identity))

    offline.replay.assert_not_called()


def test_bound_identity_enforced_in_legacy_mode(publication):
    reference, identity = publication

    reconciler, _, offline = make_reconciler(
        (reference,),
        strict=False,
    )

    (reference.directory / "manifest.json").write_bytes(b'{"publication":"replacement"}')

    with pytest.raises(
        FastF1BatchReconciliationError,
        match="identity verification failed",
    ):
        reconciler.reconcile(make_bound_intent(identity))

    offline.replay.assert_not_called()
