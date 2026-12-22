from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_intent import (
    AcquisitionIntentStage,
    FastF1AcquisitionIntent,
    FastF1BatchIntentError,
)
from f1_rsai.data.fastf1_batch_reconciliation import (
    FastF1BatchReconciler,
    FastF1BatchReconciliationError,
    FastF1ReconciliationResult,
    ReconciliationStatus,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
)


def make_request():
    return FastF1SessionRequest(2024, 4)


def make_timestamp():
    return datetime(
        2026,
        12,
        15,
        7,
        48,
        6,
        729,
        tzinfo=UTC,
    )


def make_intent():
    return FastF1AcquisitionIntent(
        request=make_request(),
        started_at=make_timestamp(),
    )


def make_publication_intent():
    return make_intent().prepare_publication(make_timestamp())


def publish_reference(
    catalog,
    timestamp,
):
    request = make_request()

    directory = catalog.race_directory(
        request.season,
        request.round,
    ) / ("retrieved_" + timestamp.strftime("%Y%m%dT%H%M%S%fZ"))

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    return next(
        reference
        for reference in catalog.discover(
            request.season,
            request.round,
        )
        if reference.retrieved_at == timestamp
    )


def make_reconciler(tmp_path):
    catalog = FastF1SnapshotCatalog(tmp_path / "raw")

    offline = Mock()

    offline.replay.return_value = SimpleNamespace(data=SimpleNamespace(request=make_request()))

    return FastF1BatchReconciler(
        catalog,
        offline,
    )


def test_begin_intent():
    intent = FastF1AcquisitionIntent.begin(make_request())

    assert intent.stage is AcquisitionIntentStage.STARTED
    assert intent.expected_retrieved_at is None
    assert intent.expected_snapshot_name is None
    assert intent.started_at.tzinfo is UTC


def test_prepare_publication():
    intent = make_publication_intent()

    assert intent.stage is AcquisitionIntentStage.PUBLICATION_PENDING

    assert intent.expected_retrieved_at == make_timestamp()


def test_expected_snapshot_name():
    intent = make_publication_intent()

    assert intent.expected_snapshot_name == "retrieved_20261215T074806000729Z"


def test_started_intent_roundtrip():
    intent = make_intent()

    assert FastF1AcquisitionIntent.from_payload(intent.to_payload()) == intent


def test_publication_intent_roundtrip():
    intent = make_publication_intent()

    assert FastF1AcquisitionIntent.from_payload(intent.to_payload()) == intent


def test_intent_transition_is_immutable():
    original = make_intent()

    changed = original.prepare_publication(make_timestamp())

    assert original.stage is AcquisitionIntentStage.STARTED

    assert changed.stage is AcquisitionIntentStage.PUBLICATION_PENDING


def test_repeated_publication_transition_rejected():
    intent = make_publication_intent()

    with pytest.raises(FastF1BatchIntentError):
        intent.prepare_publication(make_timestamp())


def test_naive_start_timestamp_rejected():
    with pytest.raises(FastF1BatchIntentError):
        FastF1AcquisitionIntent(
            request=make_request(),
            started_at=make_timestamp().replace(tzinfo=None),
        )


def test_naive_publication_timestamp_rejected():
    with pytest.raises(FastF1BatchIntentError):
        make_intent().prepare_publication(make_timestamp().replace(tzinfo=None))


def test_started_intent_rejects_publication_timestamp():
    with pytest.raises(FastF1BatchIntentError):
        FastF1AcquisitionIntent(
            request=make_request(),
            started_at=make_timestamp(),
            expected_retrieved_at=make_timestamp(),
        )


def test_publication_requires_timestamp():
    with pytest.raises(FastF1BatchIntentError):
        FastF1AcquisitionIntent(
            request=make_request(),
            started_at=make_timestamp(),
            stage=AcquisitionIntentStage.PUBLICATION_PENDING,
        )


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {},
        "invalid",
    ],
)
def test_invalid_payload_rejected(payload):
    with pytest.raises(FastF1BatchIntentError):
        FastF1AcquisitionIntent.from_payload(payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("season", True),
        ("season", "2024"),
        ("round_number", 0),
        ("round_number", False),
        ("stage", "invalid"),
        ("started_at", "invalid"),
        ("started_at", None),
        ("expected_retrieved_at", 123),
    ],
)
def test_invalid_payload_field_rejected(
    field,
    value,
):
    payload = make_publication_intent().to_payload()

    payload[field] = value

    with pytest.raises(FastF1BatchIntentError):
        FastF1AcquisitionIntent.from_payload(payload)


def test_unexpected_payload_field_rejected():
    payload = make_intent().to_payload()

    payload["unexpected"] = True

    with pytest.raises(FastF1BatchIntentError):
        FastF1AcquisitionIntent.from_payload(payload)


def test_started_intent_is_not_published(tmp_path):
    reconciler = make_reconciler(tmp_path)

    result = reconciler.reconcile(make_intent())

    assert result.status is ReconciliationStatus.NOT_PUBLISHED

    reconciler.offline.replay.assert_not_called()


def test_missing_expected_publication(tmp_path):
    reconciler = make_reconciler(tmp_path)

    result = reconciler.reconcile(make_publication_intent())

    assert result.status is ReconciliationStatus.NOT_PUBLISHED

    reconciler.offline.replay.assert_not_called()


def test_exact_publication_recovered(tmp_path):
    reconciler = make_reconciler(tmp_path)

    reference = publish_reference(
        reconciler.catalog,
        make_timestamp(),
    )

    result = reconciler.reconcile(make_publication_intent())

    assert result.status is ReconciliationStatus.RECOVERED

    assert result.reference == reference

    reconciler.offline.replay.assert_called_once_with(reference)


def test_older_snapshot_not_mistaken_for_publication(
    tmp_path,
):
    reconciler = make_reconciler(tmp_path)

    publish_reference(
        reconciler.catalog,
        make_timestamp() - timedelta(days=1),
    )

    result = reconciler.reconcile(make_publication_intent())

    assert result.status is ReconciliationStatus.NOT_PUBLISHED

    reconciler.offline.replay.assert_not_called()


def test_newer_snapshot_not_mistaken_for_publication(
    tmp_path,
):
    reconciler = make_reconciler(tmp_path)

    publish_reference(
        reconciler.catalog,
        make_timestamp() + timedelta(days=1),
    )

    result = reconciler.reconcile(make_publication_intent())

    assert result.status is ReconciliationStatus.NOT_PUBLISHED


def test_exact_snapshot_selected_among_multiple(
    tmp_path,
):
    reconciler = make_reconciler(tmp_path)

    publish_reference(
        reconciler.catalog,
        make_timestamp() - timedelta(days=1),
    )

    expected = publish_reference(
        reconciler.catalog,
        make_timestamp(),
    )

    publish_reference(
        reconciler.catalog,
        make_timestamp() + timedelta(days=1),
    )

    result = reconciler.reconcile(make_publication_intent())

    assert result.reference == expected


def test_invalid_publication_not_recovered(tmp_path):
    reconciler = make_reconciler(tmp_path)

    publish_reference(
        reconciler.catalog,
        make_timestamp(),
    )

    reconciler.offline.replay.side_effect = ValueError("Invalid snapshot.")

    with pytest.raises(ValueError):
        reconciler.reconcile(make_publication_intent())


def test_recovered_race_identity_mismatch(tmp_path):
    reconciler = make_reconciler(tmp_path)

    publish_reference(
        reconciler.catalog,
        make_timestamp(),
    )

    reconciler.offline.replay.return_value = SimpleNamespace(
        data=SimpleNamespace(request=FastF1SessionRequest(2024, 5))
    )

    with pytest.raises(FastF1BatchReconciliationError):
        reconciler.reconcile(make_publication_intent())


def test_recovered_result_requires_reference():
    with pytest.raises(FastF1BatchReconciliationError):
        FastF1ReconciliationResult(
            status=ReconciliationStatus.RECOVERED,
        )


def test_unpublished_result_rejects_reference(tmp_path):
    reconciler = make_reconciler(tmp_path)

    reference = publish_reference(
        reconciler.catalog,
        make_timestamp(),
    )

    with pytest.raises(FastF1BatchReconciliationError):
        FastF1ReconciliationResult(
            status=ReconciliationStatus.NOT_PUBLISHED,
            reference=reference,
        )
