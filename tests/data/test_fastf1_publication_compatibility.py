from __future__ import annotations

from datetime import UTC, datetime
from inspect import signature

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_batch_checkpoint import (
    FastF1BatchCheckpoint,
)
from f1_rsai.data.fastf1_batch_intent import (
    FastF1AcquisitionIntent,
)
from f1_rsai.data.ingestion.fastf1_raw import (
    FastF1RawIngestor,
)

REQUEST = FastF1SessionRequest(
    season=2024,
    round=4,
)

RETRIEVED = datetime(
    2026,
    12,
    21,
    tzinfo=UTC,
)

DIGEST = "a" * 64


def test_started_intent_legacy_digest_property():
    intent = FastF1AcquisitionIntent.begin(REQUEST)

    assert intent.manifest_sha256 is None

    assert intent.expected_manifest_sha256 is None


def test_bound_intent_legacy_digest_property():
    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(
        RETRIEVED,
        manifest_sha256=DIGEST,
    )

    assert intent.manifest_sha256 == DIGEST

    assert intent.expected_manifest_sha256 == DIGEST


def test_bound_intent_compatibility_after_serialization():
    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(
        RETRIEVED,
        manifest_sha256=DIGEST,
    )

    restored = FastF1AcquisitionIntent.from_payload(intent.to_payload())

    assert restored == intent

    assert restored.manifest_sha256 == DIGEST

    assert restored.expected_manifest_sha256 == DIGEST


def test_unbound_intent_legacy_digest_property():
    intent = FastF1AcquisitionIntent.begin(REQUEST).prepare_publication(RETRIEVED)

    assert intent.manifest_sha256 is None

    assert intent.publication_identity is None


def test_checkpoint_accepts_publication_digest():
    parameters = signature(FastF1BatchCheckpoint.prepare_publication).parameters

    assert "manifest_sha256" in parameters


def test_raw_ingestion_preserves_existing_callback():
    parameters = signature(FastF1RawIngestor.save).parameters

    assert "before_publication" in parameters

    assert parameters["before_publication"].default is None


def test_raw_ingestion_accepts_binding_callback():
    parameters = signature(FastF1RawIngestor.save).parameters

    assert "bind_publication" in parameters

    assert parameters["bind_publication"].default is None


def test_locked_ingestion_accepts_binding_callback():
    parameters = signature(FastF1RawIngestor._save_locked).parameters

    assert "bind_publication" in parameters
