from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    ExistingSnapshotPolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_intent import (
    AcquisitionIntentStage,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
)
from f1_rsai.data.fastf1_batch_resume import (
    FastF1BatchResumeError,
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
)

REQUEST = FastF1SessionRequest(
    season=2024,
    round=4,
)

BATCH_REQUEST = FastF1BatchRequest(races=(REQUEST,))


@pytest.fixture
def session_data():
    raw_dir = Path("data/raw/fastf1").resolve()

    race_dir = raw_dir / "2024_4_race"

    if not race_dir.is_dir():
        pytest.skip("Local Japanese GP snapshot is unavailable.")

    offline = FastF1OfflineClient(raw_dir)

    references = offline.discover(REQUEST)

    if not references:
        pytest.skip("Local Japanese GP snapshot is unavailable.")

    result = offline.replay(references[-1])

    return replace(
        result.data,
        retrieved_at=datetime.now(UTC),
    )


@pytest.fixture
def executor(tmp_path, monkeypatch, session_data):
    acquisition = FastF1AcquisitionConfig(
        mode=AcquisitionMode.CACHE_ONLY,
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
    )

    config = FastF1BatchConfig(
        acquisition=acquisition,
        existing_snapshot_policy=ExistingSnapshotPolicy.REFRESH,
        minimum_interval_seconds=0,
    )

    result = FastF1ResumableBatchExecutor(
        config,
        checkpoint_dir=tmp_path / "checkpoints",
    )

    monkeypatch.setattr(
        result,
        "_fetch_race",
        Mock(return_value=session_data),
    )

    return result


def test_executor_persists_digest_before_publication(
    executor,
    monkeypatch,
):
    checkpoint = executor.checkpoint_for(BATCH_REQUEST)

    original_save = executor.ingestor.save

    captured = []

    def observe_save(
        data,
        *,
        bind_publication=None,
        **kwargs,
    ):
        assert bind_publication is not None

        def observe_binding(binding):
            bind_publication(binding)

            intent = checkpoint.load_intent()

            assert intent is not None

            assert intent.stage is AcquisitionIntentStage.PUBLICATION_PENDING

            assert intent.publication_identity == binding.identity

            assert not binding.destination_directory.exists()

            binding.verify_staging()

            captured.append(binding)

        return original_save(
            data,
            bind_publication=observe_binding,
            **kwargs,
        )

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        observe_save,
    )

    result = executor.execute(BATCH_REQUEST)

    assert result.count(BatchRaceStatus.ACQUIRED) == 1

    assert len(captured) == 1

    captured[0].verify_publication()

    assert checkpoint.load_intent() is None


def test_interrupted_publication_recovers_bound_snapshot(
    executor,
    monkeypatch,
):
    checkpoint = executor.checkpoint_for(BATCH_REQUEST)

    original_save = executor.ingestor.save

    def interrupt_after_save(*args, **kwargs):
        original_save(*args, **kwargs)

        raise KeyboardInterrupt

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        interrupt_after_save,
    )

    with pytest.raises(KeyboardInterrupt):
        executor.execute(BATCH_REQUEST)

    intent = checkpoint.load_intent()

    assert intent is not None

    assert intent.publication_identity is not None

    references = executor.catalog.discover(
        REQUEST.season,
        REQUEST.round,
    )

    assert len(references) == 1

    intent.publication_identity.verify(references[0].directory)

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        original_save,
    )

    forbidden_fetch = Mock(
        side_effect=AssertionError("Recovered snapshot must not be fetched again.")
    )

    monkeypatch.setattr(
        executor,
        "_fetch_race",
        forbidden_fetch,
    )

    result = executor.execute(BATCH_REQUEST)

    assert result.count(BatchRaceStatus.REUSED) == 1

    assert result.outcomes[0].reference == references[0]

    forbidden_fetch.assert_not_called()

    assert checkpoint.load_intent() is None


def test_modified_publication_cannot_be_reconciled(
    executor,
    monkeypatch,
):
    checkpoint = executor.checkpoint_for(BATCH_REQUEST)

    original_save = executor.ingestor.save

    def interrupt_after_save(*args, **kwargs):
        directory = original_save(*args, **kwargs)

        manifest = directory / "manifest.json"

        manifest.write_bytes(manifest.read_bytes() + b"\n")

        raise KeyboardInterrupt

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        interrupt_after_save,
    )

    with pytest.raises(KeyboardInterrupt):
        executor.execute(BATCH_REQUEST)

    intent = checkpoint.load_intent()

    assert intent is not None

    assert intent.publication_identity is not None

    forbidden_fetch = Mock(
        side_effect=AssertionError("Unsafe publication must not trigger reacquisition.")
    )

    monkeypatch.setattr(
        executor,
        "_fetch_race",
        forbidden_fetch,
    )

    with pytest.raises(
        FastF1BatchResumeError,
        match="Intent has been retained",
    ):
        executor.execute(BATCH_REQUEST)

    assert checkpoint.load_intent() == intent

    forbidden_fetch.assert_not_called()


def test_publication_without_binding_fails_closed(
    executor,
    monkeypatch,
):
    checkpoint = executor.checkpoint_for(BATCH_REQUEST)

    original_save = executor.ingestor.save

    def bypass_binding(
        data,
        *,
        bind_publication=None,
        **kwargs,
    ):
        return original_save(data, **kwargs)

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        bypass_binding,
    )

    with pytest.raises(
        FastF1BatchResumeError,
        match="bypassed durable preparation",
    ):
        executor.execute(BATCH_REQUEST)

    intent = checkpoint.load_intent()

    assert intent is not None

    assert intent.stage is AcquisitionIntentStage.STARTED

    assert intent.publication_identity is None

    assert not checkpoint.load()


def test_successful_publication_has_valid_content_identity(
    executor,
):
    result = executor.execute(BATCH_REQUEST)

    outcome = result.outcomes[0]

    assert outcome.status is BatchRaceStatus.ACQUIRED

    assert outcome.reference is not None

    identity = FastF1PublicationIdentity.from_directory(outcome.reference.directory)

    identity.verify(outcome.reference.directory)

    checkpoint = executor.checkpoint_for(BATCH_REQUEST)

    assert checkpoint.load_intent() is None

    assert len(checkpoint.load_history()) == 1
