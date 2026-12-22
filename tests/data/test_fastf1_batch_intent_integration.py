from datetime import UTC, datetime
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
from f1_rsai.data.fastf1_batch_resume import (
    FastF1BatchResumeError,
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_publication_binding import (
    FastF1PublicationBinding,
)
from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotReference,
)


@pytest.fixture
def execution(tmp_path):
    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    config = FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            raw_dir=tmp_path / "raw",
            cache_dir=tmp_path / "cache",
        ),
        existing_snapshot_policy=ExistingSnapshotPolicy.REFRESH,
        minimum_interval_seconds=0,
    )

    executor = FastF1ResumableBatchExecutor(
        config,
        checkpoint_dir=tmp_path / "checkpoints",
    )

    return executor, request


def make_data(request):
    data = Mock()
    data.request = request.races[0]
    data.retrieved_at = datetime.now(UTC)

    return data


def make_reference(executor, data):
    timestamp = data.retrieved_at.strftime("%Y%m%dT%H%M%S%fZ")

    directory = (
        executor.config.acquisition.raw_dir
        / f"{data.request.season}_{data.request.round}_race"
        / f"retrieved_{timestamp}"
    )

    return FastF1SnapshotReference(
        season=data.request.season,
        round_number=data.request.round,
        retrieved_at=data.retrieved_at,
        directory=directory,
    )


def prepare_mock_publication(reference, bind_publication):
    """Create a real staged manifest and persist its identity."""

    destination = reference.directory

    staging = destination.parent / (f".{destination.name}_mock")

    staging.mkdir(parents=True)

    (staging / "manifest.json").write_bytes(b'{"publication":"mock-integration"}')

    binding = FastF1PublicationBinding.capture(
        staging,
        destination,
    )

    bind_publication(binding)

    binding.verify_staging()

    return staging


def test_intent_exists_before_provider_access(
    execution,
    monkeypatch,
):
    executor, request = execution

    checkpoint = executor.checkpoint_for(request)

    def fetch(race):
        intent = checkpoint.load_intent()

        assert intent is not None
        assert intent.request == race
        assert intent.stage is AcquisitionIntentStage.STARTED

        raise KeyboardInterrupt

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        fetch,
    )

    with pytest.raises(KeyboardInterrupt):
        executor.execute(request)

    assert checkpoint.load_intent() is not None
    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()


def test_success_resolves_publication_intent(
    execution,
    monkeypatch,
):
    executor, request = execution

    checkpoint = executor.checkpoint_for(request)

    data = make_data(request)
    reference = make_reference(executor, data)

    def save(data, *, bind_publication):
        staging = prepare_mock_publication(
            reference,
            bind_publication,
        )

        intent = checkpoint.load_intent()

        assert intent is not None
        assert intent.stage is (AcquisitionIntentStage.PUBLICATION_PENDING)
        assert intent.expected_retrieved_at == data.retrieved_at

        identity = FastF1PublicationIdentity.from_directory(staging)

        assert intent.manifest_sha256 == identity.manifest_sha256
        assert not reference.directory.exists()

        staging.rename(reference.directory)

        identity.verify(reference.directory)

        return reference.directory

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        Mock(return_value=data),
    )

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        save,
    )

    monkeypatch.setattr(
        executor.catalog,
        "discover",
        Mock(return_value=(reference,)),
    )

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        Mock(),
    )

    result = executor.execute(request)

    assert result.acquired_count == 1
    assert checkpoint.load_intent() is None
    assert checkpoint.load()[0]["status"] == "acquired"
    assert len(checkpoint.load_history()) == 1


def test_refresh_recovers_exact_interrupted_publication(
    execution,
    monkeypatch,
):
    executor, request = execution

    checkpoint = executor.checkpoint_for(request)

    data = make_data(request)
    reference = make_reference(executor, data)

    published = []

    def save(data, *, bind_publication):
        staging = prepare_mock_publication(
            reference,
            bind_publication,
        )

        staging.rename(reference.directory)

        published.append(reference)

        raise KeyboardInterrupt

    provider = Mock(return_value=data)

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        provider,
    )

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        save,
    )

    monkeypatch.setattr(
        executor.catalog,
        "discover",
        lambda *args: tuple(published),
    )

    monkeypatch.setattr(
        executor.offline,
        "replay",
        Mock(return_value=Mock(data=data)),
    )

    with pytest.raises(KeyboardInterrupt):
        executor.execute(request)

    assert checkpoint.load_intent() is not None
    assert checkpoint.load() == ()

    result = executor.execute(request)

    assert result.reused_count == 1
    assert result.outcomes[0].reference == reference

    provider.assert_called_once()

    assert checkpoint.load_intent() is None
    assert checkpoint.load()[0]["status"] == "acquired"
    assert len(checkpoint.load_history()) == 1


def test_unpublished_intent_is_retried(
    execution,
    monkeypatch,
):
    executor, request = execution

    checkpoint = executor.checkpoint_for(request)

    data = make_data(request)
    reference = make_reference(executor, data)

    checkpoint.initialize()
    checkpoint.begin_intent(request.races[0])

    def save(data, *, bind_publication):
        staging = prepare_mock_publication(
            reference,
            bind_publication,
        )

        staging.rename(reference.directory)

        return reference.directory

    provider = Mock(return_value=data)

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        provider,
    )

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        save,
    )

    monkeypatch.setattr(
        executor.catalog,
        "discover",
        Mock(return_value=(reference,)),
    )

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        Mock(),
    )

    result = executor.execute(request)

    assert result.acquired_count == 1
    assert checkpoint.load_intent() is None

    history = checkpoint.load_history()

    assert len(history) == 2
    assert history[0]["status"] == "failed"
    assert history[1]["status"] == "acquired"

    provider.assert_called_once()


def test_publication_failure_retains_intent(
    execution,
    monkeypatch,
):
    executor, request = execution

    checkpoint = executor.checkpoint_for(request)

    data = make_data(request)
    reference = make_reference(executor, data)

    def save(data, *, bind_publication):
        staging = prepare_mock_publication(
            reference,
            bind_publication,
        )

        assert staging.is_dir()
        assert not reference.directory.exists()

        raise OSError("Simulated publication failure")

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        Mock(return_value=data),
    )

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        save,
    )

    with pytest.raises(
        FastF1BatchResumeError,
        match="publication failed",
    ):
        executor.execute(request)

    intent = checkpoint.load_intent()

    assert intent is not None
    assert intent.stage is (AcquisitionIntentStage.PUBLICATION_PENDING)

    assert checkpoint.load() == ()
    assert checkpoint.load_history() == ()


def test_corrupt_publication_prevents_reacquisition(
    execution,
    monkeypatch,
):
    executor, request = execution

    checkpoint = executor.checkpoint_for(request)

    data = make_data(request)
    reference = make_reference(executor, data)

    checkpoint.initialize()

    intent = checkpoint.begin_intent(request.races[0])

    reference.directory.mkdir(parents=True)

    (reference.directory / "manifest.json").write_bytes(b'{"publication":"corrupt-replay-test"}')

    identity = FastF1PublicationIdentity.from_directory(reference.directory)

    prepared = checkpoint.prepare_publication(
        intent,
        data.retrieved_at,
        manifest_sha256=identity.manifest_sha256,
    )

    monkeypatch.setattr(
        executor.catalog,
        "discover",
        Mock(return_value=(reference,)),
    )

    monkeypatch.setattr(
        executor.offline,
        "replay",
        Mock(side_effect=ValueError("Corrupt snapshot")),
    )

    provider = Mock()

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        provider,
    )

    with pytest.raises(
        FastF1BatchResumeError,
        match="reconciled safely",
    ):
        executor.execute(request)

    provider.assert_not_called()

    executor.offline.replay.assert_called_once_with(reference)

    assert checkpoint.load_intent() == prepared
    assert checkpoint.load() == ()


def test_publication_cannot_bypass_preparation(
    execution,
    monkeypatch,
):
    executor, request = execution

    checkpoint = executor.checkpoint_for(request)

    data = make_data(request)
    reference = make_reference(executor, data)

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        Mock(return_value=data),
    )

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        Mock(return_value=reference.directory),
    )

    with pytest.raises(
        FastF1BatchResumeError,
        match="bypassed durable preparation",
    ):
        executor.execute(request)

    intent = checkpoint.load_intent()

    assert intent is not None
    assert intent.stage is AcquisitionIntentStage.STARTED

    assert checkpoint.load() == ()
