from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_batch_contract import (
    BatchFailurePolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_provenance import (
    FastF1SnapshotProvenance,
)
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_batch_resume import (
    FastF1BatchResumeError,
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind


def make_request():
    return FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2023, 1),
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2024, 5),
        )
    )


def make_executor(
    tmp_path,
    mode=AcquisitionMode.SNAPSHOT_ONLY,
    failure_policy=BatchFailurePolicy.CONTINUE,
):
    return FastF1ResumableBatchExecutor(
        FastF1BatchConfig(
            acquisition=FastF1AcquisitionConfig(
                mode=mode,
                raw_dir=tmp_path / "raw",
                cache_dir=tmp_path / "cache",
            ),
            failure_policy=failure_policy,
            minimum_interval_seconds=0,
        ),
        checkpoint_dir=tmp_path / "checkpoints",
    )


def publish_reference(
    executor,
    request,
):
    directory = (
        executor.config.acquisition.raw_dir
        / f"{request.season}_{request.round}_race"
        / "retrieved_20261215T074806000729Z"
    )

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    return executor.catalog.discover(
        request.season,
        request.round,
    )[0]


def record_completed_snapshot(
    executor,
    request,
    reference,
    *,
    status=BatchRaceStatus.REUSED,
    bind_provenance=True,
):
    """Persist a completed snapshot with optional legacy provenance."""

    checkpoint = executor.checkpoint_for(request)
    checkpoint.initialize()

    provenance = FastF1SnapshotProvenance.capture(reference) if bind_provenance else None

    checkpoint.record(
        FastF1BatchRaceResult(
            request=request.races[0],
            status=status,
            reference=reference,
        ),
        provenance=provenance,
    )

    return checkpoint, provenance


# ------------------------------------------------------------
# Persistent outcomes and restart behavior
# ------------------------------------------------------------


def test_persistent_missing_outcomes(tmp_path):
    executor = make_executor(tmp_path)
    request = make_request()

    result = executor.execute(request)

    checkpoint = executor.checkpoint_for(request)

    assert result.missing_count == 3
    assert len(checkpoint.load()) == 3
    assert len(checkpoint.load_history()) == 3


def test_missing_outcomes_reconsidered(tmp_path):
    executor = make_executor(tmp_path)
    request = make_request()

    executor.execute(request)
    executor.execute(request)

    checkpoint = executor.checkpoint_for(request)

    assert len(checkpoint.load()) == 3
    assert len(checkpoint.load_history()) == 6


def test_checkpoint_survives_executor_restart(tmp_path):
    request = make_request()

    first = make_executor(tmp_path)
    first.execute(request)

    second = make_executor(tmp_path)
    second.execute(request)

    checkpoint = second.checkpoint_for(request)

    assert len(checkpoint.load()) == 3
    assert len(checkpoint.load_history()) == 6


# ------------------------------------------------------------
# Progress notification and interruption
# ------------------------------------------------------------


def test_progress_callback_runs_after_commit(tmp_path):
    executor = make_executor(tmp_path)
    request = make_request()

    checkpoint = executor.checkpoint_for(request)

    def callback(progress, outcome):
        assert len(checkpoint.load()) == progress.completed

    executor.execute(
        request,
        progress_callback=callback,
    )


def test_callback_interruption_preserves_outcome(tmp_path):
    executor = make_executor(tmp_path)
    request = make_request()

    callback = Mock(side_effect=KeyboardInterrupt)

    with pytest.raises(KeyboardInterrupt):
        executor.execute(
            request,
            progress_callback=callback,
        )

    checkpoint = executor.checkpoint_for(request)

    assert len(checkpoint.load()) == 1
    assert len(checkpoint.load_history()) == 1


def test_resume_after_callback_interruption(tmp_path):
    executor = make_executor(tmp_path)
    request = make_request()

    with pytest.raises(KeyboardInterrupt):
        executor.execute(
            request,
            progress_callback=Mock(side_effect=KeyboardInterrupt),
        )

    reopened = make_executor(tmp_path)

    result = reopened.execute(request)

    assert result.missing_count == 3
    assert len(reopened.checkpoint_for(request).load()) == 3


def test_provider_interrupt_preserves_prior_outcomes(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    request = make_request()

    acquire = Mock(
        side_effect=[
            FastF1ClientError(
                "Network failure.",
                kind=AcquisitionFailureKind.NETWORK,
                attempts=1,
            ),
            KeyboardInterrupt(),
        ]
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    with pytest.raises(KeyboardInterrupt):
        executor.execute(request)

    rows = executor.checkpoint_for(request).load()

    assert len(rows) == 1
    assert rows[0]["status"] == "failed"


# ------------------------------------------------------------
# Completed snapshot recovery
# ------------------------------------------------------------


def test_successful_snapshot_not_reacquired(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    reference = publish_reference(
        executor,
        race,
    )

    checkpoint, provenance = record_completed_snapshot(
        executor,
        request,
        reference,
        status=BatchRaceStatus.ACQUIRED,
    )

    validate = Mock()
    acquire = Mock()

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        validate,
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    result = executor.execute(request)

    assert result.reused_count == 1
    assert result.complete_success
    assert result.outcomes[0].reference == reference

    validate.assert_called_once()
    acquire.assert_not_called()

    assert checkpoint.load()[0]["status"] == "acquired"
    assert len(checkpoint.load_history()) == 1

    assert checkpoint.load_provenance(reference.directory) == provenance


def test_uncheckpointed_publication_reconciled(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    reference = publish_reference(
        executor,
        race,
    )

    expected = FastF1SnapshotProvenance.capture(reference)

    acquire = Mock()

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        Mock(),
    )

    result = executor.execute(request)

    assert result.reused_count == 1
    acquire.assert_not_called()

    checkpoint = executor.checkpoint_for(request)

    rows = checkpoint.load()

    assert rows[0]["status"] == "reused"

    assert checkpoint.load_provenance(reference.directory) == expected

    assert checkpoint.load_all_provenance() == (expected,)


def test_corrupt_completed_snapshot_stops_resume(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(tmp_path)

    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    reference = publish_reference(
        executor,
        race,
    )

    checkpoint, provenance = record_completed_snapshot(
        executor,
        request,
        reference,
    )

    validate = Mock(side_effect=ValueError("Invalid snapshot."))

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        validate,
    )

    with pytest.raises(FastF1BatchResumeError):
        executor.execute(request)

    validate.assert_called_once()

    assert len(checkpoint.load_history()) == 1

    assert checkpoint.load_provenance(reference.directory) == provenance


# ------------------------------------------------------------
# Persistent provenance enforcement
# ------------------------------------------------------------


def test_unbound_completed_snapshot_rejected(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    reference = publish_reference(
        executor,
        race,
    )

    checkpoint, provenance = record_completed_snapshot(
        executor,
        request,
        reference,
        bind_provenance=False,
    )

    assert provenance is None

    validate = Mock()
    acquire = Mock()
    callback = Mock()

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        validate,
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    with pytest.raises(
        FastF1BatchResumeError,
        match="Previously successful snapshot failed revalidation",
    ) as error:
        executor.execute(
            request,
            progress_callback=callback,
        )

    assert isinstance(
        error.value.__cause__,
        FastF1BatchResumeError,
    )

    assert "lacks trusted provenance" in str(error.value.__cause__)

    validate.assert_not_called()
    acquire.assert_not_called()
    callback.assert_not_called()

    assert checkpoint.load_all_provenance() == ()
    assert len(checkpoint.load_history()) == 1
    assert checkpoint.load()[0]["status"] == "reused"


def test_modified_completed_manifest_rejected(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    reference = publish_reference(
        executor,
        race,
    )

    checkpoint, provenance = record_completed_snapshot(
        executor,
        request,
        reference,
    )

    (reference.directory / "manifest.json").write_text(
        '{"modified":true}',
        encoding="utf-8",
    )

    validate = Mock()
    acquire = Mock()

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        validate,
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    with pytest.raises(FastF1BatchResumeError):
        executor.execute(request)

    validate.assert_not_called()
    acquire.assert_not_called()

    assert len(checkpoint.load_history()) == 1

    assert checkpoint.load_provenance(reference.directory) == provenance


def test_missing_completed_manifest_rejected(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    reference = publish_reference(
        executor,
        race,
    )

    checkpoint, provenance = record_completed_snapshot(
        executor,
        request,
        reference,
    )

    (reference.directory / "manifest.json").unlink()

    validate = Mock()
    acquire = Mock()

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        validate,
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    with pytest.raises(FastF1BatchResumeError):
        executor.execute(request)

    validate.assert_not_called()
    acquire.assert_not_called()

    assert len(checkpoint.load_history()) == 1

    assert checkpoint.load_provenance(reference.directory) == provenance


def test_manifest_modified_during_completed_replay_rejected(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    reference = publish_reference(
        executor,
        race,
    )

    checkpoint, provenance = record_completed_snapshot(
        executor,
        request,
        reference,
    )

    def mutate_manifest(_item, replay_reference):
        (replay_reference.directory / "manifest.json").write_text(
            '{"changed_during_replay":true}',
            encoding="utf-8",
        )

    validate = Mock(side_effect=mutate_manifest)
    acquire = Mock()

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        validate,
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    with pytest.raises(FastF1BatchResumeError):
        executor.execute(request)

    validate.assert_called_once()
    acquire.assert_not_called()

    assert len(checkpoint.load_history()) == 1

    assert checkpoint.load_provenance(reference.directory) == provenance


def test_reused_provenance_survives_executor_restart(
    tmp_path,
    monkeypatch,
):
    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    first = make_executor(tmp_path)

    reference = publish_reference(
        first,
        race,
    )

    expected = FastF1SnapshotProvenance.capture(reference)

    monkeypatch.setattr(
        first,
        "_validate_reference",
        Mock(),
    )

    first_result = first.execute(request)

    assert first_result.complete_success
    assert first_result.reused_count == 1

    second = make_executor(tmp_path)

    validate = Mock()

    monkeypatch.setattr(
        second,
        "_validate_reference",
        validate,
    )

    second_result = second.execute(request)

    assert second_result.complete_success
    assert second_result.reused_count == 1

    validate.assert_called_once()

    checkpoint = second.checkpoint_for(request)

    assert checkpoint.load_all_provenance() == (expected,)

    assert len(checkpoint.load_history()) == 1


def test_reused_provenance_committed_before_callback(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(tmp_path)

    race = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(race,))

    reference = publish_reference(
        executor,
        race,
    )

    expected = FastF1SnapshotProvenance.capture(reference)

    checkpoint = executor.checkpoint_for(request)

    monkeypatch.setattr(
        executor,
        "_validate_reference",
        Mock(),
    )

    def callback(progress, outcome):
        assert progress.completed == 1
        assert outcome.successful

        assert checkpoint.load_provenance(reference.directory) == expected

        assert len(checkpoint.load_history()) == 1

        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        executor.execute(
            request,
            progress_callback=callback,
        )

    reopened = make_executor(tmp_path)

    monkeypatch.setattr(
        reopened,
        "_validate_reference",
        Mock(),
    )

    result = reopened.execute(request)

    assert result.complete_success
    assert result.reused_count == 1

    assert reopened.checkpoint_for(request).load_all_provenance() == (expected,)


# ------------------------------------------------------------
# Failure policy and cooldown persistence
# ------------------------------------------------------------


def test_stop_policy_persists_skipped_races(tmp_path):
    executor = make_executor(
        tmp_path,
        failure_policy=BatchFailurePolicy.STOP,
    )

    request = make_request()

    result = executor.execute(request)

    assert result.missing_count == 1
    assert result.skipped_count == 2

    rows = executor.checkpoint_for(request).load()

    assert [row["status"] for row in rows] == [
        "missing",
        "skipped",
        "skipped",
    ]


def test_expired_cooldown_does_not_sleep(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(tmp_path)
    request = make_request()

    checkpoint = executor.checkpoint_for(request)
    checkpoint.initialize()

    checkpoint.record(
        FastF1BatchRaceResult(
            request=request.races[0],
            status=BatchRaceStatus.FAILED,
            failure_kind=AcquisitionFailureKind.RATE_LIMIT,
        ),
        cooldown_until=(datetime.now(UTC) - timedelta(seconds=10)),
    )

    pause = Mock()

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_batch_resume.sleep",
        pause,
    )

    executor._wait_for_cooldown(checkpoint)

    pause.assert_not_called()


def test_rate_limit_deadline_persisted(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    request = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        Mock(
            side_effect=FastF1ClientError(
                "Rate limited.",
                kind=AcquisitionFailureKind.RATE_LIMIT,
                attempts=1,
            )
        ),
    )

    before = datetime.now(UTC)

    result = executor.execute(request)

    checkpoint = executor.checkpoint_for(request)

    deadline = checkpoint.load_cooldown()

    assert result.failed_count == 1
    assert deadline is not None

    assert deadline >= (before + timedelta(seconds=60))


# ------------------------------------------------------------
# Storage failure and callback validation
# ------------------------------------------------------------


def test_checkpoint_failure_prevents_progress_notification(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(tmp_path)
    request = make_request()

    checkpoint = executor.checkpoint_for(request)

    monkeypatch.setattr(
        executor,
        "checkpoint_for",
        Mock(return_value=checkpoint),
    )

    monkeypatch.setattr(
        checkpoint,
        "record",
        Mock(side_effect=OSError("Storage unavailable.")),
    )

    callback = Mock()

    with pytest.raises(OSError):
        executor.execute(
            request,
            progress_callback=callback,
        )

    callback.assert_not_called()


def test_invalid_callback_rejected(tmp_path):
    executor = make_executor(tmp_path)

    with pytest.raises(FastF1BatchResumeError):
        executor.execute(
            make_request(),
            progress_callback="invalid",
        )
