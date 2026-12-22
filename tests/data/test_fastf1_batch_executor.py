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
from f1_rsai.data.fastf1_batch_executor import FastF1BatchExecutor
from f1_rsai.data.fastf1_batch_result import (
    BatchRaceStatus,
    FastF1BatchProgress,
    FastF1BatchRaceResult,
    FastF1BatchResult,
    FastF1BatchResultError,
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
    return FastF1BatchExecutor(
        FastF1BatchConfig(
            acquisition=FastF1AcquisitionConfig(
                mode=mode,
                raw_dir=tmp_path / "raw",
                cache_dir=tmp_path / "cache",
            ),
            failure_policy=failure_policy,
            minimum_interval_seconds=0,
        )
    )


def test_all_missing(tmp_path):
    executor = make_executor(tmp_path)

    result = executor.execute(make_request())

    assert result.missing_count == 3
    assert result.successful_count == 0
    assert result.failed_count == 0
    assert result.coverage_fraction == 0
    assert not result.complete_success


def test_missing_does_not_contact_provider(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(tmp_path)

    acquire = Mock()
    save = Mock()

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    monkeypatch.setattr(
        executor.ingestor,
        "save",
        save,
    )

    executor.execute(make_request())

    acquire.assert_not_called()
    save.assert_not_called()


def test_stop_after_missing(tmp_path):
    executor = make_executor(
        tmp_path,
        failure_policy=BatchFailurePolicy.STOP,
    )

    result = executor.execute(make_request())

    assert result.missing_count == 1
    assert result.skipped_count == 2


def test_progress_notifications(tmp_path):
    executor = make_executor(tmp_path)

    callback = Mock()

    result = executor.execute(
        make_request(),
        progress_callback=callback,
    )

    assert callback.call_count == 3

    calls = callback.call_args_list

    assert calls[0].args[0].completed == 1
    assert calls[1].args[0].completed == 2
    assert calls[2].args[0].completed == 3

    assert calls[2].args[0] == result.progress
    assert result.progress.completion_fraction == 1.0


def test_invalid_callback(tmp_path):
    executor = make_executor(tmp_path)

    with pytest.raises(RuntimeError):
        executor.execute(
            make_request(),
            progress_callback="invalid",
        )


def test_callback_failure_propagates(tmp_path):
    executor = make_executor(tmp_path)

    callback = Mock(side_effect=RuntimeError("Observer failed."))

    with pytest.raises(
        RuntimeError,
        match="Observer failed",
    ):
        executor.execute(
            make_request(),
            progress_callback=callback,
        )

    callback.assert_called_once()


def test_continue_after_provider_failure(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    acquire = Mock(
        side_effect=FastF1ClientError(
            "Provider unavailable.",
            kind=AcquisitionFailureKind.NETWORK,
            attempts=1,
        )
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    result = executor.execute(make_request())

    assert result.failed_count == 3
    assert result.skipped_count == 0
    assert acquire.call_count == 3

    assert all(
        outcome.failure_kind is AcquisitionFailureKind.NETWORK for outcome in result.outcomes
    )


def test_stop_after_provider_failure(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
        BatchFailurePolicy.STOP,
    )

    acquire = Mock(
        side_effect=FastF1ClientError(
            "Authentication failed.",
            kind=AcquisitionFailureKind.AUTHENTICATION,
            attempts=1,
        )
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        acquire,
    )

    result = executor.execute(make_request())

    assert result.failed_count == 1
    assert result.skipped_count == 2

    acquire.assert_called_once()


def test_interrupt_propagates(
    tmp_path,
    monkeypatch,
):
    executor = make_executor(
        tmp_path,
        AcquisitionMode.ONLINE,
    )

    monkeypatch.setattr(
        executor.client,
        "fetch_race",
        Mock(side_effect=KeyboardInterrupt),
    )

    with pytest.raises(KeyboardInterrupt):
        executor.execute(make_request())


def test_invalid_elapsed_time():
    with pytest.raises(FastF1BatchResultError):
        FastF1BatchRaceResult(
            request=FastF1SessionRequest(2024, 4),
            status=BatchRaceStatus.SKIPPED,
            elapsed_seconds=-1,
        )


@pytest.mark.parametrize(
    "elapsed",
    [
        float("nan"),
        float("inf"),
        True,
        "1",
    ],
)
def test_invalid_elapsed_values(elapsed):
    with pytest.raises(FastF1BatchResultError):
        FastF1BatchRaceResult(
            request=FastF1SessionRequest(2024, 4),
            status=BatchRaceStatus.SKIPPED,
            elapsed_seconds=elapsed,
        )


@pytest.mark.parametrize(
    "status",
    [
        BatchRaceStatus.ACQUIRED,
        BatchRaceStatus.REUSED,
    ],
)
def test_success_requires_reference(status):
    with pytest.raises(FastF1BatchResultError):
        FastF1BatchRaceResult(
            request=FastF1SessionRequest(2024, 4),
            status=status,
        )


def test_failure_requires_category():
    with pytest.raises(FastF1BatchResultError):
        FastF1BatchRaceResult(
            request=FastF1SessionRequest(2024, 4),
            status=BatchRaceStatus.FAILED,
        )


def test_missing_requires_category():
    with pytest.raises(FastF1BatchResultError):
        FastF1BatchRaceResult(
            request=FastF1SessionRequest(2024, 4),
            status=BatchRaceStatus.MISSING,
        )


def test_skipped_cannot_have_failure():
    with pytest.raises(FastF1BatchResultError):
        FastF1BatchRaceResult(
            request=FastF1SessionRequest(2024, 4),
            status=BatchRaceStatus.SKIPPED,
            failure_kind=AcquisitionFailureKind.NETWORK,
        )


def test_incomplete_result_rejected():
    with pytest.raises(FastF1BatchResultError):
        FastF1BatchResult(
            request=make_request(),
            outcomes=(),
        )


def test_invalid_progress_counters():
    with pytest.raises(FastF1BatchResultError):
        FastF1BatchProgress(
            total=3,
            completed=2,
            successful=1,
            failed=0,
            missing=0,
            skipped=0,
        )


def test_progress_exceeds_total():
    with pytest.raises(FastF1BatchResultError):
        FastF1BatchProgress(
            total=1,
            completed=2,
            successful=2,
            failed=0,
            missing=0,
            skipped=0,
        )


def test_completion_and_coverage_are_distinct():
    progress = FastF1BatchProgress(
        total=4,
        completed=4,
        successful=2,
        failed=1,
        missing=1,
        skipped=0,
    )

    assert progress.completion_fraction == 1.0
    assert progress.coverage_fraction == 0.5
