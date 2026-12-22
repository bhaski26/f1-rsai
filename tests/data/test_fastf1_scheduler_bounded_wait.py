from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_provider_scheduler import (
    FastF1ProviderCooldownPending,
    FastF1ProviderScheduler,
)


@pytest.fixture
def scheduler(tmp_path):
    return FastF1ProviderScheduler(tmp_path / "cache")


def persist_deadline(scheduler, deadline):
    with scheduler.operation(minimum_interval_seconds=0) as reservation:
        reservation.extend_until(deadline)


@pytest.mark.parametrize(
    "days",
    [1, 3, 30, 365],
)
def test_long_cooldown_rejects_operation(
    scheduler,
    monkeypatch,
    days,
):
    deadline = datetime.now(UTC) + timedelta(days=days)

    persist_deadline(scheduler, deadline)

    sleeper = Mock()

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_provider_scheduler.sleep",
        sleeper,
    )

    with (
        pytest.raises(FastF1ProviderCooldownPending) as captured,
        scheduler.operation(minimum_interval_seconds=0),
    ):
        pytest.fail("Provider operation should not start.")

    assert captured.value.deadline == deadline

    sleeper.assert_not_called()

    assert scheduler.load_state() == (
        deadline,
        None,
    )


def test_unrepresentable_deadline_does_not_wait(
    scheduler,
    monkeypatch,
):
    deadline = datetime.max.replace(tzinfo=UTC)

    persist_deadline(scheduler, deadline)

    sleeper = Mock()

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_provider_scheduler.sleep",
        sleeper,
    )

    with (
        pytest.raises(FastF1ProviderCooldownPending),
        scheduler.operation(minimum_interval_seconds=0),
    ):
        pytest.fail("Provider operation should not start.")

    sleeper.assert_not_called()


def test_cooldown_rejection_releases_lock(
    scheduler,
):
    deadline = datetime.now(UTC) + timedelta(days=3)

    persist_deadline(scheduler, deadline)

    second = FastF1ProviderScheduler(
        scheduler.cache_dir,
        lock_timeout_seconds=0.1,
    )

    for instance in (scheduler, second):
        with (
            pytest.raises(FastF1ProviderCooldownPending),
            instance.operation(minimum_interval_seconds=0),
        ):
            pytest.fail("Provider operation should not start.")


def test_cooldown_error_contains_deadline():
    deadline = datetime.now(UTC) + timedelta(days=3)

    error = FastF1ProviderCooldownPending(deadline)

    assert error.deadline == deadline

    assert deadline.isoformat() in str(error)


def test_repeated_rejection_preserves_deadline(
    scheduler,
):
    deadline = datetime.now(UTC) + timedelta(days=3)

    persist_deadline(scheduler, deadline)

    for _ in range(3):
        with (
            pytest.raises(FastF1ProviderCooldownPending),
            scheduler.operation(minimum_interval_seconds=0),
        ):
            pytest.fail("Provider operation should not start.")

        assert scheduler.load_state() == (
            deadline,
            None,
        )
