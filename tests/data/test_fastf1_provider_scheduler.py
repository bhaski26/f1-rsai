from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_provider_scheduler import (
    FastF1ProviderOperation,
    FastF1ProviderScheduler,
    FastF1ProviderSchedulerError,
    FastF1ProviderSchedulerLockTimeout,
)


@pytest.fixture
def scheduler(tmp_path):
    return FastF1ProviderScheduler(
        tmp_path / "cache",
        lock_timeout_seconds=0.2,
        interruption_cooldown_seconds=60,
    )


def execute_sql(
    scheduler,
    sql,
    parameters=(),
):
    with closing(sqlite3.connect(scheduler.database_path)) as connection, connection:
        connection.execute(
            sql,
            parameters,
        )


def test_initial_state(scheduler):
    scheduler.initialize()

    assert scheduler.load_state() == (
        None,
        None,
    )


def test_initialization_is_idempotent(scheduler):
    scheduler.initialize()
    scheduler.initialize()

    assert scheduler.load_state() == (
        None,
        None,
    )


def test_scheduler_does_not_create_provider_cache(
    scheduler,
):
    scheduler.initialize()

    assert scheduler.directory.is_dir()
    assert not scheduler.cache_dir.exists()


def test_operation_persists_active_state(
    scheduler,
):
    with scheduler.operation(minimum_interval_seconds=0):
        cooldown, active = scheduler.load_state()

        assert cooldown is None
        assert active is not None
        assert active.tzinfo is UTC

    cooldown, active = scheduler.load_state()

    assert cooldown is not None
    assert active is None


def test_minimum_interval_is_persisted(
    scheduler,
):
    with scheduler.operation(minimum_interval_seconds=10):
        pass

    cooldown, active = scheduler.load_state()

    assert active is None
    assert cooldown is not None

    assert cooldown >= (datetime.now(UTC) + timedelta(seconds=9))


def test_extended_cooldown_is_persisted(
    scheduler,
):
    with scheduler.operation(minimum_interval_seconds=2) as operation:
        operation.extend_cooldown(120)

    cooldown, active = scheduler.load_state()

    assert active is None
    assert cooldown is not None

    assert cooldown >= (datetime.now(UTC) + timedelta(seconds=119))


def test_cooldown_cannot_be_shortened():
    operation = FastF1ProviderOperation(minimum_interval_seconds=10)

    operation.extend_cooldown(5)

    assert operation.cooldown_seconds == 10

    operation.extend_cooldown(60)
    operation.extend_cooldown(20)

    assert operation.cooldown_seconds == 60


def test_closed_operation_cannot_be_modified(
    scheduler,
):
    with scheduler.operation(minimum_interval_seconds=0) as operation:
        pass

    with pytest.raises(
        FastF1ProviderSchedulerError,
        match="already closed",
    ):
        operation.extend_cooldown(10)


def test_shared_cache_has_shared_state(
    scheduler,
):
    second = FastF1ProviderScheduler(scheduler.cache_dir)

    with scheduler.operation(minimum_interval_seconds=30):
        pass

    second.initialize()

    assert second.database_path == scheduler.database_path

    assert second.load_state() == scheduler.load_state()


def test_different_caches_have_independent_state(
    scheduler,
    tmp_path,
):
    second = FastF1ProviderScheduler(tmp_path / "another_cache")

    with scheduler.operation(minimum_interval_seconds=30):
        pass

    second.initialize()

    assert second.database_path != scheduler.database_path

    assert second.load_state() == (
        None,
        None,
    )


def test_shared_scheduler_lock_prevents_overlap(
    scheduler,
):
    second = FastF1ProviderScheduler(
        scheduler.cache_dir,
        lock_timeout_seconds=0.1,
    )

    with (
        scheduler.operation(minimum_interval_seconds=0),
        pytest.raises(FastF1ProviderSchedulerLockTimeout),
        second.operation(minimum_interval_seconds=0),
    ):
        pytest.fail("Overlapping operation was permitted.")


def test_exception_applies_conservative_cooldown(
    scheduler,
):
    with (
        pytest.raises(
            RuntimeError,
            match="Provider failure",
        ),
        scheduler.operation(minimum_interval_seconds=0),
    ):
        raise RuntimeError("Provider failure")

    cooldown, active = scheduler.load_state()

    assert active is None
    assert cooldown is not None

    assert cooldown >= (datetime.now(UTC) + timedelta(seconds=59))


def test_interrupt_applies_conservative_cooldown(
    scheduler,
):
    with pytest.raises(KeyboardInterrupt), scheduler.operation(minimum_interval_seconds=0):
        raise KeyboardInterrupt

    cooldown, active = scheduler.load_state()

    assert active is None
    assert cooldown is not None

    assert cooldown >= (datetime.now(UTC) + timedelta(seconds=59))


def test_exception_preserves_longer_cooldown(
    scheduler,
):
    with pytest.raises(RuntimeError), scheduler.operation(minimum_interval_seconds=0) as operation:
        operation.extend_cooldown(180)

        raise RuntimeError("Rate limit")

    cooldown, active = scheduler.load_state()

    assert active is None
    assert cooldown is not None

    assert cooldown >= (datetime.now(UTC) + timedelta(seconds=179))


def test_expired_cooldown_does_not_sleep(
    scheduler,
    monkeypatch,
):
    scheduler.initialize()

    expired = datetime.now(UTC) - timedelta(seconds=60)

    execute_sql(
        scheduler,
        """
        UPDATE provider_state
        SET cooldown_until = ?
        """,
        (expired.isoformat(),),
    )

    sleeper = Mock()

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_provider_scheduler.sleep",
        sleeper,
    )

    with scheduler.operation(minimum_interval_seconds=0):
        pass

    sleeper.assert_not_called()


def test_future_cooldown_is_honored(
    scheduler,
    monkeypatch,
):
    scheduler.initialize()

    deadline = datetime.now(UTC) + timedelta(seconds=30)

    execute_sql(
        scheduler,
        """
        UPDATE provider_state
        SET cooldown_until = ?
        """,
        (deadline.isoformat(),),
    )

    observed = []

    def simulated_sleep(seconds):
        observed.append(seconds)

        expired = datetime.now(UTC) - timedelta(seconds=1)

        execute_sql(
            scheduler,
            """
            UPDATE provider_state
            SET cooldown_until = ?
            """,
            (expired.isoformat(),),
        )

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_provider_scheduler.sleep",
        simulated_sleep,
    )

    with scheduler.operation(minimum_interval_seconds=0):
        assert len(observed) == 1

    assert 0 < observed[0] <= 30


def test_abandoned_operation_applies_cooldown(
    scheduler,
    monkeypatch,
):
    scheduler.initialize()

    execute_sql(
        scheduler,
        """
        UPDATE provider_state
        SET active_since = ?
        """,
        (datetime.now(UTC).isoformat(),),
    )

    observed = []

    def simulated_sleep(seconds):
        observed.append(seconds)

        expired = datetime.now(UTC) - timedelta(seconds=1)

        execute_sql(
            scheduler,
            """
            UPDATE provider_state
            SET cooldown_until = ?
            """,
            (expired.isoformat(),),
        )

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_provider_scheduler.sleep",
        simulated_sleep,
    )

    with scheduler.operation(minimum_interval_seconds=0):
        assert len(observed) == 1

    assert 59 <= observed[0] <= 60


def test_abandoned_operation_preserves_longer_deadline(
    scheduler,
):
    scheduler.initialize()

    deadline = datetime.now(UTC) + timedelta(seconds=600)

    execute_sql(
        scheduler,
        """
        UPDATE provider_state
        SET cooldown_until = ?,
            active_since = ?
        """,
        (
            deadline.isoformat(),
            datetime.now(UTC).isoformat(),
        ),
    )

    scheduler._recover_interruption()

    assert scheduler.load_state() == (
        deadline,
        None,
    )


@pytest.mark.parametrize(
    "value",
    [
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        86401,
        True,
        "10",
        None,
    ],
)
def test_invalid_operation_interval_rejected(
    scheduler,
    value,
):
    with (
        pytest.raises(FastF1ProviderSchedulerError),
        scheduler.operation(minimum_interval_seconds=value),
    ):
        pytest.fail("Invalid interval was accepted.")


@pytest.mark.parametrize(
    "value",
    [
        -1,
        float("nan"),
        float("inf"),
        86401,
        True,
        "10",
    ],
)
def test_invalid_extension_rejected(value):
    operation = FastF1ProviderOperation(minimum_interval_seconds=10)

    with pytest.raises(FastF1ProviderSchedulerError):
        operation.extend_cooldown(value)

    assert operation.cooldown_seconds == 10


@pytest.mark.parametrize(
    "value",
    [
        "invalid",
        "2026-01-01T00:00:00",
        "",
        "2026-99-99T00:00:00+00:00",
    ],
)
def test_invalid_persisted_timestamp_rejected(
    scheduler,
    value,
):
    scheduler.initialize()

    execute_sql(
        scheduler,
        """
        UPDATE provider_state
        SET cooldown_until = ?
        """,
        (value,),
    )

    with pytest.raises(FastF1ProviderSchedulerError):
        scheduler.load_state()


def test_unexpected_table_rejected(scheduler):
    scheduler.initialize()

    execute_sql(
        scheduler,
        """
        CREATE TABLE unexpected (
            value TEXT
        )
        """,
    )

    with pytest.raises(
        FastF1ProviderSchedulerError,
        match="schema mismatch",
    ):
        scheduler.initialize()


def test_unexpected_trigger_rejected(scheduler):
    scheduler.initialize()

    execute_sql(
        scheduler,
        """
        CREATE TRIGGER unexpected
        AFTER UPDATE ON provider_state
        BEGIN
            SELECT 1;
        END
        """,
    )

    with pytest.raises(FastF1ProviderSchedulerError):
        scheduler.load_state()


def test_metadata_mismatch_rejected(scheduler):
    scheduler.initialize()

    execute_sql(
        scheduler,
        """
        UPDATE metadata
        SET value = 'another-provider'
        WHERE key = 'provider'
        """,
    )

    with pytest.raises(
        FastF1ProviderSchedulerError,
        match="identity mismatch",
    ):
        scheduler.load_state()


def test_missing_state_rejected(scheduler):
    scheduler.initialize()

    execute_sql(
        scheduler,
        "DELETE FROM provider_state",
    )

    with pytest.raises(
        FastF1ProviderSchedulerError,
        match="state inventory",
    ):
        scheduler.load_state()


def test_missing_database_is_not_recreated_on_read(
    scheduler,
):
    scheduler.initialize()

    scheduler.database_path.unlink()

    with pytest.raises(sqlite3.OperationalError):
        scheduler.load_state()

    assert not scheduler.database_path.exists()
