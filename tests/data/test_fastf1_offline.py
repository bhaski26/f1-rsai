from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_snapshot_acquisition import (
    FastF1SnapshotAcquisitionError,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    SNAPSHOT_TIMESTAMP_FORMAT,
    SnapshotSelection,
    SnapshotSelectionMode,
)
from f1_rsai.data.ingestion.fastf1_reader import (
    FastF1SnapshotReader,
)


@pytest.fixture
def client(tmp_path):
    return FastF1OfflineClient(tmp_path / "raw")


@pytest.fixture
def race_request():
    return FastF1SessionRequest(2024, 4)


@pytest.fixture(autouse=True)
def forbid_provider_access(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("Offline client attempted provider access."))

    operations = (
        "fastf1.get_session",
        "fastf1.set_auth_method",
        "fastf1.Cache.configure",
        "requests.sessions.Session.request",
        "socket.socket.connect",
        "socket.socket.connect_ex",
        "socket.getaddrinfo",
    )

    for operation in operations:
        monkeypatch.setattr(
            operation,
            forbidden,
        )

    yield

    forbidden.assert_not_called()


def test_uses_production_reader(client):
    assert isinstance(
        client.reader,
        FastF1SnapshotReader,
    )


def test_missing_raw_directory_not_created(client):
    assert not client.acquisition.catalog.raw_dir.exists()


def test_missing_race_discovery(
    client,
    race_request,
):
    assert client.discover(race_request) == ()


def test_missing_race_acquisition(
    client,
    race_request,
):
    with pytest.raises(FastF1SnapshotAcquisitionError):
        client.fetch_race(race_request)


@pytest.mark.parametrize(
    "mode",
    [
        SnapshotSelectionMode.EXACT,
        SnapshotSelectionMode.AS_OF,
    ],
)
def test_missing_historical_selection(
    client,
    race_request,
    mode,
):
    selection = SnapshotSelection(
        mode=mode,
        timestamp=datetime(2026, 12, 15, tzinfo=UTC),
    )

    with pytest.raises(FastF1SnapshotAcquisitionError):
        client.fetch_race(
            race_request,
            selection,
        )


@pytest.fixture
def corrupt_snapshot(client):
    timestamp = datetime(2026, 12, 15, tzinfo=UTC)

    directory = client.acquisition.catalog.race_directory(
        2024,
        4,
    ) / ("retrieved_" + timestamp.strftime(SNAPSHOT_TIMESTAMP_FORMAT))

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    return directory


def test_corrupt_snapshot_discoverable(
    client,
    race_request,
    corrupt_snapshot,
):
    references = client.discover(race_request)

    assert len(references) == 1

    assert references[0].directory == corrupt_snapshot


def test_corrupt_snapshot_rejected_by_real_reader(
    client,
    race_request,
    corrupt_snapshot,
):
    with pytest.raises(FastF1SnapshotAcquisitionError):
        client.fetch_race(race_request)


def test_corrupt_snapshot_replay_rejected(
    client,
    race_request,
    corrupt_snapshot,
):
    reference = client.discover(race_request)[0]

    with pytest.raises(FastF1SnapshotAcquisitionError):
        client.replay(reference)


def test_failed_acquisition_does_not_modify_manifest(
    client,
    race_request,
    corrupt_snapshot,
):
    manifest = corrupt_snapshot / "manifest.json"

    before = manifest.read_bytes()
    modified = manifest.stat().st_mtime_ns

    with pytest.raises(FastF1SnapshotAcquisitionError):
        client.fetch_race(race_request)

    assert manifest.read_bytes() == before
    assert manifest.stat().st_mtime_ns == modified


def test_invalid_replay_reference(client):
    with pytest.raises(FastF1SnapshotAcquisitionError):
        client.replay(None)


def test_offline_client_independent_of_provider_health(
    client,
    race_request,
    monkeypatch,
):
    from f1_rsai.data import fastf1_cache
    from f1_rsai.data.fastf1_lifecycle import (
        LifecycleFailureKind,
        ProviderHealthGuard,
        record_lifecycle_failure,
    )

    health = ProviderHealthGuard()

    error = RuntimeError("Provider restoration failed")

    record_lifecycle_failure(
        error,
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
        "Provider unavailable.",
    )

    health.record_failure(error)

    monkeypatch.setattr(
        fastf1_cache,
        "PROVIDER_HEALTH",
        health,
    )

    assert not health.is_healthy

    assert client.discover(race_request) == ()
