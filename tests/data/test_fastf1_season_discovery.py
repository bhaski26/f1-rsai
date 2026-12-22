from datetime import UTC, datetime
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind
from f1_rsai.data.fastf1_race_catalog import FastF1RaceCatalogError
from f1_rsai.data.fastf1_season_discovery import (
    FastF1SeasonDiscovery,
    FastF1SeasonDiscoveryError,
)


def make_row(
    round_number=1,
    race_date="2024-03-02T15:00:00",
    **overrides,
):
    row = {
        "RoundNumber": round_number,
        "EventName": "Bahrain Grand Prix",
        "Country": "Bahrain",
        "Location": "Sakhir",
        "EventFormat": "conventional",
        "F1ApiSupport": True,
    }

    for number in range(1, 6):
        row[f"Session{number}"] = None
        row[f"Session{number}DateUtc"] = pd.NaT

    row["Session5"] = "Race"
    row["Session5DateUtc"] = pd.Timestamp(race_date)

    row.update(overrides)

    return row


def make_discovery(tmp_path, **overrides):
    config = FastF1AcquisitionConfig(
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
        **overrides,
    )

    return FastF1SeasonDiscovery(config)


def test_parse_valid_schedule():
    schedule = pd.DataFrame([make_row()])

    catalog = FastF1SeasonDiscovery.parse_schedule(
        2024,
        schedule,
    )

    assert len(catalog.events) == 1

    event = catalog.events[0]

    assert event.round_number == 1
    assert event.event_name == "Bahrain Grand Prix"
    assert event.scheduled_at == datetime(2024, 3, 2, 15, tzinfo=UTC)


def test_testing_excluded():
    schedule = pd.DataFrame(
        [
            make_row(0, EventFormat="testing"),
            make_row(1),
        ]
    )

    catalog = FastF1SeasonDiscovery.parse_schedule(
        2024,
        schedule,
    )

    assert len(catalog.events) == 1


def test_race_slot_not_assumed():
    schedule = pd.DataFrame(
        [
            make_row(
                Session5=None,
                Session5DateUtc=pd.NaT,
                Session4="Race",
                Session4DateUtc=pd.Timestamp("2024-03-02T15:00:00"),
            )
        ]
    )

    catalog = FastF1SeasonDiscovery.parse_schedule(
        2024,
        schedule,
    )

    assert len(catalog.events) == 1


def test_future_race_excluded():
    schedule = pd.DataFrame([make_row()])

    catalog = FastF1SeasonDiscovery.parse_schedule(
        2024,
        schedule,
        cutoff=datetime(2024, 1, 1, tzinfo=UTC),
    )

    assert catalog.events == ()


def test_cutoff_boundary_excluded():
    schedule = pd.DataFrame([make_row()])

    catalog = FastF1SeasonDiscovery.parse_schedule(
        2024,
        schedule,
        cutoff=datetime(2024, 3, 2, 15, tzinfo=UTC),
    )

    assert catalog.events == ()


def test_naive_cutoff_rejected():
    schedule = pd.DataFrame([make_row()])

    with pytest.raises(FastF1SeasonDiscoveryError):
        FastF1SeasonDiscovery.parse_schedule(
            2024,
            schedule,
            cutoff=datetime(2024, 1, 1, tzinfo=UTC).replace(tzinfo=None),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"RoundNumber": 0},
        {"RoundNumber": -1},
        {"RoundNumber": True},
        {"RoundNumber": 1.5},
        {"RoundNumber": "1"},
        {"EventName": ""},
        {"Country": None},
        {"Location": ""},
        {"EventFormat": None},
        {"Session5": None},
        {"Session4": "Race"},
        {"Session5DateUtc": pd.NaT},
        {"Session5DateUtc": pd.Timestamp("2023-03-02T15:00:00")},
    ],
)
def test_invalid_schedule_event(overrides):
    schedule = pd.DataFrame([make_row(**overrides)])

    with pytest.raises(FastF1RaceCatalogError):
        FastF1SeasonDiscovery.parse_schedule(
            2024,
            schedule,
        )


def test_duplicate_round_rejected():
    schedule = pd.DataFrame([make_row(), make_row()])

    with pytest.raises(FastF1RaceCatalogError):
        FastF1SeasonDiscovery.parse_schedule(
            2024,
            schedule,
        )


def test_empty_schedule_rejected():
    with pytest.raises(FastF1RaceCatalogError):
        FastF1SeasonDiscovery.parse_schedule(
            2024,
            pd.DataFrame(),
        )


def test_missing_column_rejected():
    schedule = pd.DataFrame([make_row()]).drop(columns=["EventName"])

    with pytest.raises(FastF1RaceCatalogError):
        FastF1SeasonDiscovery.parse_schedule(
            2024,
            schedule,
        )


def test_duplicate_columns_rejected():
    schedule = pd.DataFrame([make_row()])

    schedule = pd.concat(
        [schedule, schedule[["EventName"]]],
        axis=1,
    )

    with pytest.raises(FastF1RaceCatalogError):
        FastF1SeasonDiscovery.parse_schedule(
            2024,
            schedule,
        )


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.CACHE_ONLY,
        AcquisitionMode.SNAPSHOT_ONLY,
    ],
)
def test_offline_discovery_rejected(tmp_path, mode):
    with pytest.raises(FastF1SeasonDiscoveryError) as captured:
        make_discovery(tmp_path, mode=mode)

    assert captured.value.kind is (AcquisitionFailureKind.CONFIGURATION)


def test_force_renew_rejected(tmp_path):
    with pytest.raises(FastF1SeasonDiscoveryError):
        make_discovery(
            tmp_path,
            force_renew=True,
        )


@pytest.mark.parametrize(
    "season",
    [2017, 9999, True, "2024"],
)
def test_invalid_season(tmp_path, season):
    discovery = make_discovery(tmp_path)

    with pytest.raises(FastF1SeasonDiscoveryError) as captured:
        discovery.discover(season)

    assert captured.value.kind is (AcquisitionFailureKind.INVALID_REQUEST)

    assert captured.value.attempts == 0


def test_transient_retry(tmp_path, monkeypatch):
    discovery = make_discovery(tmp_path)

    catalog = discovery.parse_schedule(
        2024,
        pd.DataFrame([make_row()]),
    )

    acquire = Mock(
        side_effect=[
            requests.exceptions.Timeout(),
            catalog,
        ]
    )

    pause = Mock()

    monkeypatch.setattr(
        discovery,
        "_discover_once",
        acquire,
    )

    monkeypatch.setattr(
        "f1_rsai.data.fastf1_season_discovery.sleep",
        pause,
    )

    assert discovery.discover(2024) == catalog
    assert acquire.call_count == 2

    pause.assert_called_once_with(1.0)


def test_invalid_data_not_retried(
    tmp_path,
    monkeypatch,
):
    discovery = make_discovery(tmp_path)

    acquire = Mock(side_effect=FastF1RaceCatalogError("Invalid schedule."))

    monkeypatch.setattr(
        discovery,
        "_discover_once",
        acquire,
    )

    with pytest.raises(FastF1SeasonDiscoveryError) as captured:
        discovery.discover(2024)

    assert captured.value.kind is (AcquisitionFailureKind.INVALID_DATA)

    assert captured.value.attempts == 1
    assert not captured.value.retryable
    assert acquire.call_count == 1


@pytest.mark.parametrize(
    "seasons",
    [
        (),
        [],
        (2024, 2024),
        (2024, 2017),
        tuple(range(51)),
    ],
)
def test_invalid_season_collection(
    tmp_path,
    monkeypatch,
    seasons,
):
    discovery = make_discovery(tmp_path)

    acquire = Mock()

    monkeypatch.setattr(
        discovery,
        "discover",
        acquire,
    )

    with pytest.raises(FastF1SeasonDiscoveryError):
        discovery.discover_many(seasons)

    acquire.assert_not_called()


def test_multi_season_discovery(
    tmp_path,
    monkeypatch,
):
    discovery = make_discovery(tmp_path)

    first = discovery.parse_schedule(
        2023,
        pd.DataFrame([make_row(race_date="2023-03-05T15:00:00")]),
    )

    second = discovery.parse_schedule(
        2024,
        pd.DataFrame([make_row()]),
    )

    acquire = Mock(side_effect=[first, second])

    monkeypatch.setattr(
        discovery,
        "discover",
        acquire,
    )

    catalog = discovery.discover_many((2024, 2023))

    assert catalog.seasons == (2023, 2024)
    assert len(catalog.events) == 2

    calls = acquire.call_args_list

    assert calls[0].args == (2023,)
    assert calls[1].args == (2024,)

    assert calls[0].kwargs["cutoff"] == calls[1].kwargs["cutoff"]
