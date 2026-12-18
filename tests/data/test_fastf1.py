from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pandas as pd
import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_cache import FastF1CacheError
from f1_rsai.data.fastf1_errors import AcquisitionFailureKind


@pytest.fixture
def session():
    return SimpleNamespace(
        event={
            "EventName": "Japanese Grand Prix",
            "RoundNumber": 4,
        },
        name="Race",
        date=datetime(2024, 4, 7, 5, 0, tzinfo=UTC).replace(tzinfo=None),
        load=Mock(),
        laps=pd.DataFrame(
            {
                "Driver": ["VER"],
                "DriverNumber": ["1"],
                "LapNumber": [1.0],
                "LapTime": [pd.Timedelta(seconds=95)],
                "Time": [pd.Timedelta(seconds=100)],
                "Stint": [1.0],
                "Compound": ["MEDIUM"],
                "TyreLife": [1.0],
                "FreshTyre": [True],
                "PitInTime": [pd.NaT],
                "PitOutTime": [pd.NaT],
                "TrackStatus": ["1"],
                "Position": [1.0],
                "IsAccurate": [True],
                "FastF1Generated": [False],
                "Deleted": [False],
            }
        ),
        weather_data=pd.DataFrame(
            {
                "Time": [pd.Timedelta(seconds=60)],
                "AirTemp": [22.0],
                "TrackTemp": [39.0],
                "Humidity": [44.0],
                "Pressure": [1012.5],
                "Rainfall": [False],
                "WindDirection": [179],
                "WindSpeed": [2.1],
            }
        ),
        race_control_messages=pd.DataFrame(
            {
                "Time": [pd.Timestamp("2024-04-07 05:00:00")],
                "Category": ["Flag"],
                "Message": ["GREEN FLAG"],
            }
        ),
        results=pd.DataFrame(
            {
                "DriverNumber": ["1"],
                "DriverId": ["max_verstappen"],
                "Abbreviation": ["VER"],
                "TeamName": ["Red Bull Racing"],
            }
        ),
    )


@pytest.fixture
def provider(monkeypatch, session):
    monkeypatch.delenv(
        "FASTF1_AUTH_METHOD",
        raising=False,
    )

    configure = Mock()
    set_enabled = Mock()
    offline_mode = Mock()
    set_auth_method = Mock()
    get_session = Mock(return_value=session)

    monkeypatch.setattr(
        "fastf1.Cache.configure",
        configure,
    )

    monkeypatch.setattr(
        "fastf1.Cache.set_enabled",
        set_enabled,
    )

    monkeypatch.setattr(
        "fastf1.Cache.offline_mode",
        offline_mode,
    )

    monkeypatch.setattr(
        "fastf1.set_auth_method",
        set_auth_method,
    )

    monkeypatch.setattr(
        "fastf1.get_session",
        get_session,
    )

    return SimpleNamespace(
        configure=configure,
        set_enabled=set_enabled,
        offline_mode=offline_mode,
        set_auth_method=set_auth_method,
        get_session=get_session,
        session=session,
    )


@pytest.fixture
def client(tmp_path):
    return FastF1Client(
        cache_dir=tmp_path / "fastf1",
    )


@pytest.fixture
def request_data():
    return FastF1SessionRequest(
        season=2024,
        round=4,
    )


@pytest.mark.parametrize(
    "season",
    [
        2018,
        2020,
        2024,
        datetime.now(UTC).year,
    ],
)
def test_valid_season(season):
    request = FastF1SessionRequest(
        season=season,
        round=1,
    )

    assert request.season == season


@pytest.mark.parametrize(
    "season",
    [
        2017,
        1950,
        0,
        -1,
        datetime.now(UTC).year + 1,
        "2024",
        2024.0,
        True,
        None,
    ],
)
def test_invalid_season(season):
    with pytest.raises(ValueError):
        FastF1SessionRequest(
            season=season,
            round=1,
        )


@pytest.mark.parametrize(
    "race_round",
    [0, -1, 1.5, "4", True, None],
)
def test_invalid_round(race_round):
    with pytest.raises(ValueError):
        FastF1SessionRequest(
            season=2024,
            round=race_round,
        )


def test_cache_configuration(
    client,
    provider,
    request_data,
):
    client.fetch_race(request_data)

    assert client.cache_dir.is_dir()

    provider.configure.assert_called_once_with(
        cache_dir=str(client.cache_dir),
        force_renew=False,
        ignore_version=False,
        use_requests_cache=True,
    )

    provider.set_enabled.assert_called_once_with()

    provider.offline_mode.assert_called_once_with(False)

    assert provider.set_auth_method.call_args_list == [
        call(None),
        call(None),
    ]


def test_cache_path_is_absolute(client):
    assert isinstance(client.cache_dir, Path)
    assert client.cache_dir.is_absolute()


def test_session_request(
    client,
    provider,
    request_data,
):
    client.fetch_race(request_data)

    provider.get_session.assert_called_once_with(
        2024,
        4,
        "R",
    )


def test_session_load_configuration(
    client,
    provider,
    request_data,
):
    client.fetch_race(request_data)

    provider.session.load.assert_called_once_with(
        laps=True,
        telemetry=False,
        weather=True,
        messages=True,
    )


def test_successful_acquisition(
    client,
    provider,
    request_data,
):
    data = client.fetch_race(request_data)

    assert data.request == request_data
    assert data.event_name == "Japanese Grand Prix"
    assert data.session_name == "Race"

    assert data.session_date == datetime(
        2024,
        4,
        7,
        5,
        0,
        tzinfo=UTC,
    ).replace(tzinfo=None)

    assert data.retrieved_at.tzinfo == UTC
    assert data.provider_version

    assert len(data.laps) == 1
    assert len(data.weather) == 1
    assert len(data.race_control_messages) == 1
    assert len(data.results) == 1


@pytest.mark.parametrize(
    "source_name,result_name",
    [
        ("laps", "laps"),
        ("weather_data", "weather"),
        (
            "race_control_messages",
            "race_control_messages",
        ),
        ("results", "results"),
    ],
)
def test_defensive_dataframe_copy(
    client,
    provider,
    request_data,
    source_name,
    result_name,
):
    data = client.fetch_race(request_data)

    source = getattr(
        provider.session,
        source_name,
    )

    result = getattr(data, result_name)

    assert result is not source

    pd.testing.assert_frame_equal(
        source,
        result,
    )

    column = result.columns[0]
    original_value = source.iloc[0, 0]

    result.drop(
        columns=[column],
        inplace=True,
    )

    assert column in source.columns
    assert source.iloc[0, 0] == original_value


def test_wrong_round(
    client,
    provider,
    request_data,
):
    provider.session.event["RoundNumber"] = 5

    with pytest.raises(
        FastF1ClientError,
        match="round does not match",
    ) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.INVALID_DATA
    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False


def test_wrong_session(
    client,
    provider,
    request_data,
):
    provider.session.name = "Qualifying"

    with pytest.raises(
        FastF1ClientError,
        match="not a race",
    ) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.INVALID_DATA
    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False


def test_wrong_season(
    client,
    provider,
    request_data,
):
    provider.session.date = datetime(
        2023,
        4,
        7,
        tzinfo=UTC,
    ).replace(tzinfo=None)

    with pytest.raises(
        FastF1ClientError,
        match="season does not match",
    ) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.INVALID_DATA
    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False


def test_missing_session_date(
    client,
    provider,
    request_data,
):
    provider.session.date = pd.NaT

    with pytest.raises(
        FastF1ClientError,
        match="date is unavailable",
    ) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.MISSING_DATA
    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False


@pytest.mark.parametrize(
    "attribute",
    [
        "laps",
        "weather_data",
        "race_control_messages",
        "results",
    ],
)
def test_empty_table(
    client,
    provider,
    request_data,
    attribute,
):
    table = getattr(
        provider.session,
        attribute,
    )

    setattr(
        provider.session,
        attribute,
        table.iloc[:0],
    )

    with pytest.raises(
        FastF1ClientError,
        match="contains no records",
    ) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.MISSING_DATA
    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False


@pytest.mark.parametrize(
    "attribute,column",
    [
        ("laps", "DriverNumber"),
        ("laps", "LapNumber"),
        ("laps", "LapTime"),
        ("laps", "Compound"),
        ("laps", "TyreLife"),
        ("laps", "Stint"),
        ("laps", "TrackStatus"),
        ("laps", "IsAccurate"),
        ("laps", "FastF1Generated"),
        ("laps", "Deleted"),
        ("weather_data", "Time"),
        ("weather_data", "TrackTemp"),
        ("weather_data", "Rainfall"),
        ("race_control_messages", "Message"),
        ("race_control_messages", "Time"),
        ("results", "DriverId"),
        ("results", "DriverNumber"),
    ],
)
def test_missing_required_column(
    client,
    provider,
    request_data,
    attribute,
    column,
):
    table = getattr(
        provider.session,
        attribute,
    )

    setattr(
        provider.session,
        attribute,
        table.drop(columns=[column]),
    )

    with pytest.raises(
        FastF1ClientError,
        match="missing required columns",
    ) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.INVALID_DATA
    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False


def test_duplicate_columns(
    client,
    provider,
    request_data,
):
    laps = provider.session.laps

    provider.session.laps = pd.concat(
        [laps, laps[["LapNumber"]]],
        axis=1,
    )

    with pytest.raises(
        FastF1ClientError,
        match="duplicate columns",
    ) as exc_info:
        client.fetch_race(request_data)

    assert exc_info.value.kind == AcquisitionFailureKind.INVALID_DATA
    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False


def test_invalid_table_type():
    with pytest.raises(
        FastF1ClientError,
        match="must be a pandas DataFrame",
    ) as exc_info:
        FastF1Client._validate_table(
            "Invalid table",
            [],
            set(),
        )

    assert exc_info.value.kind == AcquisitionFailureKind.INVALID_DATA


def test_missing_lap_time_is_preserved(
    client,
    provider,
    request_data,
):
    provider.session.laps.loc[0, "LapTime"] = pd.NaT

    data = client.fetch_race(request_data)

    assert pd.isna(data.laps.loc[0, "LapTime"])


def test_quality_flags_are_preserved(
    client,
    provider,
    request_data,
):
    laps = provider.session.laps

    laps.loc[0, "FastF1Generated"] = True
    laps.loc[0, "Deleted"] = True
    laps.loc[0, "IsAccurate"] = False

    data = client.fetch_race(request_data)

    assert bool(data.laps.loc[0, "FastF1Generated"])

    assert bool(data.laps.loc[0, "Deleted"])

    assert not bool(data.laps.loc[0, "IsAccurate"])


@pytest.mark.parametrize(
    "failure_stage",
    [
        "configure",
        "get_session",
        "load",
    ],
)
def test_provider_failure_is_wrapped(
    client,
    provider,
    request_data,
    failure_stage,
):
    original_error = RuntimeError("Simulated provider failure")

    if failure_stage == "load":
        provider.session.load.side_effect = original_error
    else:
        getattr(
            provider,
            failure_stage,
        ).side_effect = original_error

    with pytest.raises(
        FastF1ClientError,
        match="Failed to acquire race session 2024/4",
    ) as exc_info:
        client.fetch_race(request_data)

    error = exc_info.value

    assert error.kind == AcquisitionFailureKind.UNKNOWN
    assert error.attempts == 1
    assert error.retryable is False

    if failure_stage == "configure":
        assert isinstance(
            error.__cause__,
            FastF1CacheError,
        )

        assert error.__cause__.__cause__ is original_error

        provider.get_session.assert_not_called()
        provider.session.load.assert_not_called()
        provider.set_auth_method.assert_not_called()

    else:
        assert error.__cause__ is original_error

        assert provider.set_auth_method.call_args_list == [
            call(None),
            call(None),
        ]

        if failure_stage == "get_session":
            provider.session.load.assert_not_called()


def test_keyboard_interrupt_is_not_swallowed(
    client,
    provider,
    request_data,
):
    provider.session.load.side_effect = KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        client.fetch_race(request_data)

    assert provider.set_auth_method.call_args_list == [
        call(None),
        call(None),
    ]
