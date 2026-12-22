from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalPitStop,
    CanonicalRaceControlEvent,
    CanonicalRaceLap,
    CanonicalRaceResult,
    CanonicalSessionMetadata,
    CanonicalTyreStint,
    CanonicalWeatherObservation,
    RaceControlCategory,
    RaceDataQuality,
    RaceIdentity,
    RaceSourceProvenance,
    SessionIdentity,
    SessionType,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
    CanonicalRaceDataset,
)

TIMESTAMP = datetime(2026, 12, 22, 12, tzinfo=UTC)


@pytest.fixture
def session():
    return SessionIdentity(
        race=RaceIdentity(
            season=2024,
            round_number=4,
        )
    )


@pytest.fixture
def provenance():
    return RaceSourceProvenance(
        source="fastf1",
        source_record_id="test-record",
        retrieved_at=TIMESTAMP,
        provider_version="3.10.0",
        snapshot_manifest_sha256="a" * 64,
    )


@pytest.fixture
def base(session, provenance):
    return {
        "session": session,
        "provenance": provenance,
    }


@pytest.fixture
def metadata(base):
    return CanonicalSessionMetadata(
        **base,
        event_name="Japanese Grand Prix",
        session_name="Race",
    )


@pytest.fixture
def driver(base):
    return CanonicalDriverEntry(
        **base,
        driver_id="VER",
        driver_number=1,
        abbreviation="VER",
        constructor_name="Red Bull Racing",
    )


@pytest.fixture
def lap(base):
    return CanonicalRaceLap(
        **base,
        driver_id="VER",
        driver_number=1,
        lap_number=10,
        lap_time_seconds=94.5,
        lap_start_seconds=900,
        lap_end_seconds=994.5,
        stint_number=1,
        compound=TyreCompound.MEDIUM,
        tyre_age_laps=10,
    )


@pytest.fixture
def dataset(metadata, driver, lap):
    return CanonicalRaceDataset(
        metadata=metadata,
        drivers=(driver,),
        laps=(lap,),
    )


def test_race_identity(session):
    assert session.race.race_key == "2024_4"
    assert session.session_key == "2024_4_race"


def test_session_isolation(session):
    sprint = SessionIdentity(
        race=session.race,
        session_type=SessionType.SPRINT,
    )

    assert sprint.session_key != session.session_key


@pytest.mark.parametrize(
    "season,round_number",
    [
        (1949, 1),
        (2024, 0),
        (2024, -1),
        (True, 1),
        (2024, True),
        ("2024", 1),
        (2024, 1.5),
    ],
)
def test_invalid_race_identity(
    season,
    round_number,
):
    with pytest.raises(ValidationError):
        RaceIdentity(
            season=season,
            round_number=round_number,
        )


def test_provenance_normalizes_utc():
    local_time = datetime(
        2026,
        12,
        22,
        17,
        30,
        tzinfo=timezone(timedelta(hours=5, minutes=30)),
    )

    provenance = RaceSourceProvenance(
        source="fastf1",
        source_record_id="test",
        retrieved_at=local_time,
    )

    assert provenance.retrieved_at == TIMESTAMP
    assert provenance.retrieved_at.tzinfo is UTC


def test_naive_provenance_rejected():
    with pytest.raises(ValidationError):
        RaceSourceProvenance(
            source="fastf1",
            source_record_id="test",
            retrieved_at=TIMESTAMP.replace(tzinfo=None),
        )


@pytest.mark.parametrize(
    "digest",
    [
        "",
        "a" * 63,
        "a" * 65,
        "G" * 64,
        "A" * 64,
    ],
)
def test_invalid_provenance_digest(digest):
    with pytest.raises(ValidationError):
        RaceSourceProvenance(
            source="fastf1",
            source_record_id="test",
            retrieved_at=TIMESTAMP,
            snapshot_manifest_sha256=digest,
        )


def test_models_are_immutable(session):
    with pytest.raises(ValidationError):
        session.session_type = SessionType.SPRINT


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        RaceIdentity(
            season=2024,
            round_number=4,
            unexpected_field=True,
        )


def test_lap_identity(lap):
    assert lap.lap_key == (
        "2024_4_race",
        "VER",
        10,
    )

    assert not lap.is_pit_lap


def test_missing_lap_time_preserved(base):
    lap = CanonicalRaceLap(
        **base,
        driver_id="VER",
        lap_number=1,
    )

    assert lap.lap_time_seconds is None
    assert lap.compound is TyreCompound.UNKNOWN
    assert lap.tyre_age_laps is None


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_lap_times(base, value):
    with pytest.raises(ValidationError):
        CanonicalRaceLap(
            **base,
            driver_id="VER",
            lap_number=1,
            lap_time_seconds=value,
        )


@pytest.mark.parametrize(
    "start,end",
    [
        (100, 99),
        (100, 100),
    ],
)
def test_invalid_lap_interval(
    base,
    start,
    end,
):
    with pytest.raises(ValidationError):
        CanonicalRaceLap(
            **base,
            driver_id="VER",
            lap_number=1,
            lap_start_seconds=start,
            lap_end_seconds=end,
        )


def test_pit_lap_detection(base):
    lap = CanonicalRaceLap(
        **base,
        driver_id="VER",
        lap_number=15,
        pit_in_seconds=1500,
    )

    assert lap.is_pit_lap


def test_quality_flag(base):
    lap = CanonicalRaceLap(
        **base,
        driver_id="VER",
        lap_number=1,
        quality_flag=RaceDataQuality.SUSPECT,
    )

    assert lap.quality_flag is RaceDataQuality.SUSPECT


def test_weather_observation(base):
    weather = CanonicalWeatherObservation(
        **base,
        observation_seconds=60,
        air_temperature_celsius=22,
        track_temperature_celsius=39,
        humidity_percent=55,
        pressure_hpa=1010,
        rainfall=False,
        wind_direction_degrees=180,
        wind_speed_mps=2.5,
    )

    assert weather.rainfall is False
    assert weather.humidity_percent == 55


@pytest.mark.parametrize(
    "fields",
    [
        {"humidity_percent": -1},
        {"humidity_percent": 101},
        {"wind_direction_degrees": 361},
        {"wind_direction_degrees": -1},
        {"wind_speed_mps": -1},
        {"pressure_hpa": 0},
        {"air_temperature_celsius": float("nan")},
    ],
)
def test_invalid_weather(base, fields):
    with pytest.raises(ValidationError):
        CanonicalWeatherObservation(
            **base,
            observation_seconds=60,
            **fields,
        )


def test_negative_temperature_allowed(base):
    weather = CanonicalWeatherObservation(
        **base,
        observation_seconds=60,
        air_temperature_celsius=-2,
    )

    assert weather.air_temperature_celsius == -2


def test_race_control_event(base):
    event = CanonicalRaceControlEvent(
        **base,
        event_id="event-1",
        event_at=TIMESTAMP,
        category=RaceControlCategory.FLAG,
        message="YELLOW FLAG",
        flag="YELLOW",
    )

    assert event.event_at == TIMESTAMP


def test_race_control_requires_time(base):
    with pytest.raises(ValidationError):
        CanonicalRaceControlEvent(
            **base,
            event_id="event-1",
            category=RaceControlCategory.FLAG,
            message="YELLOW FLAG",
        )


def test_race_result(base):
    result = CanonicalRaceResult(
        **base,
        driver_id="VER",
        finishing_position=1,
        grid_position=1,
        completed_laps=53,
        points=25,
        status="Finished",
    )

    assert result.points == 25


def test_unclassified_result_preserved(base):
    result = CanonicalRaceResult(
        **base,
        driver_id="VER",
        classified_position="R",
        status="Retired",
    )

    assert result.finishing_position is None
    assert result.classified_position == "R"


def test_pit_lane_duration(base):
    stop = CanonicalPitStop(
        **base,
        driver_id="VER",
        stop_number=1,
        pit_in_lap=15,
        pit_out_lap=16,
        pit_in_seconds=1500,
        pit_out_seconds=1524.5,
    )

    assert stop.pit_lane_elapsed_seconds == 24.5


def test_incomplete_pit_stop(base):
    stop = CanonicalPitStop(
        **base,
        driver_id="VER",
        stop_number=1,
        pit_in_lap=15,
        pit_in_seconds=1500,
    )

    assert stop.pit_lane_elapsed_seconds is None


@pytest.mark.parametrize(
    "fields",
    [
        {"pit_out_lap": 14},
        {"pit_out_seconds": 1499},
        {"pit_out_seconds": 1500},
    ],
)
def test_invalid_pit_stop(base, fields):
    with pytest.raises(ValidationError):
        CanonicalPitStop(
            **base,
            driver_id="VER",
            stop_number=1,
            pit_in_lap=15,
            pit_in_seconds=1500,
            **fields,
        )


def test_tyre_stint(base):
    stint = CanonicalTyreStint(
        **base,
        driver_id="VER",
        stint_number=1,
        compound=TyreCompound.MEDIUM,
        first_lap=1,
        last_lap=15,
        initial_tyre_age_laps=1,
        final_tyre_age_laps=15,
    )

    assert stint.lap_count == 15


@pytest.mark.parametrize(
    "fields",
    [
        {"last_lap": 4},
        {
            "last_lap": 15,
            "initial_tyre_age_laps": 10,
            "final_tyre_age_laps": 5,
        },
    ],
)
def test_invalid_tyre_stint(base, fields):
    with pytest.raises(ValidationError):
        CanonicalTyreStint(
            **base,
            driver_id="VER",
            stint_number=1,
            compound=TyreCompound.MEDIUM,
            first_lap=5,
            **fields,
        )


def test_dataset_coverage(dataset):
    summary = dataset.coverage_summary()

    assert summary["drivers"] == 1
    assert summary["laps"] == 1
    assert summary["observed_drivers"] == 1
    assert summary["maximum_lap_number"] == 10
    assert summary["missing_lap_times"] == 0


def test_duplicate_laps_rejected(
    metadata,
    lap,
):
    with pytest.raises(
        ValidationError,
        match="Duplicate lap identity",
    ):
        CanonicalRaceDataset(
            metadata=metadata,
            laps=(lap, lap),
        )


def test_duplicate_drivers_rejected(
    metadata,
    driver,
):
    with pytest.raises(
        ValidationError,
        match="Duplicate driver identity",
    ):
        CanonicalRaceDataset(
            metadata=metadata,
            drivers=(driver, driver),
        )


def test_conflicting_driver_number(
    metadata,
    driver,
    lap,
):
    conflicting = lap.model_copy(update={"driver_number": 44})

    with pytest.raises(
        ValidationError,
        match="driver number conflicts",
    ):
        CanonicalRaceDataset(
            metadata=metadata,
            drivers=(driver,),
            laps=(conflicting,),
        )


def test_cross_session_record_rejected(
    metadata,
    lap,
):
    another_session = SessionIdentity(
        race=RaceIdentity(
            season=2023,
            round_number=1,
        )
    )

    foreign_lap = lap.model_copy(update={"session": another_session})

    with pytest.raises(
        ValidationError,
        match="another session",
    ):
        CanonicalRaceDataset(
            metadata=metadata,
            laps=(foreign_lap,),
        )


def test_partial_dataset_preserved(metadata):
    dataset = CanonicalRaceDataset(metadata=metadata)

    assert dataset.lap_count == 0
    assert dataset.driver_count == 0


def test_dataset_json_round_trip(dataset):
    restored = CanonicalRaceDataset.model_validate_json(dataset.model_dump_json())

    assert restored == dataset


def test_empty_multi_race_rejected():
    with pytest.raises(ValidationError):
        CanonicalMultiRaceDataset(races=())


def test_duplicate_sessions_rejected(dataset):
    with pytest.raises(
        ValidationError,
        match="Duplicate session identity",
    ):
        CanonicalMultiRaceDataset(races=(dataset, dataset))


def test_multi_race_coverage(dataset):
    combined = CanonicalMultiRaceDataset(races=(dataset,))

    assert combined.race_count == 1
    assert combined.session_count == 1
    assert combined.seasons == (2024,)
    assert combined.total_laps == 1


def test_cross_season_dataset(
    dataset,
    provenance,
):
    earlier_session = SessionIdentity(
        race=RaceIdentity(
            season=2023,
            round_number=1,
        )
    )

    earlier = CanonicalRaceDataset(
        metadata=CanonicalSessionMetadata(
            session=earlier_session,
            provenance=provenance,
            event_name="Bahrain Grand Prix",
            session_name="Race",
        )
    )

    combined = CanonicalMultiRaceDataset(races=(dataset, earlier))

    assert combined.seasons == (2023, 2024)
    assert combined.race_count == 2

    ordered = combined.chronological_sessions()

    assert ordered == (earlier, dataset)


def test_multi_race_json_round_trip(dataset):
    combined = CanonicalMultiRaceDataset(races=(dataset,))

    restored = CanonicalMultiRaceDataset.model_validate_json(combined.model_dump_json())

    assert restored == combined
