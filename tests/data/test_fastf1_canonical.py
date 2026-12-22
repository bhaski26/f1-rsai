from datetime import UTC, datetime

import pandas as pd
import pytest
from pydantic import ValidationError

from f1_rsai.data.canonical_race import (
    RaceControlCategory,
    RaceDataQuality,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalRaceDataset,
)
from f1_rsai.data.fastf1_canonical import (
    FastF1CanonicalTransformationError,
    FastF1CanonicalTransformer,
)

RETRIEVED_AT = datetime(2026, 12, 22, 12, tzinfo=UTC)

SESSION_DATE = datetime(2024, 4, 7, 5, tzinfo=UTC)


@pytest.fixture
def transformer():
    return FastF1CanonicalTransformer(
        season=2024,
        round_number=4,
        retrieved_at=RETRIEVED_AT,
        provider_version="3.10.0",
        manifest_sha256="a" * 64,
    )


@pytest.fixture
def tables():
    laps = pd.DataFrame(
        [
            {
                "DriverNumber": "1",
                "Driver": "VER",
                "LapNumber": 1,
                "LapTime": pd.Timedelta(seconds=95),
                "LapStartTime": pd.Timedelta(seconds=100),
                "Time": pd.Timedelta(seconds=195),
                "Stint": 1,
                "Compound": "MEDIUM",
                "TyreLife": 1,
                "FreshTyre": True,
                "Position": 1,
                "IsAccurate": True,
                "Deleted": False,
            },
            {
                "DriverNumber": "1",
                "Driver": "VER",
                "LapNumber": 2,
                "LapTime": pd.Timedelta(seconds=100),
                "LapStartTime": pd.Timedelta(seconds=195),
                "Time": pd.Timedelta(seconds=295),
                "Stint": 1,
                "Compound": "MEDIUM",
                "TyreLife": 2,
                "PitInTime": pd.Timedelta(seconds=290),
                "Position": 1,
                "IsAccurate": False,
            },
            {
                "DriverNumber": "1",
                "Driver": "VER",
                "LapNumber": 3,
                "LapTime": pd.Timedelta(seconds=115),
                "LapStartTime": pd.Timedelta(seconds=295),
                "Time": pd.Timedelta(seconds=410),
                "Stint": 2,
                "Compound": "HARD",
                "TyreLife": 1,
                "FreshTyre": True,
                "PitOutTime": pd.Timedelta(seconds=315),
                "Position": 2,
                "IsAccurate": False,
            },
        ]
    )

    weather = pd.DataFrame(
        [
            {
                "Time": pd.Timedelta(seconds=60),
                "AirTemp": 22.5,
                "TrackTemp": 38.0,
                "Humidity": 50.0,
                "Pressure": 1010.0,
                "Rainfall": False,
                "WindDirection": 180,
                "WindSpeed": 2.0,
            }
        ]
    )

    race_control = pd.DataFrame(
        [
            {
                "Time": pd.Timestamp(SESSION_DATE),
                "Category": "Flag",
                "Message": "GREEN FLAG",
                "Flag": "GREEN",
            },
            {
                "Time": pd.Timestamp(SESSION_DATE) + pd.Timedelta(minutes=10),
                "Category": "SafetyCar",
                "Message": "SAFETY CAR DEPLOYED",
            },
        ]
    )

    results = pd.DataFrame(
        [
            {
                "DriverNumber": "1",
                "DriverId": "max_verstappen",
                "Abbreviation": "VER",
                "FirstName": "Max",
                "LastName": "Verstappen",
                "TeamId": "red_bull",
                "TeamName": "Red Bull Racing",
                "Position": 1,
                "ClassifiedPosition": "1",
                "GridPosition": 1,
                "Laps": 53,
                "Points": 25.0,
                "Time": pd.Timedelta(seconds=5400),
                "Status": "Finished",
            }
        ]
    )

    return {
        "event_name": "Japanese Grand Prix",
        "session_name": "Race",
        "session_date": SESSION_DATE,
        "laps": laps,
        "weather": weather,
        "race_control_messages": race_control,
        "results": results,
    }


def test_complete_transformation(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    assert dataset.session.session_key == "2024_4_race"
    assert dataset.driver_count == 1
    assert dataset.lap_count == 3
    assert len(dataset.weather) == 1
    assert len(dataset.race_control_events) == 2
    assert len(dataset.results) == 1
    assert len(dataset.tyre_stints) == 2
    assert len(dataset.pit_stops) == 1


def test_driver_identity_consistency(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    assert dataset.drivers[0].driver_id == "max_verstappen"

    assert {lap.driver_id for lap in dataset.laps} == {"max_verstappen"}

    assert dataset.results[0].driver_id == "max_verstappen"


def test_provenance(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    for record in dataset.records:
        provenance = record.provenance

        assert provenance.source == "fastf1"
        assert provenance.retrieved_at == RETRIEVED_AT
        assert provenance.provider_version == "3.10.0"
        assert provenance.snapshot_manifest_sha256 == "a" * 64

    identifiers = [record.provenance.source_record_id for record in dataset.records]

    assert len(identifiers) == len(set(identifiers))


def test_lap_time_conversion(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    assert dataset.laps[0].lap_time_seconds == 95
    assert dataset.laps[0].lap_start_seconds == 100
    assert dataset.laps[0].lap_end_seconds == 195


def test_missing_lap_time(
    transformer,
    tables,
):
    tables["laps"].loc[0, "LapTime"] = pd.NaT

    dataset = transformer.transform(**tables)

    assert dataset.laps[0].lap_time_seconds is None
    assert dataset.laps[0].quality_flag is RaceDataQuality.MISSING


def test_inaccurate_lap_quality(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    assert dataset.laps[1].quality_flag is RaceDataQuality.SUSPECT


def test_deleted_lap_quality(
    transformer,
    tables,
):
    tables["laps"].loc[0, "Deleted"] = True

    dataset = transformer.transform(**tables)

    assert dataset.laps[0].is_deleted is True
    assert dataset.laps[0].quality_flag is RaceDataQuality.SUSPECT


def test_unknown_compound(
    transformer,
    tables,
):
    tables["laps"].loc[0, "Compound"] = "UNRECOGNIZED"

    dataset = transformer.transform(**tables)

    assert dataset.laps[0].compound is TyreCompound.UNKNOWN


def test_weather_conversion(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    observation = dataset.weather[0]

    assert observation.observation_seconds == 60
    assert observation.air_temperature_celsius == 22.5
    assert observation.rainfall is False
    assert observation.wind_speed_mps == 2.0


def test_race_control_categories(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    assert dataset.race_control_events[0].category is RaceControlCategory.FLAG

    assert dataset.race_control_events[1].category is RaceControlCategory.SAFETY_CAR


def test_virtual_safety_car(
    transformer,
    tables,
):
    tables["race_control_messages"].loc[1, "Message"] = "VIRTUAL SAFETY CAR DEPLOYED"

    dataset = transformer.transform(**tables)

    assert dataset.race_control_events[1].category is RaceControlCategory.VIRTUAL_SAFETY_CAR


def test_results_conversion(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    result = dataset.results[0]

    assert result.finishing_position == 1
    assert result.completed_laps == 53
    assert result.race_time_seconds == 5400
    assert result.points == 25


def test_tyre_stint_derivation(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    first, second = dataset.tyre_stints

    assert first.first_lap == 1
    assert first.last_lap == 2
    assert first.compound is TyreCompound.MEDIUM
    assert first.initial_tyre_age_laps == 1
    assert first.final_tyre_age_laps == 2

    assert second.first_lap == 3
    assert second.last_lap == 3
    assert second.compound is TyreCompound.HARD


def test_conflicting_stint_compounds(
    transformer,
    tables,
):
    tables["laps"].loc[1, "Compound"] = "SOFT"

    dataset = transformer.transform(**tables)

    assert dataset.tyre_stints[0].compound is TyreCompound.UNKNOWN

    assert dataset.tyre_stints[0].quality_flag is RaceDataQuality.CONFLICTING


def test_conflicting_tyre_age(
    transformer,
    tables,
):
    tables["laps"].loc[0, "TyreLife"] = 5

    dataset = transformer.transform(**tables)

    stint = dataset.tyre_stints[0]

    assert stint.initial_tyre_age_laps is None
    assert stint.final_tyre_age_laps is None
    assert stint.quality_flag is RaceDataQuality.CONFLICTING


def test_pit_stop_reconstruction(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    stop = dataset.pit_stops[0]

    assert stop.stop_number == 1
    assert stop.pit_in_lap == 2
    assert stop.pit_out_lap == 3
    assert stop.pit_lane_elapsed_seconds == 25
    assert stop.incoming_compound is TyreCompound.MEDIUM
    assert stop.outgoing_compound is TyreCompound.HARD


def test_incomplete_pit_stop(
    transformer,
    tables,
):
    tables["laps"].loc[2, "PitOutTime"] = pd.NaT

    dataset = transformer.transform(**tables)

    stop = dataset.pit_stops[0]

    assert stop.pit_out_seconds is None
    assert stop.pit_lane_elapsed_seconds is None
    assert stop.quality_flag is RaceDataQuality.MISSING


def test_unmatched_pit_exit(
    transformer,
    tables,
):
    tables["laps"].loc[1, "PitInTime"] = pd.NaT

    dataset = transformer.transform(**tables)

    assert dataset.pit_stops == ()


def test_missing_results_driver_fallback(
    transformer,
    tables,
):
    tables["results"] = pd.DataFrame()

    dataset = transformer.transform(**tables)

    assert dataset.driver_count == 1
    assert dataset.drivers[0].driver_id == "VER"
    assert dataset.results == ()

    assert dataset.drivers[0].quality_flag is RaceDataQuality.DERIVED


def test_duplicate_driver_rejected(
    transformer,
    tables,
):
    tables["results"] = pd.concat(
        [
            tables["results"],
            tables["results"],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        FastF1CanonicalTransformationError,
        match="Duplicate driver number",
    ):
        transformer.transform(**tables)


def test_duplicate_lap_rejected(
    transformer,
    tables,
):
    tables["laps"] = pd.concat(
        [
            tables["laps"],
            tables["laps"].iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValidationError,
        match="Duplicate lap identity",
    ):
        transformer.transform(**tables)


def test_missing_driver_number_rejected(
    transformer,
    tables,
):
    tables["laps"].loc[0, "DriverNumber"] = None

    with pytest.raises(
        FastF1CanonicalTransformationError,
        match="Missing driver number",
    ):
        transformer.transform(**tables)


def test_missing_weather_time_rejected(
    transformer,
    tables,
):
    tables["weather"].loc[0, "Time"] = pd.NaT

    with pytest.raises(
        FastF1CanonicalTransformationError,
        match="no timestamp",
    ):
        transformer.transform(**tables)


def test_missing_race_control_message_rejected(
    transformer,
    tables,
):
    tables["race_control_messages"].loc[0, "Message"] = None

    with pytest.raises(
        FastF1CanonicalTransformationError,
        match="no message",
    ):
        transformer.transform(**tables)


def test_missing_optional_tables(
    transformer,
    tables,
):
    tables["weather"] = pd.DataFrame()
    tables["race_control_messages"] = pd.DataFrame()

    dataset = transformer.transform(**tables)

    assert dataset.weather == ()
    assert dataset.race_control_events == ()
    assert dataset.lap_count == 3


def test_laps_sorted_deterministically(
    transformer,
    tables,
):
    tables["laps"] = tables["laps"].iloc[::-1].reset_index(drop=True)

    dataset = transformer.transform(**tables)

    assert [lap.lap_number for lap in dataset.laps] == [1, 2, 3]


def test_source_frames_not_modified(
    transformer,
    tables,
):
    originals = {
        name: value.copy(deep=True)
        for name, value in tables.items()
        if isinstance(value, pd.DataFrame)
    }

    transformer.transform(**tables)

    for name, original in originals.items():
        pd.testing.assert_frame_equal(
            tables[name],
            original,
        )


def test_canonical_serialization(
    transformer,
    tables,
):
    dataset = transformer.transform(**tables)

    restored = CanonicalRaceDataset.model_validate_json(dataset.model_dump_json())

    assert restored == dataset
