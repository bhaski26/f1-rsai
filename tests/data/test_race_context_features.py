from datetime import UTC, datetime

import pandas as pd
import pytest

from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalRaceLap,
    CanonicalSessionMetadata,
    CanonicalWeatherObservation,
    RaceIdentity,
    RaceSourceProvenance,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
    CanonicalRaceDataset,
)
from f1_rsai.data.race_context_contract import (
    RACE_CONTEXT_FEATURE_NAMES,
    RaceContextFeatureDataset,
    RaceContextTrainingDataset,
)
from f1_rsai.data.race_context_features import (
    RaceContextFeatureBuilder,
    RaceContextFeatureConfig,
    RaceContextFeatureError,
)
from f1_rsai.data.race_context_matrix import (
    build_inference_matrix,
    build_training_matrix,
)

TIMESTAMP = datetime(2026, 12, 22, 12, tzinfo=UTC)


def make_race(
    season=2024,
    round_number=4,
):
    session = SessionIdentity(
        race=RaceIdentity(
            season=season,
            round_number=round_number,
        )
    )

    def provenance(record_id):
        return RaceSourceProvenance(
            source="fastf1",
            source_record_id=(f"{session.session_key}:{record_id}"),
            retrieved_at=TIMESTAMP,
            provider_version="3.10.0",
            snapshot_manifest_sha256="a" * 64,
        )

    metadata = CanonicalSessionMetadata(
        session=session,
        provenance=provenance("metadata"),
        event_name="Test Grand Prix",
        session_name="Race",
        scheduled_laps=10,
    )

    drivers = tuple(
        CanonicalDriverEntry(
            session=session,
            provenance=provenance(f"driver:{number}"),
            driver_id=f"driver_{number}",
            driver_number=number,
        )
        for number in (1, 2)
    )

    laps = []

    for driver in drivers:
        elapsed = 0.0

        for number in range(1, 8):
            lap_time = 89.0 + number + driver.driver_number

            start = elapsed
            elapsed += lap_time

            laps.append(
                CanonicalRaceLap(
                    session=session,
                    provenance=provenance(f"lap:{driver.driver_number}:{number}"),
                    driver_id=driver.driver_id,
                    driver_number=driver.driver_number,
                    lap_number=number,
                    lap_start_seconds=start,
                    lap_end_seconds=elapsed,
                    lap_time_seconds=lap_time,
                    position=driver.driver_number,
                    stint_number=1,
                    compound=TyreCompound.MEDIUM,
                    tyre_age_laps=number,
                    fresh_tyre=True,
                    track_status="1",
                    is_accurate=True,
                    is_deleted=False,
                )
            )

    weather = tuple(
        CanonicalWeatherObservation(
            session=session,
            provenance=provenance(f"weather:{number}"),
            observation_seconds=timestamp,
            air_temperature_celsius=temperature,
            track_temperature_celsius=35.0,
            humidity_percent=50.0,
            pressure_hpa=1010.0,
            rainfall=False,
            wind_direction_degrees=90,
            wind_speed_mps=2.0,
        )
        for number, (timestamp, temperature) in enumerate(
            (
                (0, 20.0),
                (100, 21.0),
                (200, 22.0),
                (400, 23.0),
                (600, 24.0),
            )
        )
    )

    return CanonicalRaceDataset(
        metadata=metadata,
        drivers=drivers,
        laps=tuple(laps),
        weather=weather,
    )


@pytest.fixture
def race():
    return make_race()


@pytest.fixture
def builder():
    return RaceContextFeatureBuilder()


def get_row(
    dataset,
    driver_id="driver_1",
    lap_number=1,
):
    return next(
        row
        for row in dataset.rows
        if row.driver_id == driver_id and row.feature_lap_number == lap_number
    )


def modify_lap(
    race,
    driver_id,
    lap_number,
    **changes,
):
    laps = tuple(
        (
            lap.model_copy(update=changes)
            if (lap.driver_id == driver_id and lap.lap_number == lap_number)
            else lap
        )
        for lap in race.laps
    )

    return race.model_copy(update={"laps": laps})


def test_feature_inventory(
    race,
    builder,
):
    dataset = builder.build_features(race)

    assert dataset.row_count == 14

    row = dataset.rows[0]

    assert tuple(row.features.as_numeric_features()) == RACE_CONTEXT_FEATURE_NAMES

    assert len(RACE_CONTEXT_FEATURE_NAMES) == 45


def test_training_inventory(
    race,
    builder,
):
    dataset = builder.build_training(race)

    assert dataset.row_count == 12

    for row in dataset.rows:
        assert row.feature_row.target_lap_number == row.feature_row.feature_lap_number + 1


def test_first_lap_history(
    race,
    builder,
):
    row = get_row(builder.build_features(race))

    features = row.features

    assert features.current_lap_time_seconds == 91
    assert features.previous_lap_time_seconds is None
    assert features.rolling_mean_3 is None
    assert features.rolling_mean_5 is None
    assert features.personal_best_so_far == 91
    assert features.consecutive_history_laps == 1


def test_three_lap_history(
    race,
    builder,
):
    row = get_row(
        builder.build_features(race),
        lap_number=3,
    )

    assert row.features.rolling_mean_3 == 92
    assert row.features.rolling_mean_5 is None


def test_five_lap_history(
    race,
    builder,
):
    row = get_row(
        builder.build_features(race),
        lap_number=5,
    )

    features = row.features

    assert features.rolling_mean_5 == 93
    assert features.rolling_median_5 == 93
    assert features.rolling_std_5 == pytest.approx(2**0.5)

    assert features.previous_lap_time_seconds == 94
    assert features.lap_time_delta_seconds == 1
    assert features.personal_best_so_far == 91
    assert features.delta_to_person_best == 4


def test_driver_isolation(
    race,
    builder,
):
    dataset = builder.build_features(race)

    first = get_row(dataset, "driver_1", 1)
    second = get_row(dataset, "driver_2", 1)

    assert first.features.personal_best_so_far == 91
    assert second.features.personal_best_so_far == 92

    assert second.features.previous_lap_time_seconds is None


def test_tyre_features(
    race,
    builder,
):
    row = get_row(
        builder.build_features(race),
        lap_number=3,
    )

    features = row.features
    numeric = features.as_numeric_features()

    assert features.tyre_age_laps == 3
    assert features.observed_stint_laps == 3
    assert features.stint_number == 1

    assert numeric["compound_medium"] == 1
    assert numeric["compound_soft"] == 0
    assert numeric["compound_hard"] == 0


def test_stint_reset(
    race,
    builder,
):
    modified = modify_lap(
        race,
        "driver_1",
        4,
        stint_number=2,
        tyre_age_laps=1,
        compound=TyreCompound.HARD,
    )

    row = get_row(
        builder.build_features(modified),
        lap_number=4,
    )

    assert row.features.observed_stint_laps == 1
    assert row.features.tyre_age_laps == 1
    assert row.features.compound is TyreCompound.HARD


def test_weather_backward_alignment(
    race,
    builder,
):
    dataset = builder.build_features(race)

    first = get_row(dataset, lap_number=1)
    second = get_row(dataset, lap_number=2)

    assert first.features.air_temperature_celsius == 20
    assert second.features.air_temperature_celsius == 21

    assert first.features.weather_age_seconds == 91
    assert second.features.weather_age_seconds == 83


def test_weather_direction(
    race,
    builder,
):
    row = get_row(builder.build_features(race))

    assert row.features.wind_direction_sin == pytest.approx(1)
    assert row.features.wind_direction_cos == pytest.approx(
        0,
        abs=1e-12,
    )


def test_stale_weather(
    race,
):
    builder = RaceContextFeatureBuilder(RaceContextFeatureConfig(maximum_weather_age_seconds=30))

    row = get_row(builder.build_features(race))

    assert row.features.air_temperature_celsius is None
    assert row.features.weather_age_seconds is None


def test_future_weather_not_used(
    race,
    builder,
):
    modified = race.model_copy(
        update={
            "weather": tuple(
                observation for observation in race.weather if observation.observation_seconds > 100
            )
        }
    )

    row = get_row(builder.build_features(modified))

    assert row.features.air_temperature_celsius is None


def test_weather_exact_boundary(
    race,
    builder,
):
    observation = race.weather[0].model_copy(
        update={
            "observation_seconds": 91.0,
            "air_temperature_celsius": 30.0,
        }
    )

    modified = race.model_copy(update={"weather": (observation,)})

    row = get_row(builder.build_features(modified))

    assert row.features.air_temperature_celsius == 30
    assert row.features.weather_age_seconds == 0


@pytest.mark.parametrize(
    ("status", "feature"),
    [
        ("1", "track_status_green"),
        ("2", "track_status_yellow"),
        ("4", "track_status_safety_car"),
        ("5", "track_status_red"),
        ("6", "track_status_virtual_safety_car"),
        ("7", "track_status_virtual_safety_car"),
        (None, "track_status_unknown"),
        ("9", "track_status_unknown"),
    ],
)
def test_track_status(
    race,
    builder,
    status,
    feature,
):
    modified = modify_lap(
        race,
        "driver_1",
        1,
        track_status=status,
    )

    row = get_row(builder.build_features(modified))

    assert getattr(row.features, feature)


def test_combined_track_status(
    race,
    builder,
):
    modified = modify_lap(
        race,
        "driver_1",
        1,
        track_status="124",
    )

    row = get_row(builder.build_features(modified))

    assert row.features.track_status_yellow
    assert row.features.track_status_safety_car
    assert not row.features.track_status_green


def test_race_progress(
    race,
    builder,
):
    row = get_row(
        builder.build_features(race),
        lap_number=5,
    )

    assert row.features.scheduled_race_progress == 0.5


def test_unknown_scheduled_distance(
    race,
    builder,
):
    modified = race.model_copy(
        update={"metadata": race.metadata.model_copy(update={"scheduled_laps": None})}
    )

    row = get_row(builder.build_features(modified))

    assert row.features.scheduled_race_progress is None


def test_missing_lap_resets_history(
    race,
    builder,
):
    modified = modify_lap(
        race,
        "driver_1",
        3,
        lap_time_seconds=None,
    )

    row = get_row(
        builder.build_features(modified),
        lap_number=4,
    )

    assert row.features.consecutive_history_laps == 1
    assert row.features.previous_lap_time_seconds is None
    assert row.features.personal_best_so_far == 91


def test_gap_resets_history(
    race,
    builder,
):
    modified = race.model_copy(
        update={
            "laps": tuple(
                lap
                for lap in race.laps
                if not (lap.driver_id == "driver_1" and lap.lap_number == 3)
            )
        }
    )

    row = get_row(
        builder.build_features(modified),
        lap_number=4,
    )

    assert row.features.consecutive_history_laps == 1
    assert row.features.previous_lap_time_seconds is None


def test_deleted_lap_excluded(
    race,
    builder,
):
    modified = modify_lap(
        race,
        "driver_1",
        3,
        is_deleted=True,
    )

    dataset = builder.build_features(modified)

    assert not any(
        row.driver_id == "driver_1" and row.feature_lap_number == 3 for row in dataset.rows
    )


def test_pit_entry_history(
    race,
    builder,
):
    modified = modify_lap(
        race,
        "driver_1",
        3,
        pit_in_seconds=270.0,
    )

    row = get_row(
        builder.build_features(modified),
        lap_number=4,
    )

    assert row.features.observed_pit_entries == 1
    assert row.features.laps_since_pit_entry == 1
    assert row.features.previous_pit_lap is True


def test_future_pit_entry_not_counted(
    race,
    builder,
):
    modified = modify_lap(
        race,
        "driver_1",
        6,
        pit_in_seconds=550.0,
    )

    row = get_row(
        builder.build_features(modified),
        lap_number=4,
    )

    assert row.features.observed_pit_entries == 0


def test_terminal_inference_rows_retained(
    race,
    builder,
):
    features = builder.build_features(race)
    training = builder.build_training(race)

    assert any(row.feature_lap_number == 7 for row in features.rows)

    assert all(row.feature_row.feature_lap_number < 7 for row in training.rows)


def test_target_lap_exclusion(
    race,
    builder,
):
    modified = modify_lap(
        race,
        "driver_1",
        3,
        is_accurate=False,
    )

    dataset = builder.build_training(modified)

    assert not any(
        row.feature_row.driver_id == "driver_1" and row.feature_row.target_lap_number == 3
        for row in dataset.rows
    )


def test_future_lap_time_cannot_change_features(
    race,
    builder,
):
    original = get_row(
        builder.build_features(race),
        lap_number=4,
    )

    modified = modify_lap(
        race,
        "driver_1",
        5,
        lap_time_seconds=500.0,
    )

    changed = get_row(
        builder.build_features(modified),
        lap_number=4,
    )

    assert original == changed


def test_future_tyre_information_cannot_leak(
    race,
    builder,
):
    original = get_row(
        builder.build_features(race),
        lap_number=4,
    )

    modified = modify_lap(
        race,
        "driver_1",
        5,
        compound=TyreCompound.SOFT,
        tyre_age_laps=100,
        stint_number=10,
    )

    changed = get_row(
        builder.build_features(modified),
        lap_number=4,
    )

    assert original == changed


def test_prefix_invariance(
    race,
    builder,
):
    complete = builder.build_features(race)

    for cutoff in range(1, 8):
        prefix = race.model_copy(
            update={"laps": tuple(lap for lap in race.laps if lap.lap_number <= cutoff)}
        )

        truncated = builder.build_features(prefix)

        expected = tuple(row for row in complete.rows if row.feature_lap_number <= cutoff)

        assert truncated.rows == expected


def test_race_isolation(
    builder,
):
    first = make_race(2023, 1)
    second = make_race(2024, 4)

    combined = CanonicalMultiRaceDataset(races=(second, first))

    dataset = builder.build_multi_race_features(combined)

    assert dataset.row_count == 28

    for row in dataset.rows:
        if row.feature_lap_number == 1:
            assert row.features.consecutive_history_laps == 1
            assert row.features.previous_lap_time_seconds is None


def test_multi_race_training(
    builder,
):
    combined = CanonicalMultiRaceDataset(
        races=(
            make_race(2023, 1),
            make_race(2024, 4),
        )
    )

    dataset = builder.build_multi_race_training(combined)

    assert dataset.row_count == 24

    assert {row.feature_row.session.race.season for row in dataset.rows} == {2023, 2024}


def test_deterministic_construction(
    race,
    builder,
):
    assert builder.build_features(race) == builder.build_features(race)


def test_feature_serialization(
    race,
    builder,
):
    dataset = builder.build_features(race)

    restored = RaceContextFeatureDataset.model_validate_json(dataset.model_dump_json())

    assert restored == dataset


def test_training_serialization(
    race,
    builder,
):
    dataset = builder.build_training(race)

    restored = RaceContextTrainingDataset.model_validate_json(dataset.model_dump_json())

    assert restored == dataset


def test_inference_matrix(
    race,
    builder,
):
    dataset = builder.build_features(race)

    matrix = build_inference_matrix(dataset)

    assert matrix.features.shape == (14, 45)
    assert len(matrix.identities) == 14

    assert tuple(matrix.features.columns) == RACE_CONTEXT_FEATURE_NAMES


def test_training_matrix(
    race,
    builder,
):
    dataset = builder.build_training(race)

    matrix = build_training_matrix(dataset)

    assert matrix.features.shape == (12, 45)
    assert len(matrix.target) == 12
    assert len(matrix.identities) == 12

    assert matrix.target.iloc[0] == 92

    assert "target_lap_time_seconds" not in matrix.features.columns

    assert "target_lap_number" not in matrix.features.columns

    assert "driver_id" not in matrix.features.columns


def test_missing_predictors_preserved(
    race,
    builder,
):
    matrix = build_inference_matrix(builder.build_features(race))

    assert pd.isna(matrix.features.iloc[0]["rolling_mean_5"])


def test_invalid_dataset_rejected(
    race,
    builder,
):
    modified = race.model_copy(update={"laps": ()})

    with pytest.raises(
        RaceContextFeatureError,
        match="EMPTY_LAPS",
    ):
        builder.build_features(modified)


@pytest.mark.parametrize(
    "value",
    [
        -1,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_weather_age(value):
    with pytest.raises(ValueError):
        RaceContextFeatureConfig(maximum_weather_age_seconds=value)
