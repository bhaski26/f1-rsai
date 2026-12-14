from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from statistics import mean, median, pstdev
from typing import Any

import pytest
from pydantic import ValidationError

from f1_rsai.data.canonical import QualityFlag
from f1_rsai.features.schemas import (
    RACE_PACE_FEATURE_SCHEMA_VERSION,
    RACE_PACE_NUMERIC_FEATURE_COLUMNS,
    NextLapTarget,
    RacePaceFeatureRecord,
    RacePaceTrainingRecord,
)


def _make_features(
    **overrides: Any,
) -> RacePaceFeatureRecord:
    """Create a valid first-lap feature record."""

    values: dict[str, Any] = {
        "season": 2024,
        "round": 4,
        "driver_id": "max_verstappen",
        "lap_number": 1,
        "current_lap_time_seconds": 98.0,
        "personal_best_so_far": 98.0,
        "delta_to_personal_best": 0.0,
        "current_position": 3,
        "consecutive_history_laps": 1,
        "source": "jolpica",
        "source_record_id": "2024:4:max_verstappen:1",
        "retrieved_at": datetime(2024, 4, 7, 12, 0, tzinfo=UTC),
        "quality_flag": QualityFlag.VALID,
    }

    values.update(overrides)

    return RacePaceFeatureRecord.model_validate(values)


def _make_five_lap_features(
    **overrides: Any,
) -> RacePaceFeatureRecord:
    """Create a valid feature record with five usable laps."""

    times = [98.2, 97.8, 97.4, 97.2, 96.8]

    values: dict[str, Any] = {
        "lap_number": 5,
        "current_lap_time_seconds": times[-1],
        "previous_lap_time_seconds": times[-2],
        "lap_time_delta_seconds": times[-1] - times[-2],
        "rolling_mean_3": mean(times[-3:]),
        "rolling_mean_5": mean(times),
        "rolling_median_5": median(times),
        "rolling_std_5": pstdev(times),
        "personal_best_so_far": min(times),
        "delta_to_personal_best": 0.0,
        "current_position": 3,
        "previous_position": 4,
        "positions_gained": 1,
        "consecutive_history_laps": 5,
        "source_record_id": "2024:4:max_verstappen:5",
    }

    values.update(overrides)

    return _make_features(**values)


def _make_target(
    **overrides: Any,
) -> NextLapTarget:
    """Create a valid next-lap target."""

    values: dict[str, Any] = {
        "season": 2024,
        "round": 4,
        "driver_id": "max_verstappen",
        "target_lap_number": 2,
        "target_lap_time_seconds": 97.5,
        "source": "jolpica",
        "source_record_id": "2024:4:max_verstappen:2",
        "retrieved_at": datetime(2024, 4, 7, 12, 0, tzinfo=UTC),
        "quality_flag": QualityFlag.VALID,
    }

    values.update(overrides)

    return NextLapTarget.model_validate(values)


def test_first_lap_feature_record() -> None:
    record = _make_features()

    assert record.feature_schema_version == (RACE_PACE_FEATURE_SCHEMA_VERSION)

    assert record.lap_number == 1
    assert record.current_lap_time_seconds == 98.0
    assert record.personal_best_so_far == 98.0
    assert record.delta_to_personal_best == 0.0
    assert record.consecutive_history_laps == 1

    assert record.previous_lap_time_seconds is None
    assert record.lap_time_delta_seconds is None
    assert record.rolling_mean_3 is None
    assert record.rolling_mean_5 is None
    assert record.rolling_median_5 is None
    assert record.rolling_std_5 is None
    assert record.previous_position is None
    assert record.positions_gained is None


def test_second_lap_feature_record() -> None:
    record = _make_features(
        lap_number=2,
        current_lap_time_seconds=97.0,
        previous_lap_time_seconds=98.0,
        lap_time_delta_seconds=-1.0,
        personal_best_so_far=97.0,
        consecutive_history_laps=2,
        previous_position=4,
        positions_gained=1,
    )

    assert record.previous_lap_time_seconds == 98.0
    assert record.lap_time_delta_seconds == -1.0
    assert record.rolling_mean_3 is None
    assert record.rolling_mean_5 is None
    assert record.positions_gained == 1


def test_third_lap_feature_record() -> None:
    record = _make_features(
        lap_number=3,
        current_lap_time_seconds=96.0,
        previous_lap_time_seconds=97.0,
        lap_time_delta_seconds=-1.0,
        rolling_mean_3=97.0,
        personal_best_so_far=96.0,
        consecutive_history_laps=3,
    )

    assert record.rolling_mean_3 == 97.0
    assert record.rolling_mean_5 is None
    assert record.rolling_median_5 is None
    assert record.rolling_std_5 is None


def test_complete_five_lap_feature_record() -> None:
    record = _make_five_lap_features()

    assert record.current_lap_time_seconds == 96.8
    assert record.previous_lap_time_seconds == 97.2
    assert record.lap_time_delta_seconds == pytest.approx(-0.4)

    assert record.rolling_mean_3 == pytest.approx(97.13333333333333)

    assert record.rolling_mean_5 == pytest.approx(97.48)
    assert record.rolling_median_5 == pytest.approx(97.4)

    assert record.rolling_std_5 == pytest.approx(0.4833218389437836)

    assert record.personal_best_so_far == 96.8
    assert record.delta_to_personal_best == 0.0
    assert record.positions_gained == 1


def test_history_can_restart_after_gap() -> None:
    record = _make_features(
        lap_number=10,
        current_lap_time_seconds=98.0,
        personal_best_so_far=95.0,
        delta_to_personal_best=3.0,
        consecutive_history_laps=1,
    )

    assert record.previous_lap_time_seconds is None
    assert record.rolling_mean_3 is None
    assert record.personal_best_so_far == 95.0


@pytest.mark.parametrize(
    "invalid_time",
    [0.0, -1.0, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_current_lap_time(
    invalid_time: float,
) -> None:
    with pytest.raises(ValidationError):
        _make_features(current_lap_time_seconds=invalid_time)


@pytest.mark.parametrize(
    "invalid_time",
    [0.0, -1.0, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_target_lap_time(
    invalid_time: float,
) -> None:
    with pytest.raises(ValidationError):
        _make_target(target_lap_time_seconds=invalid_time)


@pytest.mark.parametrize(
    "invalid_time",
    [0.0, -1.0, float("inf"), float("nan")],
)
def test_invalid_previous_lap_time(
    invalid_time: float,
) -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(previous_lap_time_seconds=invalid_time)


@pytest.mark.parametrize(
    "field",
    [
        "rolling_mean_3",
        "rolling_mean_5",
        "rolling_median_5",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [0.0, -1.0, float("inf"), float("nan")],
)
def test_invalid_rolling_statistics(
    field: str,
    invalid_value: float,
) -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(**{field: invalid_value})


@pytest.mark.parametrize(
    "invalid_value",
    [-1.0, float("inf"), float("nan")],
)
def test_invalid_rolling_standard_deviation(
    invalid_value: float,
) -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(rolling_std_5=invalid_value)


def test_zero_rolling_standard_deviation() -> None:
    record = _make_five_lap_features(
        current_lap_time_seconds=97.0,
        previous_lap_time_seconds=97.0,
        lap_time_delta_seconds=0.0,
        rolling_mean_3=97.0,
        rolling_mean_5=97.0,
        rolling_median_5=97.0,
        rolling_std_5=0.0,
        personal_best_so_far=97.0,
    )

    assert record.rolling_std_5 == 0.0


def test_history_cannot_exceed_lap_number() -> None:
    with pytest.raises(ValidationError):
        _make_features(consecutive_history_laps=2)


def test_history_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        _make_features(consecutive_history_laps=0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("previous_lap_time_seconds", 99.0),
        ("lap_time_delta_seconds", -1.0),
        ("previous_position", 4),
        ("positions_gained", 1),
    ],
)
def test_previous_features_require_history(
    field: str,
    value: float,
) -> None:
    with pytest.raises(ValidationError):
        _make_features(**{field: value})


def test_previous_lap_time_required() -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(previous_lap_time_seconds=None)


def test_three_lap_mean_requires_history() -> None:
    with pytest.raises(ValidationError):
        _make_features(rolling_mean_3=98.0)


def test_three_lap_mean_required() -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(rolling_mean_3=None)


@pytest.mark.parametrize(
    "field",
    [
        "rolling_mean_5",
        "rolling_median_5",
        "rolling_std_5",
    ],
)
def test_five_lap_statistics_require_history(
    field: str,
) -> None:
    with pytest.raises(ValidationError):
        _make_features(**{field: 98.0})


@pytest.mark.parametrize(
    "field",
    [
        "rolling_mean_5",
        "rolling_median_5",
        "rolling_std_5",
    ],
)
def test_five_lap_statistics_required(
    field: str,
) -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(**{field: None})


def test_incorrect_lap_time_delta() -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(lap_time_delta_seconds=1.0)


def test_missing_lap_time_delta() -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(lap_time_delta_seconds=None)


def test_positive_lap_time_delta() -> None:
    record = _make_features(
        lap_number=2,
        current_lap_time_seconds=99.0,
        previous_lap_time_seconds=98.0,
        lap_time_delta_seconds=1.0,
        personal_best_so_far=98.0,
        delta_to_personal_best=1.0,
        consecutive_history_laps=2,
    )

    assert record.lap_time_delta_seconds == 1.0


def test_personal_best_cannot_exceed_current_time() -> None:
    with pytest.raises(ValidationError):
        _make_features(personal_best_so_far=99.0)


def test_personal_best_cannot_exceed_previous_time() -> None:
    with pytest.raises(ValidationError):
        _make_features(
            lap_number=2,
            current_lap_time_seconds=99.0,
            previous_lap_time_seconds=97.0,
            lap_time_delta_seconds=2.0,
            personal_best_so_far=98.0,
            delta_to_personal_best=1.0,
            consecutive_history_laps=2,
        )


def test_first_lap_personal_best_must_match() -> None:
    with pytest.raises(ValidationError):
        _make_features(
            personal_best_so_far=95.0,
            delta_to_personal_best=3.0,
        )


@pytest.mark.parametrize(
    "field",
    [
        "rolling_mean_3",
        "rolling_mean_5",
        "rolling_median_5",
    ],
)
def test_personal_best_cannot_exceed_rolling_statistics(
    field: str,
) -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(**{field: 95.0})


def test_incorrect_delta_to_personal_best() -> None:
    with pytest.raises(ValidationError):
        _make_features(delta_to_personal_best=2.0)


def test_missing_positions_are_supported() -> None:
    record = _make_five_lap_features(
        current_position=None,
        previous_position=None,
        positions_gained=None,
    )

    assert record.current_position is None
    assert record.previous_position is None
    assert record.positions_gained is None


def test_missing_current_position() -> None:
    record = _make_five_lap_features(
        current_position=None,
        positions_gained=None,
    )

    assert record.previous_position == 4
    assert record.positions_gained is None


def test_missing_previous_position() -> None:
    record = _make_five_lap_features(
        previous_position=None,
        positions_gained=None,
    )

    assert record.current_position == 3
    assert record.positions_gained is None


def test_incorrect_positions_gained() -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(positions_gained=-1)


def test_positions_gained_requires_both_positions() -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(current_position=None)


def test_positions_gained_required_when_positions_exist() -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(positions_gained=None)


def test_positions_lost() -> None:
    record = _make_five_lap_features(
        current_position=5,
        previous_position=3,
        positions_gained=-2,
    )

    assert record.positions_gained == -2


def test_unchanged_position() -> None:
    record = _make_five_lap_features(
        current_position=3,
        previous_position=3,
        positions_gained=0,
    )

    assert record.positions_gained == 0


@pytest.mark.parametrize(
    "field",
    ["current_position", "previous_position"],
)
def test_invalid_position(field: str) -> None:
    with pytest.raises(ValidationError):
        _make_five_lap_features(**{field: 0})


def test_feature_timestamp_requires_timezone() -> None:
    with pytest.raises(ValidationError):
        _make_features(retrieved_at=datetime(2024, 4, 7, 12, 0))  # noqa: DTZ001


def test_target_timestamp_requires_timezone() -> None:
    with pytest.raises(ValidationError):
        _make_target(retrieved_at=datetime(2024, 4, 7, 12, 0))  # noqa: DTZ001


def test_feature_timestamp_normalized_to_utc() -> None:
    timestamp = datetime(
        2024,
        4,
        7,
        17,
        30,
        tzinfo=timezone(timedelta(hours=5, minutes=30)),
    )

    record = _make_features(retrieved_at=timestamp)

    assert record.retrieved_at == datetime(2024, 4, 7, 12, 0, tzinfo=UTC)

    assert record.retrieved_at.tzinfo is UTC


def test_target_timestamp_normalized_to_utc() -> None:
    timestamp = datetime(
        2024,
        4,
        7,
        17,
        30,
        tzinfo=timezone(timedelta(hours=5, minutes=30)),
    )

    target = _make_target(retrieved_at=timestamp)

    assert target.retrieved_at == datetime(2024, 4, 7, 12, 0, tzinfo=UTC)

    assert target.retrieved_at.tzinfo is UTC


def test_valid_next_lap_target() -> None:
    target = _make_target()

    assert target.target_lap_number == 2
    assert target.target_lap_time_seconds == 97.5
    assert target.quality_flag == QualityFlag.VALID


def test_valid_training_record() -> None:
    features = _make_features()
    target = _make_target()

    record = RacePaceTrainingRecord(
        features=features,
        target=target,
    )

    assert record.features == features
    assert record.target == target


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("season", 2025),
        ("round", 5),
        ("driver_id", "leclerc"),
    ],
)
def test_training_identity_mismatch(
    field: str,
    value: int | str,
) -> None:
    with pytest.raises(ValidationError):
        RacePaceTrainingRecord(
            features=_make_features(),
            target=_make_target(**{field: value}),
        )


@pytest.mark.parametrize(
    "target_lap_number",
    [1, 3, 10],
)
def test_target_must_be_next_lap(
    target_lap_number: int,
) -> None:
    with pytest.raises(ValidationError):
        RacePaceTrainingRecord(
            features=_make_features(),
            target=_make_target(target_lap_number=target_lap_number),
        )


def test_feature_schema_rejects_target_fields() -> None:
    with pytest.raises(ValidationError):
        _make_features(target_lap_time_seconds=97.5)


def test_target_schema_rejects_feature_fields() -> None:
    with pytest.raises(ValidationError):
        _make_target(rolling_mean_3=97.0)


def test_feature_record_is_frozen() -> None:
    record = _make_features()

    with pytest.raises(ValidationError):
        record.current_lap_time_seconds = 99.0


def test_target_record_is_frozen() -> None:
    target = _make_target()

    with pytest.raises(ValidationError):
        target.target_lap_time_seconds = 99.0


def test_training_record_is_frozen() -> None:
    record = RacePaceTrainingRecord(
        features=_make_features(),
        target=_make_target(),
    )

    with pytest.raises(ValidationError):
        record.target = _make_target(target_lap_time_seconds=99.0)


def test_feature_json_round_trip() -> None:
    record = _make_five_lap_features()

    restored = RacePaceFeatureRecord.model_validate_json(record.model_dump_json())

    assert restored == record


def test_target_json_round_trip() -> None:
    target = _make_target()

    restored = NextLapTarget.model_validate_json(target.model_dump_json())

    assert restored == target


def test_training_json_round_trip() -> None:
    record = RacePaceTrainingRecord(
        features=_make_features(),
        target=_make_target(),
    )

    restored = RacePaceTrainingRecord.model_validate_json(record.model_dump_json())

    assert restored == record


def test_feature_schema_field_count() -> None:
    assert len(RacePaceFeatureRecord.model_fields) == 22


def test_feature_target_structural_separation() -> None:
    fields = RacePaceFeatureRecord.model_fields

    assert "target_lap_number" not in fields
    assert "target_lap_time_seconds" not in fields


def test_numeric_feature_columns() -> None:
    columns = RACE_PACE_NUMERIC_FEATURE_COLUMNS

    assert len(columns) == 14
    assert len(set(columns)) == 14

    assert set(columns).issubset(RacePaceFeatureRecord.model_fields)


def test_numeric_columns_exclude_metadata_and_targets() -> None:
    excluded = {
        "season",
        "round",
        "driver_id",
        "source",
        "source_record_id",
        "retrieved_at",
        "quality_flag",
        "feature_schema_version",
        "target_lap_number",
        "target_lap_time_seconds",
    }

    assert excluded.isdisjoint(RACE_PACE_NUMERIC_FEATURE_COLUMNS)


def test_numeric_feature_extraction_preserves_order() -> None:
    record = _make_five_lap_features()

    values = record.model_dump()

    vector = tuple(values[column] for column in RACE_PACE_NUMERIC_FEATURE_COLUMNS)

    assert len(vector) == 14
    assert vector[0] == 5
    assert vector[1] == 96.8
    assert vector[2] == 97.2
    assert vector[-1] == 5
