from __future__ import annotations

import random
from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.readiness import ModelingReadinessConfig
from f1_rsai.features.schemas import RacePaceFeatureRecord
from f1_rsai.features.temporal import RacePaceFeatureGenerator


def _make_record(
    *,
    lap_number: int = 1,
    lap_time_seconds: float | None = 95.0,
    position: int | None = 1,
    driver_id: str = "max_verstappen",
    season: int = 2024,
    race_round: int = 4,
    quality_flag: QualityFlag = QualityFlag.VALID,
    source: str = "synthetic",
) -> CanonicalLapRecord:
    return CanonicalLapRecord(
        season=season,
        round=race_round,
        driver_id=driver_id,
        lap_number=lap_number,
        lap_time_seconds=lap_time_seconds,
        position=position,
        source=source,
        source_record_id=(f"{season}:{race_round}:{driver_id}:{lap_number}"),
        retrieved_at=datetime(2024, 4, 7, 12, 0, tzinfo=UTC),
        quality_flag=quality_flag,
    )


def test_empty_input() -> None:
    assert RacePaceFeatureGenerator().generate_features([]) == []


def test_single_observation() -> None:
    record = _make_record(lap_time_seconds=100.0, position=5)

    features = RacePaceFeatureGenerator().generate_features([record])

    assert len(features) == 1

    feature = features[0]

    assert feature.lap_number == 1
    assert feature.current_lap_time_seconds == 100.0
    assert feature.current_position == 5
    assert feature.personal_best_so_far == 100.0
    assert feature.delta_to_personal_best == 0.0
    assert feature.consecutive_history_laps == 1

    assert feature.previous_lap_time_seconds is None
    assert feature.lap_time_delta_seconds is None
    assert feature.previous_position is None
    assert feature.positions_gained is None
    assert feature.rolling_mean_3 is None
    assert feature.rolling_mean_5 is None
    assert feature.rolling_median_5 is None
    assert feature.rolling_std_5 is None


def test_consecutive_feature_generation() -> None:
    records = [
        _make_record(
            lap_number=index,
            lap_time_seconds=lap_time,
            position=7 - index,
        )
        for index, lap_time in enumerate(
            [100.0, 98.0, 96.0, 94.0, 92.0, 90.0],
            start=1,
        )
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert len(features) == 6

    feature = features[-1]

    assert feature.lap_number == 6
    assert feature.current_lap_time_seconds == 90.0
    assert feature.previous_lap_time_seconds == 92.0
    assert feature.lap_time_delta_seconds == -2.0

    assert feature.rolling_mean_3 == 92.0
    assert feature.rolling_mean_5 == 94.0
    assert feature.rolling_median_5 == 94.0
    assert feature.rolling_std_5 == pytest.approx(8.0**0.5)

    assert feature.personal_best_so_far == 90.0
    assert feature.delta_to_personal_best == 0.0

    assert feature.current_position == 1
    assert feature.previous_position == 2
    assert feature.positions_gained == 1
    assert feature.consecutive_history_laps == 6


def test_missing_lap_number_resets_history() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=90.0),
        _make_record(lap_number=3, lap_time_seconds=100.0),
        _make_record(lap_number=4, lap_time_seconds=98.0),
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert [feature.lap_number for feature in features] == [1, 3, 4]

    assert features[1].consecutive_history_laps == 1
    assert features[1].previous_lap_time_seconds is None
    assert features[1].personal_best_so_far == 90.0
    assert features[1].delta_to_personal_best == 10.0

    assert features[2].consecutive_history_laps == 2
    assert features[2].previous_lap_time_seconds == 100.0


def test_missing_lap_time_resets_history() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=90.0),
        _make_record(lap_number=2, lap_time_seconds=None),
        _make_record(lap_number=3, lap_time_seconds=95.0),
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert [feature.lap_number for feature in features] == [1, 3]

    assert features[-1].consecutive_history_laps == 1
    assert features[-1].previous_lap_time_seconds is None
    assert features[-1].personal_best_so_far == 90.0
    assert features[-1].delta_to_personal_best == 5.0


@pytest.mark.parametrize(
    "invalid_time",
    [
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_lap_time_resets_history(
    invalid_time: float,
) -> None:
    invalid_record = _make_record(lap_number=2).model_copy(
        update={"lap_time_seconds": invalid_time}
    )

    records = [
        _make_record(lap_number=1, lap_time_seconds=90.0),
        invalid_record,
        _make_record(lap_number=3, lap_time_seconds=95.0),
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert [feature.lap_number for feature in features] == [1, 3]
    assert features[-1].consecutive_history_laps == 1
    assert features[-1].previous_lap_time_seconds is None
    assert features[-1].personal_best_so_far == 90.0


@pytest.mark.parametrize(
    ("duplicate_time", "duplicate_source"),
    [
        (80.0, "synthetic"),
        (85.0, "synthetic"),
        (80.0, "alternative"),
    ],
)
def test_duplicate_observations_are_excluded(
    duplicate_time: float,
    duplicate_source: str,
) -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=95.0),
        _make_record(lap_number=2, lap_time_seconds=80.0),
        _make_record(
            lap_number=2,
            lap_time_seconds=duplicate_time,
            source=duplicate_source,
        ),
        _make_record(lap_number=3, lap_time_seconds=100.0),
    ]

    generator = RacePaceFeatureGenerator()
    features = generator.generate_features(records)

    assert [feature.lap_number for feature in features] == [1, 3]
    assert features[-1].consecutive_history_laps == 1
    assert features[-1].previous_lap_time_seconds is None
    assert features[-1].personal_best_so_far == 95.0
    assert features[-1].delta_to_personal_best == 5.0

    assert features == generator.generate_features(list(reversed(records)))


@pytest.mark.parametrize(
    "quality_flag",
    [
        QualityFlag.MISSING,
        QualityFlag.SUSPECT,
        QualityFlag.CONFLICTING,
        QualityFlag.DERIVED,
        QualityFlag.INTERPOLATED,
        QualityFlag.UNAVAILABLE,
    ],
)
def test_default_quality_policy(
    quality_flag: QualityFlag,
) -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=95.0),
        _make_record(
            lap_number=2,
            lap_time_seconds=80.0,
            quality_flag=quality_flag,
        ),
        _make_record(lap_number=3, lap_time_seconds=100.0),
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert [feature.lap_number for feature in features] == [1, 3]
    assert features[-1].consecutive_history_laps == 1
    assert features[-1].personal_best_so_far == 95.0


def test_custom_quality_policy() -> None:
    config = ModelingReadinessConfig(
        accepted_quality_flags=(
            QualityFlag.VALID,
            QualityFlag.DERIVED,
        )
    )

    records = [
        _make_record(lap_number=1, lap_time_seconds=95.0),
        _make_record(
            lap_number=2,
            lap_time_seconds=90.0,
            quality_flag=QualityFlag.DERIVED,
        ),
        _make_record(lap_number=3, lap_time_seconds=93.0),
    ]

    features = RacePaceFeatureGenerator(config).generate_features(records)

    assert len(features) == 3
    assert features[1].quality_flag == QualityFlag.DERIVED
    assert features[-1].consecutive_history_laps == 3
    assert features[-1].previous_lap_time_seconds == 90.0
    assert features[-1].personal_best_so_far == 90.0
    assert features[-1].delta_to_personal_best == 3.0


def test_missing_position_does_not_reset_history() -> None:
    records = [
        _make_record(lap_number=1, position=5),
        _make_record(lap_number=2, position=None),
        _make_record(lap_number=3, position=3),
        _make_record(lap_number=4, position=2),
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert len(features) == 4

    assert features[1].current_position is None
    assert features[1].previous_position == 5
    assert features[1].positions_gained is None

    assert features[2].previous_position is None
    assert features[2].positions_gained is None
    assert features[2].consecutive_history_laps == 3
    assert features[2].rolling_mean_3 == 95.0

    assert features[3].positions_gained == 1
    assert features[3].consecutive_history_laps == 4


@pytest.mark.parametrize(
    ("season", "race_round", "driver_id"),
    [
        (2024, 4, "lando_norris"),
        (2024, 5, "max_verstappen"),
        (2025, 4, "max_verstappen"),
    ],
)
def test_race_driver_group_isolation(
    season: int,
    race_round: int,
    driver_id: str,
) -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=80.0),
        _make_record(lap_number=2, lap_time_seconds=85.0),
        _make_record(
            season=season,
            race_round=race_round,
            driver_id=driver_id,
            lap_number=3,
            lap_time_seconds=100.0,
        ),
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert len(features) == 3

    isolated = next(
        feature
        for feature in features
        if (
            feature.season,
            feature.round,
            feature.driver_id,
        )
        == (season, race_round, driver_id)
    )

    assert isolated.consecutive_history_laps == 1
    assert isolated.previous_lap_time_seconds is None
    assert isolated.personal_best_so_far == 100.0
    assert isolated.delta_to_personal_best == 0.0


def test_entirely_ineligible_input() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=None),
        _make_record(
            lap_number=2,
            quality_flag=QualityFlag.SUSPECT,
        ),
        _make_record(lap_number=3),
        _make_record(lap_number=3),
    ]

    assert RacePaceFeatureGenerator().generate_features(records) == []


def test_late_first_observation() -> None:
    records = [
        _make_record(lap_number=20, lap_time_seconds=95.0),
        _make_record(lap_number=21, lap_time_seconds=96.0),
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert features[0].lap_number == 20
    assert features[0].consecutive_history_laps == 1
    assert features[0].personal_best_so_far == 95.0

    assert features[1].consecutive_history_laps == 2
    assert features[1].delta_to_personal_best == 1.0


def test_personal_best_survives_multiple_gaps() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=90.0),
        _make_record(lap_number=3, lap_time_seconds=95.0),
        _make_record(lap_number=5, lap_time_seconds=88.0),
        _make_record(lap_number=8, lap_time_seconds=92.0),
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert [feature.personal_best_so_far for feature in features] == [90.0, 90.0, 88.0, 88.0]

    assert [feature.delta_to_personal_best for feature in features] == [0.0, 5.0, 0.0, 4.0]

    assert [feature.consecutive_history_laps for feature in features] == [1, 1, 1, 1]


def test_rolling_windows_rebuild_after_gap() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=80.0),
        _make_record(lap_number=2, lap_time_seconds=85.0),
        *[
            _make_record(
                lap_number=lap_number,
                lap_time_seconds=100.0,
            )
            for lap_number in range(4, 9)
        ],
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    recovered = features[2:]

    assert [feature.consecutive_history_laps for feature in recovered] == [1, 2, 3, 4, 5]

    assert [feature.rolling_mean_3 for feature in recovered] == [None, None, 100.0, 100.0, 100.0]

    assert [feature.rolling_mean_5 for feature in recovered] == [None, None, None, None, 100.0]

    assert recovered[-1].rolling_median_5 == 100.0
    assert recovered[-1].rolling_std_5 == 0.0
    assert recovered[-1].personal_best_so_far == 80.0


def test_current_observation_provenance() -> None:
    record = _make_record(source="alternative")

    feature = RacePaceFeatureGenerator().generate_features([record])[0]

    assert feature.source == record.source
    assert feature.source_record_id == record.source_record_id
    assert feature.retrieved_at == record.retrieved_at
    assert feature.quality_flag == record.quality_flag
    assert feature.feature_schema_version == "1.0.0"


def test_long_lap_time_is_preserved() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=95.0),
        _make_record(lap_number=2, lap_time_seconds=1714.647),
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    assert len(features) == 2
    assert features[-1].current_lap_time_seconds == 1714.647
    assert features[-1].personal_best_so_far == 95.0
    assert features[-1].delta_to_personal_best == pytest.approx(1619.647)


def test_deterministic_sorted_unique_output() -> None:
    records = [
        _make_record(
            season=season,
            race_round=race_round,
            driver_id=driver_id,
            lap_number=lap_number,
        )
        for season in (2024, 2025)
        for race_round in (4, 5)
        for driver_id in ("max_verstappen", "lando_norris")
        for lap_number in range(1, 7)
    ]

    generator = RacePaceFeatureGenerator()
    expected = generator.generate_features(records)

    keys = [
        (
            feature.season,
            feature.round,
            feature.driver_id,
            feature.lap_number,
        )
        for feature in expected
    ]

    assert len(keys) == 48
    assert len(set(keys)) == 48
    assert keys == sorted(keys)

    assert generator.generate_features(list(reversed(records))) == expected

    for seed in range(10):
        shuffled = records.copy()
        random.Random(seed).shuffle(shuffled)

        assert generator.generate_features(shuffled) == expected


def test_generator_invocation_independence() -> None:
    generator = RacePaceFeatureGenerator()

    records = [
        _make_record(lap_number=1, lap_time_seconds=80.0),
        _make_record(lap_number=2, lap_time_seconds=90.0),
    ]

    expected = generator.generate_features(records)

    assert generator.generate_features([]) == []

    independent = generator.generate_features([_make_record(lap_number=10, lap_time_seconds=110.0)])

    assert independent[0].consecutive_history_laps == 1
    assert independent[0].personal_best_so_far == 110.0

    assert generator.generate_features(records) == expected


def test_input_observations_are_preserved() -> None:
    records = [
        _make_record(lap_number=3),
        _make_record(lap_number=1),
        _make_record(lap_number=2),
    ]

    original_records = records.copy()
    original_payloads = [record.model_dump_json() for record in records]

    RacePaceFeatureGenerator().generate_features(records)

    assert records == original_records
    assert [record.model_dump_json() for record in records] == original_payloads


def test_feature_serialization_round_trip() -> None:
    records = [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=100.0 - lap_number,
        )
        for lap_number in range(1, 7)
    ]

    features = RacePaceFeatureGenerator().generate_features(records)

    for feature in features:
        restored = RacePaceFeatureRecord.model_validate_json(feature.model_dump_json())

        assert restored == feature
