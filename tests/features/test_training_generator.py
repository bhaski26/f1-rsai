from __future__ import annotations

import random
from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.readiness import ModelingReadinessConfig
from f1_rsai.features.schemas import RacePaceTrainingRecord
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
    source_record_id: str | None = None,
    retrieved_at: datetime | None = None,
) -> CanonicalLapRecord:
    return CanonicalLapRecord(
        season=season,
        round=race_round,
        driver_id=driver_id,
        lap_number=lap_number,
        lap_time_seconds=lap_time_seconds,
        position=position,
        source=source,
        source_record_id=(
            source_record_id
            if source_record_id is not None
            else f"{season}:{race_round}:{driver_id}:{lap_number}"
        ),
        retrieved_at=(
            retrieved_at if retrieved_at is not None else datetime(2024, 4, 7, 12, 0, tzinfo=UTC)
        ),
        quality_flag=quality_flag,
    )


def _lap_pairs(
    records: list[RacePaceTrainingRecord],
) -> list[tuple[int, int]]:
    return [
        (
            record.features.lap_number,
            record.target.target_lap_number,
        )
        for record in records
    ]


def test_empty_training_input() -> None:
    generator = RacePaceFeatureGenerator()

    assert generator.generate_training_records([]) == []


def test_single_observation_is_inference_only() -> None:
    records = [_make_record()]

    generator = RacePaceFeatureGenerator()

    assert len(generator.generate_features(records)) == 1
    assert generator.generate_training_records(records) == []


def test_two_consecutive_observations() -> None:
    records = [
        _make_record(
            lap_number=1,
            lap_time_seconds=100.0,
        ),
        _make_record(
            lap_number=2,
            lap_time_seconds=95.0,
        ),
    ]

    training = RacePaceFeatureGenerator().generate_training_records(records)

    assert len(training) == 1

    record = training[0]

    assert record.features.lap_number == 1
    assert record.features.current_lap_time_seconds == 100.0
    assert record.target.target_lap_number == 2
    assert record.target.target_lap_time_seconds == 95.0

    assert record.features.personal_best_so_far == 100.0
    assert record.features.previous_lap_time_seconds is None


def test_consecutive_training_alignment() -> None:
    lap_times = [100.0, 98.0, 96.0, 94.0, 92.0, 90.0]

    records = [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=lap_time,
        )
        for lap_number, lap_time in enumerate(
            lap_times,
            start=1,
        )
    ]

    training = RacePaceFeatureGenerator().generate_training_records(records)

    assert len(training) == 5

    assert _lap_pairs(training) == [
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
    ]

    assert [record.features.current_lap_time_seconds for record in training] == lap_times[:-1]

    assert [record.target.target_lap_time_seconds for record in training] == lap_times[1:]


def test_terminal_lap_is_inference_only() -> None:
    records = [_make_record(lap_number=lap_number) for lap_number in range(1, 7)]

    generator = RacePaceFeatureGenerator()

    features = generator.generate_features(records)
    training = generator.generate_training_records(records)

    assert len(features) == 6
    assert len(training) == 5

    assert features[-1].lap_number == 6

    assert all(record.features.lap_number != 6 for record in training)

    assert training[-1].target.target_lap_number == 6


def test_training_does_not_bridge_missing_laps() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=4),
        _make_record(lap_number=5),
    ]

    training = RacePaceFeatureGenerator().generate_training_records(records)

    assert _lap_pairs(training) == [(1, 2), (4, 5)]

    assert training[-1].features.consecutive_history_laps == 1
    assert training[-1].features.previous_lap_time_seconds is None


@pytest.mark.parametrize("missing_lap", [1, 2])
def test_missing_lap_time_rejects_pair(
    missing_lap: int,
) -> None:
    records = [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=(None if lap_number == missing_lap else 95.0),
        )
        for lap_number in (1, 2)
    ]

    generator = RacePaceFeatureGenerator()

    assert len(generator.generate_features(records)) == 1
    assert generator.generate_training_records(records) == []


@pytest.mark.parametrize("invalid_lap", [1, 2])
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
def test_invalid_lap_time_rejects_pair(
    invalid_lap: int,
    invalid_time: float,
) -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
    ]

    records[invalid_lap - 1] = records[invalid_lap - 1].model_copy(
        update={"lap_time_seconds": invalid_time}
    )

    generator = RacePaceFeatureGenerator()

    assert len(generator.generate_features(records)) == 1
    assert generator.generate_training_records(records) == []


@pytest.mark.parametrize("duplicate_lap", [1, 2])
def test_duplicate_endpoint_rejects_pair(
    duplicate_lap: int,
) -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(
            lap_number=duplicate_lap,
            lap_time_seconds=80.0,
            source="alternative",
        ),
    ]

    generator = RacePaceFeatureGenerator()

    assert len(generator.generate_features(records)) == 1
    assert generator.generate_training_records(records) == []

    assert generator.generate_training_records(list(reversed(records))) == []


def test_duplicate_middle_lap_rejects_both_adjacent_pairs() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2, lap_time_seconds=80.0),
        _make_record(lap_number=3),
        _make_record(lap_number=4),
    ]

    training = RacePaceFeatureGenerator().generate_training_records(records)

    assert _lap_pairs(training) == [(3, 4)]
    assert training[0].features.consecutive_history_laps == 1
    assert training[0].features.personal_best_so_far == 95.0


@pytest.mark.parametrize("rejected_lap", [1, 2])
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
def test_default_quality_policy_rejects_pair(
    rejected_lap: int,
    quality_flag: QualityFlag,
) -> None:
    records = [
        _make_record(
            lap_number=lap_number,
            quality_flag=(quality_flag if lap_number == rejected_lap else QualityFlag.VALID),
        )
        for lap_number in (1, 2)
    ]

    generator = RacePaceFeatureGenerator()

    assert len(generator.generate_features(records)) == 1
    assert generator.generate_training_records(records) == []


def test_custom_quality_policy_accepts_both_endpoints() -> None:
    config = ModelingReadinessConfig(
        accepted_quality_flags=(
            QualityFlag.VALID,
            QualityFlag.DERIVED,
        )
    )

    records = [
        _make_record(lap_number=1),
        _make_record(
            lap_number=2,
            quality_flag=QualityFlag.DERIVED,
        ),
        _make_record(lap_number=3),
    ]

    training = RacePaceFeatureGenerator(config).generate_training_records(records)

    assert _lap_pairs(training) == [(1, 2), (2, 3)]

    assert training[0].features.quality_flag == QualityFlag.VALID
    assert training[0].target.quality_flag == QualityFlag.DERIVED

    assert training[1].features.quality_flag == QualityFlag.DERIVED
    assert training[1].target.quality_flag == QualityFlag.VALID


def test_custom_quality_policy_can_exclude_valid_observations() -> None:
    config = ModelingReadinessConfig(accepted_quality_flags=(QualityFlag.DERIVED,))

    records = [
        _make_record(lap_number=1),
        _make_record(
            lap_number=2,
            quality_flag=QualityFlag.DERIVED,
        ),
        _make_record(
            lap_number=3,
            quality_flag=QualityFlag.DERIVED,
        ),
        _make_record(lap_number=4),
    ]

    training = RacePaceFeatureGenerator(config).generate_training_records(records)

    assert _lap_pairs(training) == [(2, 3)]
    assert training[0].features.consecutive_history_laps == 1


@pytest.mark.parametrize(
    ("current_position", "target_position"),
    [
        (None, 1),
        (1, None),
        (None, None),
    ],
)
def test_missing_positions_do_not_reject_pair(
    current_position: int | None,
    target_position: int | None,
) -> None:
    records = [
        _make_record(
            lap_number=1,
            position=current_position,
        ),
        _make_record(
            lap_number=2,
            position=target_position,
        ),
    ]

    training = RacePaceFeatureGenerator().generate_training_records(records)

    assert len(training) == 1
    assert training[0].features.current_position == current_position
    assert training[0].target.target_lap_time_seconds == 95.0


@pytest.mark.parametrize(
    ("season", "race_round", "driver_id"),
    [
        (2024, 4, "lando_norris"),
        (2024, 5, "max_verstappen"),
        (2025, 4, "max_verstappen"),
    ],
)
def test_training_cannot_cross_race_driver_groups(
    season: int,
    race_round: int,
    driver_id: str,
) -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(
            season=season,
            race_round=race_round,
            driver_id=driver_id,
            lap_number=2,
        ),
    ]

    generator = RacePaceFeatureGenerator()

    assert len(generator.generate_features(records)) == 2
    assert generator.generate_training_records(records) == []


def test_multiple_race_driver_groups() -> None:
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

    features = generator.generate_features(records)
    training = generator.generate_training_records(records)

    assert len(features) == 48
    assert len(training) == 40

    for record in training:
        assert record.features.season == record.target.season
        assert record.features.round == record.target.round
        assert record.features.driver_id == record.target.driver_id

        assert record.target.target_lap_number == record.features.lap_number + 1


def test_late_first_observation_produces_training_pair() -> None:
    records = [
        _make_record(lap_number=20),
        _make_record(lap_number=21),
    ]

    training = RacePaceFeatureGenerator().generate_training_records(records)

    assert _lap_pairs(training) == [(20, 21)]
    assert training[0].features.consecutive_history_laps == 1


def test_entirely_ineligible_training_input() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=None),
        _make_record(
            lap_number=2,
            quality_flag=QualityFlag.SUSPECT,
        ),
        _make_record(lap_number=3),
        _make_record(lap_number=3),
    ]

    generator = RacePaceFeatureGenerator()

    assert generator.generate_features(records) == []
    assert generator.generate_training_records(records) == []


def test_feature_and_target_provenance_are_independent() -> None:
    current = _make_record(
        lap_number=1,
        source="provider_a",
        source_record_id="current-observation",
        retrieved_at=datetime(2024, 4, 7, 12, 0, tzinfo=UTC),
    )

    target = _make_record(
        lap_number=2,
        source="provider_b",
        source_record_id="target-observation",
        retrieved_at=datetime(2024, 4, 7, 13, 0, tzinfo=UTC),
    )

    training = RacePaceFeatureGenerator().generate_training_records([current, target])

    assert len(training) == 1

    record = training[0]

    assert record.features.source == current.source
    assert record.features.source_record_id == current.source_record_id
    assert record.features.retrieved_at == current.retrieved_at
    assert record.features.quality_flag == current.quality_flag

    assert record.target.source == target.source
    assert record.target.source_record_id == target.source_record_id
    assert record.target.retrieved_at == target.retrieved_at
    assert record.target.quality_flag == target.quality_flag


def test_long_target_lap_time_is_preserved() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=95.0),
        _make_record(lap_number=2, lap_time_seconds=1714.647),
    ]

    training = RacePaceFeatureGenerator().generate_training_records(records)

    assert len(training) == 1
    assert training[0].features.current_lap_time_seconds == 95.0
    assert training[0].target.target_lap_time_seconds == 1714.647


def test_training_features_equal_inference_features() -> None:
    records = [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=100.0 - lap_number,
        )
        for lap_number in (1, 2, 3, 5, 6, 7, 8, 9)
    ]

    generator = RacePaceFeatureGenerator()

    features = generator.generate_features(records)
    training = generator.generate_training_records(records)

    indexed_features = {
        (
            feature.season,
            feature.round,
            feature.driver_id,
            feature.lap_number,
        ): feature
        for feature in features
    }

    assert _lap_pairs(training) == [
        (1, 2),
        (2, 3),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 9),
    ]

    for record in training:
        key = (
            record.features.season,
            record.features.round,
            record.features.driver_id,
            record.features.lap_number,
        )

        assert record.features == indexed_features[key]


def test_deterministic_sorted_unique_training_output() -> None:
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
    expected = generator.generate_training_records(records)

    keys = [
        (
            record.features.season,
            record.features.round,
            record.features.driver_id,
            record.features.lap_number,
        )
        for record in expected
    ]

    assert len(keys) == 40
    assert len(set(keys)) == 40
    assert keys == sorted(keys)

    assert generator.generate_training_records(list(reversed(records))) == expected

    for seed in range(10):
        shuffled = records.copy()
        random.Random(seed).shuffle(shuffled)

        assert generator.generate_training_records(shuffled) == expected


def test_training_generator_invocation_independence() -> None:
    generator = RacePaceFeatureGenerator()

    records = [
        _make_record(lap_number=1, lap_time_seconds=80.0),
        _make_record(lap_number=2, lap_time_seconds=90.0),
    ]

    expected = generator.generate_training_records(records)

    assert generator.generate_training_records([]) == []

    independent = generator.generate_training_records(
        [
            _make_record(
                lap_number=10,
                lap_time_seconds=110.0,
            ),
            _make_record(
                lap_number=11,
                lap_time_seconds=115.0,
            ),
        ]
    )

    assert len(independent) == 1
    assert independent[0].features.personal_best_so_far == 110.0
    assert independent[0].features.consecutive_history_laps == 1

    assert generator.generate_training_records(records) == expected


def test_training_generation_preserves_input() -> None:
    records = [
        _make_record(lap_number=3),
        _make_record(lap_number=1),
        _make_record(lap_number=2),
    ]

    original_records = records.copy()

    original_payloads = [record.model_dump_json() for record in records]

    RacePaceFeatureGenerator().generate_training_records(records)

    assert records == original_records

    assert [record.model_dump_json() for record in records] == original_payloads


def test_training_serialization_round_trip() -> None:
    records = [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=100.0 - lap_number,
        )
        for lap_number in range(1, 7)
    ]

    training = RacePaceFeatureGenerator().generate_training_records(records)

    assert len(training) == 5

    for record in training:
        restored = RacePaceTrainingRecord.model_validate_json(record.model_dump_json())

        assert restored == record
