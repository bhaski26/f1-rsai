from __future__ import annotations

from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.readiness import ModelingReadinessConfig
from f1_rsai.features.schemas import (
    RACE_PACE_NUMERIC_FEATURE_COLUMNS,
    RacePaceFeatureRecord,
    RacePaceTrainingRecord,
)
from f1_rsai.features.temporal import RacePaceFeatureGenerator

LapKey = tuple[int, int, str, int]


def _make_record(
    *,
    lap_number: int = 1,
    lap_time_seconds: float | None = 95.0,
    position: int | None = 1,
    season: int = 2024,
    race_round: int = 4,
    driver_id: str = "max_verstappen",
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
        source_record_id=(f"{source}:{season}:{race_round}:" f"{driver_id}:{lap_number}"),
        retrieved_at=datetime(2024, 4, 7, 12, 0, tzinfo=UTC),
        quality_flag=quality_flag,
    )


def _feature_key(
    feature: RacePaceFeatureRecord,
) -> LapKey:
    return (
        feature.season,
        feature.round,
        feature.driver_id,
        feature.lap_number,
    )


def _make_complete_history(
    lap_count: int = 12,
) -> list[CanonicalLapRecord]:
    return [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=100.0 - lap_number / 2,
            position=1 + lap_number % 5,
        )
        for lap_number in range(1, lap_count + 1)
    ]


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_complete_history_prefix_invariance(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    full_features = generator.generate_features(records)

    prefix_records = [record for record in records if record.lap_number <= cutoff]

    prefix_features = generator.generate_features(prefix_records)

    expected_features = [feature for feature in full_features if feature.lap_number <= cutoff]

    assert len(prefix_features) == cutoff
    assert prefix_features == expected_features


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_gapped_history_prefix_invariance(
    cutoff: int,
) -> None:
    records = [record for record in _make_complete_history() if record.lap_number not in (3, 7, 10)]

    generator = RacePaceFeatureGenerator()

    full_features = generator.generate_features(records)

    prefix_features = generator.generate_features(
        [record for record in records if record.lap_number <= cutoff]
    )

    expected_features = [feature for feature in full_features if feature.lap_number <= cutoff]

    assert prefix_features == expected_features


def _make_mixed_history() -> list[CanonicalLapRecord]:
    records = _make_complete_history()

    records[2] = records[2].model_copy(update={"lap_time_seconds": None})

    records[4] = records[4].model_copy(update={"quality_flag": QualityFlag.DERIVED})

    records[6] = records[6].model_copy(update={"lap_time_seconds": float("inf")})

    records[8] = records[8].model_copy(update={"quality_flag": QualityFlag.SUSPECT})

    records.append(
        _make_record(
            lap_number=11,
            lap_time_seconds=80.0,
            source="alternative",
        )
    )

    return records


@pytest.mark.parametrize("cutoff", range(1, 13))
@pytest.mark.parametrize(
    "accepted_flags",
    [
        (QualityFlag.VALID,),
        (QualityFlag.VALID, QualityFlag.DERIVED),
    ],
)
def test_mixed_history_prefix_invariance(
    cutoff: int,
    accepted_flags: tuple[QualityFlag, ...],
) -> None:
    records = _make_mixed_history()

    config = ModelingReadinessConfig(accepted_quality_flags=accepted_flags)

    generator = RacePaceFeatureGenerator(config)

    full_features = generator.generate_features(records)

    prefix_features = generator.generate_features(
        [record for record in records if record.lap_number <= cutoff]
    )

    expected_features = [feature for feature in full_features if feature.lap_number <= cutoff]

    assert prefix_features == expected_features


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_reversed_history_prefix_invariance(
    cutoff: int,
) -> None:
    records = list(reversed(_make_complete_history()))

    generator = RacePaceFeatureGenerator()

    full_features = generator.generate_features(records)

    prefix_features = generator.generate_features(
        [record for record in records if record.lap_number <= cutoff]
    )

    expected_features = [feature for feature in full_features if feature.lap_number <= cutoff]

    assert prefix_features == expected_features


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_multiple_group_prefix_invariance(
    cutoff: int,
) -> None:
    records = [
        _make_record(
            season=season,
            race_round=race_round,
            driver_id=driver_id,
            lap_number=lap_number,
            lap_time_seconds=100.0 - lap_number / 2,
            position=1 + lap_number % 5,
        )
        for season in (2024, 2025)
        for race_round in (4, 5)
        for driver_id in (
            "max_verstappen",
            "lando_norris",
        )
        for lap_number in range(1, 13)
    ]

    generator = RacePaceFeatureGenerator()

    full_features = generator.generate_features(records)

    prefix_features = generator.generate_features(
        [record for record in records if record.lap_number <= cutoff]
    )

    expected_features = [feature for feature in full_features if feature.lap_number <= cutoff]

    assert len(prefix_features) == 8 * cutoff
    assert prefix_features == expected_features


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_training_predictors_equal_prefix_features(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    full_training = generator.generate_training_records(records)

    prefix_features = generator.generate_features(
        [record for record in records if record.lap_number <= cutoff]
    )

    prefix_index = {_feature_key(feature): feature for feature in prefix_features}

    comparable_training = [row for row in full_training if row.features.lap_number <= cutoff]

    assert len(comparable_training) == min(cutoff, 11)

    for row in comparable_training:
        assert row.features == prefix_index[_feature_key(row.features)]


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_training_prefix_membership(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    full_training = generator.generate_training_records(records)

    prefix_training = generator.generate_training_records(
        [record for record in records if record.lap_number <= cutoff]
    )

    expected_training = [row for row in full_training if row.target.target_lap_number <= cutoff]

    assert len(prefix_training) == cutoff - 1
    assert prefix_training == expected_training


def _historical_features(
    records: list[CanonicalLapRecord],
    cutoff: int,
    generator: RacePaceFeatureGenerator,
) -> list[RacePaceFeatureRecord]:
    return [
        feature for feature in generator.generate_features(records) if feature.lap_number <= cutoff
    ]


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize(
    "future_time",
    [
        30.0,
        2000.0,
    ],
)
def test_future_lap_time_mutation(
    cutoff: int,
    future_time: float,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = _historical_features(
        records,
        cutoff,
        generator,
    )

    modified = [
        (
            record.model_copy(update={"lap_time_seconds": future_time})
            if record.lap_number > cutoff
            else record
        )
        for record in records
    ]

    actual = _historical_features(
        modified,
        cutoff,
        generator,
    )

    assert len(expected) == cutoff
    assert actual == expected


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize(
    "future_position",
    [1, 20, None],
)
def test_future_position_mutation(
    cutoff: int,
    future_position: int | None,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = _historical_features(
        records,
        cutoff,
        generator,
    )

    modified = [
        (
            record.model_copy(update={"position": future_position})
            if record.lap_number > cutoff
            else record
        )
        for record in records
    ]

    actual = _historical_features(
        modified,
        cutoff,
        generator,
    )

    assert len(expected) == cutoff
    assert actual == expected


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize(
    "future_time",
    [
        None,
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_future_invalid_or_missing_time_mutation(
    cutoff: int,
    future_time: float | None,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = _historical_features(
        records,
        cutoff,
        generator,
    )

    modified = [
        (
            record.model_copy(update={"lap_time_seconds": future_time})
            if record.lap_number > cutoff
            else record
        )
        for record in records
    ]

    actual = _historical_features(
        modified,
        cutoff,
        generator,
    )

    assert len(expected) == cutoff
    assert actual == expected

    assert len(generator.generate_features(modified)) == cutoff


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize(
    "future_flag",
    [
        QualityFlag.MISSING,
        QualityFlag.SUSPECT,
        QualityFlag.CONFLICTING,
        QualityFlag.DERIVED,
        QualityFlag.INTERPOLATED,
        QualityFlag.UNAVAILABLE,
    ],
)
def test_future_quality_flag_mutation(
    cutoff: int,
    future_flag: QualityFlag,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = _historical_features(
        records,
        cutoff,
        generator,
    )

    modified = [
        (
            record.model_copy(update={"quality_flag": future_flag})
            if record.lap_number > cutoff
            else record
        )
        for record in records
    ]

    actual = _historical_features(
        modified,
        cutoff,
        generator,
    )

    assert len(expected) == cutoff
    assert actual == expected

    assert len(generator.generate_features(modified)) == cutoff


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize(
    "duplicate_source",
    ["synthetic", "alternative"],
)
def test_future_duplicate_insertion(
    cutoff: int,
    duplicate_source: str,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = _historical_features(
        records,
        cutoff,
        generator,
    )

    duplicate = _make_record(
        lap_number=cutoff + 1,
        lap_time_seconds=30.0,
        source=duplicate_source,
    )

    modified = [*records, duplicate]

    actual = _historical_features(
        modified,
        cutoff,
        generator,
    )

    assert len(expected) == cutoff
    assert actual == expected

    modified_features = generator.generate_features(modified)

    assert len(modified_features) == 11

    assert all(feature.lap_number != cutoff + 1 for feature in modified_features)


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
def test_future_observation_removal(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = _historical_features(
        records,
        cutoff,
        generator,
    )

    modified = [record for record in records if record.lap_number != cutoff + 1]

    actual = _historical_features(
        modified,
        cutoff,
        generator,
    )

    assert len(expected) == cutoff
    assert actual == expected

    assert len(generator.generate_features(modified)) == 11


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
def test_future_provenance_mutation(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = _historical_features(
        records,
        cutoff,
        generator,
    )

    modified = [
        (
            record.model_copy(
                update={
                    "source": "alternative",
                    "source_record_id": (f"modified:{record.lap_number}"),
                    "retrieved_at": datetime(2025, 1, 1, tzinfo=UTC),
                }
            )
            if record.lap_number > cutoff
            else record
        )
        for record in records
    ]

    actual = _historical_features(
        modified,
        cutoff,
        generator,
    )

    assert len(expected) == cutoff
    assert actual == expected


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize(
    "accepted_flags",
    [
        (QualityFlag.VALID,),
        (QualityFlag.VALID, QualityFlag.DERIVED),
    ],
)
def test_combined_future_mutations(
    cutoff: int,
    accepted_flags: tuple[QualityFlag, ...],
) -> None:
    records = _make_complete_history()

    config = ModelingReadinessConfig(accepted_quality_flags=accepted_flags)

    generator = RacePaceFeatureGenerator(config)

    expected = _historical_features(
        records,
        cutoff,
        generator,
    )

    modified = [
        (
            record.model_copy(
                update={
                    "lap_time_seconds": 25.0,
                    "position": 20,
                    "quality_flag": QualityFlag.DERIVED,
                    "source": "alternative",
                }
            )
            if record.lap_number > cutoff
            else record
        )
        for record in records
    ]

    actual = _historical_features(
        modified,
        cutoff,
        generator,
    )

    assert len(expected) == cutoff
    assert actual == expected

    expected_count = 12 if QualityFlag.DERIVED in accepted_flags else cutoff

    assert len(generator.generate_features(modified)) == expected_count


@pytest.mark.parametrize("lap_count", [1, 3, 5, 8, 12])
def test_appended_future_observations(
    lap_count: int,
) -> None:
    records = _make_complete_history(lap_count)

    generator = RacePaceFeatureGenerator()

    expected = generator.generate_features(records)

    future_records = [
        _make_record(
            lap_number=lap_count + offset,
            lap_time_seconds=30.0 - offset,
            position=1,
        )
        for offset in range(1, 6)
    ]

    modified = [*records, *future_records]

    actual = _historical_features(
        modified,
        lap_count,
        generator,
    )

    assert len(expected) == lap_count
    assert actual == expected

    assert len(generator.generate_features(modified)) == lap_count + 5


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
def test_reversed_future_mutation_independence(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = _historical_features(
        records,
        cutoff,
        generator,
    )

    modified = [
        (
            record.model_copy(
                update={
                    "lap_time_seconds": 30.0,
                    "position": 20,
                }
            )
            if record.lap_number > cutoff
            else record
        )
        for record in records
    ]

    actual = _historical_features(
        list(reversed(modified)),
        cutoff,
        generator,
    )

    assert len(expected) == cutoff
    assert actual == expected


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_rolling_windows_match_causal_reference(
    cutoff: int,
) -> None:
    lap_times = [
        100.0,
        96.0,
        99.0,
        94.0,
        97.0,
        92.0,
        95.0,
        90.0,
        93.0,
        88.0,
        91.0,
        30.0,
    ]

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

    features = RacePaceFeatureGenerator().generate_features(records)

    feature = features[cutoff - 1]
    observed_times = lap_times[:cutoff]

    assert feature.lap_number == cutoff
    assert feature.current_lap_time_seconds == observed_times[-1]
    assert feature.consecutive_history_laps == cutoff

    if cutoff >= 2:
        assert feature.previous_lap_time_seconds == observed_times[-2]

        assert feature.lap_time_delta_seconds == pytest.approx(
            observed_times[-1] - observed_times[-2]
        )
    else:
        assert feature.previous_lap_time_seconds is None
        assert feature.lap_time_delta_seconds is None

    if cutoff >= 3:
        window_3 = observed_times[-3:]

        expected_mean_3 = sum(window_3) / 3

        assert feature.rolling_mean_3 == pytest.approx(expected_mean_3)
    else:
        assert feature.rolling_mean_3 is None

    if cutoff >= 5:
        window_5 = observed_times[-5:]

        expected_mean_5 = sum(window_5) / 5
        expected_median_5 = sorted(window_5)[2]

        expected_variance = sum((lap_time - expected_mean_5) ** 2 for lap_time in window_5) / 5

        expected_std_5 = expected_variance**0.5

        assert feature.rolling_mean_5 == pytest.approx(expected_mean_5)

        assert feature.rolling_median_5 == pytest.approx(expected_median_5)

        assert feature.rolling_std_5 == pytest.approx(expected_std_5)
    else:
        assert feature.rolling_mean_5 is None
        assert feature.rolling_median_5 is None
        assert feature.rolling_std_5 is None


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_personal_best_matches_causal_reference(
    cutoff: int,
) -> None:
    lap_times = [
        100.0,
        95.0,
        98.0,
        95.0,
        97.0,
        92.0,
        96.0,
        92.0,
        94.0,
        90.0,
        93.0,
        30.0,
    ]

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

    features = RacePaceFeatureGenerator().generate_features(records)

    feature = features[cutoff - 1]

    observed_times = lap_times[:cutoff]

    expected_best = min(observed_times)

    expected_delta = observed_times[-1] - expected_best

    assert feature.personal_best_so_far == expected_best

    assert feature.delta_to_personal_best == pytest.approx(expected_delta)

    assert feature.delta_to_personal_best >= 0.0


@pytest.mark.parametrize("cutoff", range(6, 13))
def test_observations_outside_rolling_windows_are_excluded(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = generator.generate_features(records)[cutoff - 1]

    modified = [
        (
            record.model_copy(update={"lap_time_seconds": 20.0})
            if record.lap_number <= cutoff - 5
            else record
        )
        for record in records
    ]

    actual = generator.generate_features(modified)[cutoff - 1]

    assert actual.rolling_mean_3 == expected.rolling_mean_3
    assert actual.rolling_mean_5 == expected.rolling_mean_5
    assert actual.rolling_median_5 == expected.rolling_median_5
    assert actual.rolling_std_5 == expected.rolling_std_5

    assert actual.current_lap_time_seconds == (expected.current_lap_time_seconds)

    assert actual.previous_lap_time_seconds == (expected.previous_lap_time_seconds)

    assert actual.personal_best_so_far == 20.0

    assert actual.personal_best_so_far < (expected.personal_best_so_far)

    assert actual.delta_to_personal_best == pytest.approx(actual.current_lap_time_seconds - 20.0)


@pytest.mark.parametrize("cutoff", range(4, 13))
def test_three_lap_window_excludes_older_observations(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = generator.generate_features(records)[cutoff - 1]

    modified = [
        (
            record.model_copy(update={"lap_time_seconds": 500.0})
            if record.lap_number == cutoff - 3
            else record
        )
        for record in records
    ]

    actual = generator.generate_features(modified)[cutoff - 1]

    assert actual.rolling_mean_3 == expected.rolling_mean_3

    if cutoff >= 5:
        assert actual.rolling_mean_5 != expected.rolling_mean_5


@pytest.mark.parametrize(
    "break_type",
    [
        "missing_lap",
        "missing_time",
        "invalid_time",
        "duplicate",
        "rejected_quality",
    ],
)
@pytest.mark.parametrize("recovery_length", range(1, 7))
def test_causal_window_recovery_after_history_break(
    break_type: str,
    recovery_length: int,
) -> None:
    records = [
        _make_record(
            lap_number=1,
            lap_time_seconds=80.0,
        ),
        _make_record(
            lap_number=2,
            lap_time_seconds=85.0,
        ),
    ]

    if break_type == "missing_time":
        records.append(
            _make_record(
                lap_number=3,
                lap_time_seconds=None,
            )
        )

    elif break_type == "invalid_time":
        records.append(
            _make_record(lap_number=3).model_copy(update={"lap_time_seconds": float("inf")})
        )

    elif break_type == "duplicate":
        records.extend(
            [
                _make_record(
                    lap_number=3,
                    lap_time_seconds=20.0,
                ),
                _make_record(
                    lap_number=3,
                    lap_time_seconds=25.0,
                    source="alternative",
                ),
            ]
        )

    elif break_type == "rejected_quality":
        records.append(
            _make_record(
                lap_number=3,
                lap_time_seconds=20.0,
                quality_flag=QualityFlag.SUSPECT,
            )
        )

    recovery_times = [100.0 + offset for offset in range(recovery_length)]

    records.extend(
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=lap_time,
        )
        for lap_number, lap_time in enumerate(
            recovery_times,
            start=4,
        )
    )

    current_lap = 3 + recovery_length

    records.append(
        _make_record(
            lap_number=current_lap + 1,
            lap_time_seconds=10.0,
        )
    )

    features = RacePaceFeatureGenerator().generate_features(records)

    assert len(features) == recovery_length + 3

    assert all(feature.lap_number != 3 for feature in features)

    current = next(feature for feature in features if feature.lap_number == current_lap)

    assert current.consecutive_history_laps == recovery_length

    assert current.personal_best_so_far == 80.0

    assert current.delta_to_personal_best == pytest.approx(recovery_times[-1] - 80.0)

    if recovery_length >= 2:
        assert current.previous_lap_time_seconds == recovery_times[-2]
    else:
        assert current.previous_lap_time_seconds is None

    if recovery_length >= 3:
        assert current.rolling_mean_3 == pytest.approx(sum(recovery_times[-3:]) / 3)
    else:
        assert current.rolling_mean_3 is None

    if recovery_length >= 5:
        window_5 = recovery_times[-5:]

        expected_mean = sum(window_5) / 5

        expected_std = (sum((lap_time - expected_mean) ** 2 for lap_time in window_5) / 5) ** 0.5

        assert current.rolling_mean_5 == pytest.approx(expected_mean)

        assert current.rolling_median_5 == sorted(window_5)[2]

        assert current.rolling_std_5 == pytest.approx(expected_std)
    else:
        assert current.rolling_mean_5 is None
        assert current.rolling_median_5 is None
        assert current.rolling_std_5 is None

    assert features[-1].personal_best_so_far == 10.0


@pytest.mark.parametrize("cutoff", range(1, 9))
@pytest.mark.parametrize("accept_derived", [False, True])
def test_personal_best_respects_causal_quality_policy(
    cutoff: int,
    accept_derived: bool,
) -> None:
    lap_times = [
        100.0,
        80.0,
        98.0,
        70.0,
        96.0,
        60.0,
        94.0,
        30.0,
    ]

    records = [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=lap_time,
            quality_flag=(QualityFlag.DERIVED if lap_number in (2, 4, 6) else QualityFlag.VALID),
        )
        for lap_number, lap_time in enumerate(
            lap_times,
            start=1,
        )
    ]

    accepted_flags = (
        (QualityFlag.VALID, QualityFlag.DERIVED) if accept_derived else (QualityFlag.VALID,)
    )

    config = ModelingReadinessConfig(accepted_quality_flags=accepted_flags)

    generator = RacePaceFeatureGenerator(config)

    historical = _historical_features(
        records,
        cutoff,
        generator,
    )

    expected_laps = [
        lap_number
        for lap_number in range(1, cutoff + 1)
        if accept_derived or lap_number not in (2, 4, 6)
    ]

    assert [feature.lap_number for feature in historical] == expected_laps

    for feature in historical:
        eligible_times = [
            lap_times[lap_number - 1]
            for lap_number in expected_laps
            if lap_number <= feature.lap_number
        ]

        expected_best = min(eligible_times)

        assert feature.personal_best_so_far == expected_best

        assert feature.delta_to_personal_best == pytest.approx(
            feature.current_lap_time_seconds - expected_best
        )


@pytest.mark.parametrize("cutoff", range(2, 13))
def test_future_fastest_lap_does_not_rewrite_personal_best(
    cutoff: int,
) -> None:
    records = _make_complete_history(cutoff)

    generator = RacePaceFeatureGenerator()

    original = generator.generate_features(records)

    future_record = _make_record(
        lap_number=cutoff + 1,
        lap_time_seconds=10.0,
    )

    extended = generator.generate_features([*records, future_record])

    assert extended[:-1] == original

    assert extended[-1].personal_best_so_far == 10.0
    assert extended[-1].delta_to_personal_best == 0.0

    assert all(feature.personal_best_so_far > 10.0 for feature in extended[:-1])


def _training_index(
    records: list[CanonicalLapRecord],
    generator: RacePaceFeatureGenerator,
) -> dict[LapKey, RacePaceTrainingRecord]:
    return {_feature_key(row.features): row for row in generator.generate_training_records(records)}


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize("target_time", [20.0, 2000.0])
def test_target_time_mutation_preserves_predictors(
    cutoff: int,
    target_time: float,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original = _training_index(records, generator)

    modified = [
        (
            record.model_copy(update={"lap_time_seconds": target_time})
            if record.lap_number == cutoff + 1
            else record
        )
        for record in records
    ]

    actual = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    assert len(original) == 11
    assert set(actual) == set(original)

    assert actual[key].features == original[key].features

    assert actual[key].target.target_lap_time_seconds == target_time

    assert actual[key].target != original[key].target

    for earlier_key, row in original.items():
        if row.features.lap_number < cutoff:
            assert actual[earlier_key] == row

    assert _historical_features(
        modified,
        cutoff,
        generator,
    ) == _historical_features(
        records,
        cutoff,
        generator,
    )


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize("target_position", [1, 20, None])
def test_target_position_mutation_preserves_training_record(
    cutoff: int,
    target_position: int | None,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original = _training_index(records, generator)

    modified = [
        (
            record.model_copy(update={"position": target_position})
            if record.lap_number == cutoff + 1
            else record
        )
        for record in records
    ]

    actual = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    assert set(actual) == set(original)
    assert actual[key] == original[key]

    for earlier_key, row in original.items():
        if row.features.lap_number < cutoff:
            assert actual[earlier_key] == row

    target_feature = next(
        feature
        for feature in generator.generate_features(modified)
        if feature.lap_number == cutoff + 1
    )

    assert target_feature.current_position == target_position


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
def test_target_provenance_mutation_preserves_predictors(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original = _training_index(records, generator)

    new_retrieval_time = datetime(2025, 1, 1, tzinfo=UTC)

    modified = [
        (
            record.model_copy(
                update={
                    "source": "alternative",
                    "source_record_id": "modified-target",
                    "retrieved_at": new_retrieval_time,
                }
            )
            if record.lap_number == cutoff + 1
            else record
        )
        for record in records
    ]

    actual = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    assert set(actual) == set(original)
    assert actual[key].features == original[key].features

    target = actual[key].target

    assert target.source == "alternative"
    assert target.source_record_id == "modified-target"
    assert target.retrieved_at == new_retrieval_time

    assert target.target_lap_time_seconds == original[key].target.target_lap_time_seconds

    assert target != original[key].target


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize(
    "invalid_target_time",
    [
        None,
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_target_removes_pair_not_predictors(
    cutoff: int,
    invalid_target_time: float | None,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original = _training_index(records, generator)

    modified = [
        (
            record.model_copy(update={"lap_time_seconds": invalid_target_time})
            if record.lap_number == cutoff + 1
            else record
        )
        for record in records
    ]

    actual = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    target_key = (
        2024,
        4,
        "max_verstappen",
        cutoff + 1,
    )

    assert key in original
    assert key not in actual
    assert target_key not in actual

    assert set(actual) == (set(original) - {key, target_key})

    assert _historical_features(
        modified,
        cutoff,
        generator,
    ) == _historical_features(
        records,
        cutoff,
        generator,
    )

    for earlier_key, row in original.items():
        if row.features.lap_number < cutoff:
            assert actual[earlier_key] == row


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize(
    "future_flag",
    [
        QualityFlag.MISSING,
        QualityFlag.SUSPECT,
        QualityFlag.CONFLICTING,
        QualityFlag.DERIVED,
        QualityFlag.INTERPOLATED,
        QualityFlag.UNAVAILABLE,
    ],
)
def test_rejected_target_quality_preserves_predictors(
    cutoff: int,
    future_flag: QualityFlag,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original = _training_index(records, generator)

    modified = [
        (
            record.model_copy(update={"quality_flag": future_flag})
            if record.lap_number == cutoff + 1
            else record
        )
        for record in records
    ]

    actual = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    target_key = (
        2024,
        4,
        "max_verstappen",
        cutoff + 1,
    )

    assert key in original
    assert key not in actual

    assert set(actual) == (set(original) - {key, target_key})

    assert _historical_features(
        modified,
        cutoff,
        generator,
    ) == _historical_features(
        records,
        cutoff,
        generator,
    )

    for earlier_key, row in original.items():
        if row.features.lap_number < cutoff:
            assert actual[earlier_key] == row


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize(
    "duplicate_source",
    ["synthetic", "alternative"],
)
def test_duplicate_target_removes_pair_not_predictors(
    cutoff: int,
    duplicate_source: str,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original = _training_index(records, generator)

    duplicate = _make_record(
        lap_number=cutoff + 1,
        lap_time_seconds=20.0,
        source=duplicate_source,
    )

    modified = [*records, duplicate]

    actual = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    target_key = (
        2024,
        4,
        "max_verstappen",
        cutoff + 1,
    )

    assert key in original
    assert key not in actual

    assert set(actual) == (set(original) - {key, target_key})

    assert _historical_features(
        modified,
        cutoff,
        generator,
    ) == _historical_features(
        records,
        cutoff,
        generator,
    )

    for earlier_key, row in original.items():
        if row.features.lap_number < cutoff:
            assert actual[earlier_key] == row


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
def test_removed_target_preserves_inference_features(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original = _training_index(records, generator)

    modified = [record for record in records if record.lap_number != cutoff + 1]

    actual = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    target_key = (
        2024,
        4,
        "max_verstappen",
        cutoff + 1,
    )

    assert key in original
    assert key not in actual

    assert set(actual) == (set(original) - {key, target_key})

    assert _historical_features(
        modified,
        cutoff,
        generator,
    ) == _historical_features(
        records,
        cutoff,
        generator,
    )

    for earlier_key, row in original.items():
        if row.features.lap_number < cutoff:
            assert actual[earlier_key] == row


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
@pytest.mark.parametrize("accept_derived", [False, True])
def test_target_quality_policy_independence(
    cutoff: int,
    accept_derived: bool,
) -> None:
    records = _make_complete_history()

    accepted_flags = (
        (QualityFlag.VALID, QualityFlag.DERIVED) if accept_derived else (QualityFlag.VALID,)
    )

    config = ModelingReadinessConfig(accepted_quality_flags=accepted_flags)

    generator = RacePaceFeatureGenerator(config)

    original = _training_index(records, generator)

    modified = [
        (
            record.model_copy(update={"quality_flag": QualityFlag.DERIVED})
            if record.lap_number == cutoff + 1
            else record
        )
        for record in records
    ]

    actual = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    target_key = (
        2024,
        4,
        "max_verstappen",
        cutoff + 1,
    )

    assert key in original

    assert _historical_features(
        modified,
        cutoff,
        generator,
    ) == _historical_features(
        records,
        cutoff,
        generator,
    )

    if accept_derived:
        assert set(actual) == set(original)

        assert actual[key].features == original[key].features

        assert actual[key].target.quality_flag == QualityFlag.DERIVED

        assert (
            actual[key].target.target_lap_time_seconds
            == original[key].target.target_lap_time_seconds
        )
    else:
        assert key not in actual

        assert set(actual) == (set(original) - {key, target_key})

    for earlier_key, row in original.items():
        if row.features.lap_number < cutoff:
            assert actual[earlier_key] == row


@pytest.mark.parametrize("cutoff", range(1, 11))
def test_observations_after_target_preserve_training_record(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original = _training_index(records, generator)

    modified = [
        (
            record.model_copy(
                update={
                    "lap_time_seconds": 20.0,
                    "position": 20,
                    "quality_flag": QualityFlag.SUSPECT,
                }
            )
            if record.lap_number > cutoff + 1
            else record
        )
        for record in records
    ]

    actual = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    assert key in actual
    assert actual[key] == original[key]

    expected_keys = {
        earlier_key for earlier_key, row in original.items() if row.features.lap_number <= cutoff
    }

    assert set(actual) == expected_keys

    for earlier_key in expected_keys:
        assert actual[earlier_key] == original[earlier_key]


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 12])
def test_appended_target_creates_pair_without_rewriting_history(
    cutoff: int,
) -> None:
    records = _make_complete_history(cutoff)

    generator = RacePaceFeatureGenerator()

    original_features = generator.generate_features(records)

    original_training = _training_index(records, generator)

    target = _make_record(
        lap_number=cutoff + 1,
        lap_time_seconds=20.0,
        position=1,
    )

    extended = [*records, target]

    actual_features = generator.generate_features(extended)

    actual_training = _training_index(extended, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    assert len(original_training) == cutoff - 1
    assert len(actual_training) == cutoff

    assert key not in original_training
    assert key in actual_training

    assert actual_features[:-1] == original_features

    assert actual_training[key].features == original_features[-1]

    assert actual_training[key].target.target_lap_number == cutoff + 1

    assert actual_training[key].target.target_lap_time_seconds == 20.0

    for earlier_key, row in original_training.items():
        assert actual_training[earlier_key] == row


@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
def test_target_becomes_predictor_only_after_completion(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original_features = generator.generate_features(records)

    original_training = _training_index(records, generator)

    modified = [
        (
            record.model_copy(update={"lap_time_seconds": 20.0})
            if record.lap_number == cutoff + 1
            else record
        )
        for record in records
    ]

    actual_features = generator.generate_features(modified)

    actual_training = _training_index(modified, generator)

    key = (2024, 4, "max_verstappen", cutoff)

    assert actual_features[:cutoff] == (original_features[:cutoff])

    assert actual_training[key].features == original_training[key].features

    assert actual_training[key].target.target_lap_time_seconds == 20.0

    completed_target = actual_features[cutoff]

    assert completed_target.lap_number == cutoff + 1
    assert completed_target.current_lap_time_seconds == 20.0
    assert completed_target.personal_best_so_far == 20.0
    assert completed_target.delta_to_personal_best == 0.0

    if cutoff < 11:
        next_key = (
            2024,
            4,
            "max_verstappen",
            cutoff + 1,
        )

        assert actual_training[next_key].features == completed_target

        assert actual_training[next_key].features != original_training[next_key].features

        assert actual_training[next_key].target == original_training[next_key].target


@pytest.mark.parametrize(
    ("season", "race_round", "driver_id"),
    [
        (2024, 4, "lando_norris"),
        (2024, 5, "max_verstappen"),
        (2025, 4, "max_verstappen"),
        (2025, 5, "lando_norris"),
    ],
)
@pytest.mark.parametrize("lap_time", [20.0, 2000.0])
def test_unrelated_group_cannot_contaminate_features(
    season: int,
    race_round: int,
    driver_id: str,
    lap_time: float,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = generator.generate_features(records)

    unrelated = [
        _make_record(
            season=season,
            race_round=race_round,
            driver_id=driver_id,
            lap_number=lap,
            lap_time_seconds=lap_time,
            position=20,
        )
        for lap in range(1, 13)
    ]

    combined = [*records, *unrelated]

    actual = [
        feature
        for feature in generator.generate_features(combined)
        if (
            feature.season,
            feature.round,
            feature.driver_id,
        )
        == (2024, 4, "max_verstappen")
    ]

    assert len(actual) == 12
    assert actual == expected

    assert len(generator.generate_features(combined)) == 24


@pytest.mark.parametrize(
    ("season", "race_round", "driver_id"),
    [
        (2024, 4, "lando_norris"),
        (2024, 5, "max_verstappen"),
        (2025, 4, "max_verstappen"),
        (2025, 5, "lando_norris"),
    ],
)
@pytest.mark.parametrize("lap_time", [20.0, 2000.0])
def test_unrelated_group_cannot_contaminate_targets(
    season: int,
    race_round: int,
    driver_id: str,
    lap_time: float,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected = _training_index(records, generator)

    unrelated = [
        _make_record(
            season=season,
            race_round=race_round,
            driver_id=driver_id,
            lap_number=lap,
            lap_time_seconds=lap_time,
        )
        for lap in range(1, 13)
    ]

    combined = [*records, *unrelated]

    actual = _training_index(combined, generator)

    assert len(actual) == 22

    for key, row in expected.items():
        assert actual[key] == row


@pytest.mark.parametrize(
    ("season", "race_round", "driver_id"),
    [
        (2024, 4, "lando_norris"),
        (2024, 5, "max_verstappen"),
        (2025, 4, "max_verstappen"),
        (2025, 5, "lando_norris"),
    ],
)
@pytest.mark.parametrize("cutoff", [1, 3, 5, 8, 11])
def test_unrelated_group_cannot_supply_missing_target(
    season: int,
    race_round: int,
    driver_id: str,
    cutoff: int,
) -> None:
    records = _make_complete_history(cutoff)

    generator = RacePaceFeatureGenerator()

    expected = _training_index(records, generator)

    unrelated_target = _make_record(
        season=season,
        race_round=race_round,
        driver_id=driver_id,
        lap_number=cutoff + 1,
        lap_time_seconds=20.0,
    )

    combined = [*records, unrelated_target]

    actual = _training_index(combined, generator)

    terminal_key = (
        2024,
        4,
        "max_verstappen",
        cutoff,
    )

    assert terminal_key not in actual
    assert actual == expected

    assert len(generator.generate_features(combined)) == cutoff + 1


@pytest.mark.parametrize(
    ("season", "race_round", "driver_id"),
    [
        (2024, 4, "lando_norris"),
        (2024, 5, "max_verstappen"),
        (2025, 4, "max_verstappen"),
    ],
)
@pytest.mark.parametrize(
    "contamination",
    [
        "duplicate",
        "missing_time",
        "invalid_time",
        "rejected_quality",
        "missing_lap",
    ],
)
def test_unrelated_group_quality_cannot_break_history(
    season: int,
    race_round: int,
    driver_id: str,
    contamination: str,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    expected_features = generator.generate_features(records)

    expected_training = _training_index(records, generator)

    unrelated = [
        _make_record(
            season=season,
            race_round=race_round,
            driver_id=driver_id,
            lap_number=lap,
            lap_time_seconds=50.0,
        )
        for lap in range(1, 13)
    ]

    if contamination == "duplicate":
        unrelated.append(unrelated[4])

    elif contamination == "missing_time":
        unrelated[4] = unrelated[4].model_copy(update={"lap_time_seconds": None})

    elif contamination == "invalid_time":
        unrelated[4] = unrelated[4].model_copy(update={"lap_time_seconds": float("inf")})

    elif contamination == "rejected_quality":
        unrelated[4] = unrelated[4].model_copy(update={"quality_flag": QualityFlag.SUSPECT})

    elif contamination == "missing_lap":
        del unrelated[4]

    combined = [*records, *unrelated]

    actual_features = [
        feature
        for feature in generator.generate_features(combined)
        if (
            feature.season,
            feature.round,
            feature.driver_id,
        )
        == (2024, 4, "max_verstappen")
    ]

    actual_training = _training_index(combined, generator)

    assert actual_features == expected_features

    for key, row in expected_training.items():
        assert actual_training[key] == row


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_interleaved_groups_preserve_independent_history(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    unrelated = [
        _make_record(
            driver_id="lando_norris",
            lap_number=lap,
            lap_time_seconds=40.0,
            position=1,
        )
        for lap in range(1, 13)
    ]

    combined: list[CanonicalLapRecord] = []

    for first, second in zip(
        records,
        unrelated,
        strict=True,
    ):
        combined.extend([second, first])

    expected = {
        _feature_key(feature): feature
        for feature in generator.generate_features(records)
        if feature.lap_number <= cutoff
    }

    actual = {
        _feature_key(feature): feature
        for feature in generator.generate_features(combined)
        if feature.driver_id == "max_verstappen" and feature.lap_number <= cutoff
    }

    assert len(actual) == cutoff
    assert actual == expected


def test_numeric_predictor_allowlist_exact_contract() -> None:
    expected = (
        "lap_number",
        "current_lap_time_seconds",
        "previous_lap_time_seconds",
        "lap_time_delta_seconds",
        "rolling_mean_3",
        "rolling_mean_5",
        "rolling_median_5",
        "rolling_std_5",
        "personal_best_so_far",
        "delta_to_personal_best",
        "current_position",
        "previous_position",
        "positions_gained",
        "consecutive_history_laps",
    )

    assert RACE_PACE_NUMERIC_FEATURE_COLUMNS == expected


def test_numeric_predictor_allowlist_has_unique_columns() -> None:
    columns = RACE_PACE_NUMERIC_FEATURE_COLUMNS

    assert len(columns) == 14
    assert len(set(columns)) == 14


def test_numeric_predictor_columns_exist_in_feature_schema() -> None:
    feature_fields = set(RacePaceFeatureRecord.model_fields)

    assert set(RACE_PACE_NUMERIC_FEATURE_COLUMNS).issubset(feature_fields)


@pytest.mark.parametrize(
    "forbidden_column",
    [
        "target",
        "target_lap_number",
        "target_lap_time_seconds",
        "next_lap_time_seconds",
        "next_lap_position",
        "final_position",
        "total_completed_laps",
        "race_mean_lap_time",
        "race_median_lap_time",
        "race_fastest_lap_time",
        "race_anomaly_count",
        "is_lap_time_anomaly",
        "source",
        "source_record_id",
        "retrieved_at",
        "quality_flag",
        "feature_schema_version",
        "season",
        "round",
        "driver_id",
    ],
)
def test_forbidden_columns_excluded_from_numeric_predictors(
    forbidden_column: str,
) -> None:
    assert forbidden_column not in RACE_PACE_NUMERIC_FEATURE_COLUMNS


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_allowlisted_predictors_match_causal_prefix(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    full_features = generator.generate_features(records)

    prefix = [record for record in records if record.lap_number <= cutoff]

    prefix_features = generator.generate_features(prefix)

    full_payload = full_features[cutoff - 1].model_dump()

    prefix_payload = prefix_features[-1].model_dump()

    full_predictors = {column: full_payload[column] for column in RACE_PACE_NUMERIC_FEATURE_COLUMNS}

    prefix_predictors = {
        column: prefix_payload[column] for column in RACE_PACE_NUMERIC_FEATURE_COLUMNS
    }

    assert len(full_predictors) == 14
    assert full_predictors == prefix_predictors


@pytest.mark.parametrize("cutoff", range(1, 12))
def test_allowlisted_training_predictors_exclude_target(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    original = _training_index(records, generator)

    modified = [
        (
            record.model_copy(update={"lap_time_seconds": 20.0})
            if record.lap_number == cutoff + 1
            else record
        )
        for record in records
    ]

    actual = _training_index(modified, generator)

    key = (
        2024,
        4,
        "max_verstappen",
        cutoff,
    )

    original_payload = original[key].features.model_dump()

    actual_payload = actual[key].features.model_dump()

    original_predictors = {
        column: original_payload[column] for column in RACE_PACE_NUMERIC_FEATURE_COLUMNS
    }

    actual_predictors = {
        column: actual_payload[column] for column in RACE_PACE_NUMERIC_FEATURE_COLUMNS
    }

    assert len(actual_predictors) == 14
    assert actual_predictors == original_predictors

    assert actual[key].target.target_lap_time_seconds == 20.0

    assert actual[key].target != original[key].target

    assert "target_lap_time_seconds" not in actual_predictors


@pytest.mark.parametrize("cutoff", range(1, 13))
def test_allowlisted_predictors_are_numeric_or_missing(
    cutoff: int,
) -> None:
    records = _make_complete_history()

    generator = RacePaceFeatureGenerator()

    feature = generator.generate_features(records)[cutoff - 1]

    payload = feature.model_dump()

    predictors = {column: payload[column] for column in RACE_PACE_NUMERIC_FEATURE_COLUMNS}

    assert len(predictors) == 14

    for value in predictors.values():
        assert value is None or type(value) in (int, float)
