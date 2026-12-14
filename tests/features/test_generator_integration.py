from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import pairwise

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.readiness import (
    ModelingReadinessAnalyzer,
    ModelingReadinessConfig,
    ModelingReadinessReport,
    PairRejectionReason,
)
from f1_rsai.features.schemas import RacePaceFeatureRecord
from f1_rsai.features.temporal import RacePaceFeatureGenerator

LapKey = tuple[int, int, str, int]

RaceDriverKey = tuple[int, int, str]

TransitionKey = tuple[int, int, str, int, int]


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


def _lap_key(
    record: CanonicalLapRecord | RacePaceFeatureRecord,
) -> LapKey:
    return (
        record.season,
        record.round,
        record.driver_id,
        record.lap_number,
    )


def _reference_eligible_observations(
    records: list[CanonicalLapRecord],
    config: ModelingReadinessConfig,
) -> dict[LapKey, CanonicalLapRecord]:
    """Calculate eligibility independently of production helpers."""

    grouped: dict[
        LapKey,
        list[CanonicalLapRecord],
    ] = defaultdict(list)

    for record in records:
        grouped[_lap_key(record)].append(record)

    eligible: dict[LapKey, CanonicalLapRecord] = {}

    for key, observations in grouped.items():
        if len(observations) != 1:
            continue

        record = observations[0]

        lap_time = record.lap_time_seconds

        if lap_time is None:
            continue

        if not math.isfinite(lap_time):
            continue

        if lap_time <= 0:
            continue

        if record.quality_flag not in config.accepted_quality_flags:
            continue

        eligible[key] = record

    return eligible


def _assert_readiness_transition_partition(
    records: list[CanonicalLapRecord],
    eligible: dict[LapKey, CanonicalLapRecord],
    readiness: ModelingReadinessReport,
    training_transitions: set[TransitionKey],
) -> None:
    """Reconcile candidate, eligible, and rejected transition identities."""

    group_laps: dict[RaceDriverKey, set[int]] = defaultdict(set)

    group_record_counts: Counter[RaceDriverKey] = Counter()

    for record in records:
        group_key = (
            record.season,
            record.round,
            record.driver_id,
        )

        group_laps[group_key].add(record.lap_number)

        group_record_counts[group_key] += 1

    expected_candidates: set[TransitionKey] = set()

    terminal_keys: set[LapKey] = set()

    for group_key, lap_numbers in group_laps.items():
        ordered_laps = sorted(lap_numbers)

        terminal_keys.add((*group_key, ordered_laps[-1]))

        for current_lap, target_lap in pairwise(ordered_laps):
            expected_candidates.add((*group_key, current_lap, target_lap))

    expected_eligible: set[TransitionKey] = set()

    for transition in expected_candidates:
        season, race_round, driver_id, current_lap, target_lap = transition

        current_key = (
            season,
            race_round,
            driver_id,
            current_lap,
        )

        target_key = (
            season,
            race_round,
            driver_id,
            target_lap,
        )

        if target_lap == current_lap + 1 and current_key in eligible and target_key in eligible:
            expected_eligible.add(transition)

    expected_rejected = expected_candidates - expected_eligible

    reported_rejected_list = [
        (
            pair.season,
            pair.round,
            pair.driver_id,
            pair.current_lap_number,
            pair.target_lap_number,
        )
        for pair in readiness.rejected_pairs
    ]

    reported_rejected = set(reported_rejected_list)

    assert len(reported_rejected_list) == len(reported_rejected)

    assert training_transitions == expected_eligible

    assert reported_rejected == expected_rejected

    assert training_transitions.isdisjoint(reported_rejected)

    assert training_transitions | reported_rejected == expected_candidates

    summary = readiness.pair_eligibility

    assert summary.candidate_pairs == len(expected_candidates)

    assert summary.eligible_pairs == len(expected_eligible)

    assert summary.rejected_pairs == len(expected_rejected)

    expected_percentage = (
        len(expected_eligible) / len(expected_candidates) * 100.0 if expected_candidates else 0.0
    )

    assert summary.eligible_pair_percentage == pytest.approx(expected_percentage)

    assert readiness.race_driver_groups == len(group_laps)

    assert readiness.unique_races == len(
        {(season, race_round) for season, race_round, _ in group_laps}
    )

    assert readiness.terminal_lap_keys == len(terminal_keys)

    training_current_keys = {
        (
            season,
            race_round,
            driver_id,
            current_lap,
        )
        for season, race_round, driver_id, current_lap, _ in training_transitions
    }

    assert terminal_keys.isdisjoint(training_current_keys)

    assert readiness.unique_lap_keys == sum(len(lap_numbers) for lap_numbers in group_laps.values())

    assert readiness.excess_duplicate_records == (len(records) - readiness.unique_lap_keys)

    actual_reason_counts: Counter[PairRejectionReason] = Counter()

    for pair in readiness.rejected_pairs:
        assert pair.reasons

        assert len(pair.reasons) == len(set(pair.reasons))

        actual_reason_counts.update(pair.reasons)

    assert readiness.rejection_reason_counts == {
        reason: actual_reason_counts[reason] for reason in PairRejectionReason
    }

    candidate_counts: Counter[RaceDriverKey] = Counter(
        (season, race_round, driver_id)
        for season, race_round, driver_id, _, _ in expected_candidates
    )

    eligible_counts: Counter[RaceDriverKey] = Counter(
        (season, race_round, driver_id)
        for season, race_round, driver_id, _, _ in training_transitions
    )

    rejected_counts: Counter[RaceDriverKey] = Counter(
        (season, race_round, driver_id) for season, race_round, driver_id, _, _ in reported_rejected
    )

    driver_summary_keys = [
        (
            driver.season,
            driver.round,
            driver.driver_id,
        )
        for driver in readiness.driver_readiness
    ]

    assert driver_summary_keys == sorted(group_laps)

    for driver in readiness.driver_readiness:
        group_key = (
            driver.season,
            driver.round,
            driver.driver_id,
        )

        lap_numbers = group_laps[group_key]

        assert driver.total_records == group_record_counts[group_key]

        assert driver.unique_laps == len(lap_numbers)

        assert driver.first_lap == min(lap_numbers)

        assert driver.last_lap == max(lap_numbers)

        driver_summary = driver.pair_eligibility

        assert driver_summary.candidate_pairs == candidate_counts[group_key]

        assert driver_summary.eligible_pairs == eligible_counts[group_key]

        assert driver_summary.rejected_pairs == rejected_counts[group_key]

        assert driver_summary.candidate_pairs == (
            driver_summary.eligible_pairs + driver_summary.rejected_pairs
        )

        driver_percentage = (
            eligible_counts[group_key] / candidate_counts[group_key] * 100.0
            if candidate_counts[group_key]
            else 0.0
        )

        assert driver_summary.eligible_pair_percentage == pytest.approx(driver_percentage)

    assert sum(candidate_counts.values()) == summary.candidate_pairs

    assert sum(eligible_counts.values()) == summary.eligible_pairs

    assert sum(rejected_counts.values()) == summary.rejected_pairs


def _assert_component_consistency(
    records: list[CanonicalLapRecord],
    config: ModelingReadinessConfig | None = None,
) -> None:
    policy = config if config is not None else ModelingReadinessConfig()

    original_payloads = [record.model_dump_json() for record in records]

    analyzer = ModelingReadinessAnalyzer(policy)
    generator = RacePaceFeatureGenerator(policy)

    readiness = analyzer.analyze(records)
    features = generator.generate_features(records)
    training = generator.generate_training_records(records)

    eligible = _reference_eligible_observations(
        records,
        policy,
    )

    expected_training_keys = {
        key
        for key in eligible
        if (
            key[0],
            key[1],
            key[2],
            key[3] + 1,
        )
        in eligible
    }

    feature_index = {_lap_key(feature): feature for feature in features}

    training_keys = [_lap_key(row.features) for row in training]

    training_transitions: set[TransitionKey] = {
        (
            row.features.season,
            row.features.round,
            row.features.driver_id,
            row.features.lap_number,
            row.target.target_lap_number,
        )
        for row in training
    }

    assert len(training_transitions) == len(training)

    _assert_readiness_transition_partition(
        records=records,
        eligible=eligible,
        readiness=readiness,
        training_transitions=training_transitions,
    )

    assert readiness.total_records == len(records)

    assert readiness.unique_lap_keys == len({_lap_key(record) for record in records})

    assert readiness.unique_lap_keys + readiness.excess_duplicate_records == len(records)

    assert (
        readiness.pair_eligibility.candidate_pairs
        == readiness.unique_lap_keys - readiness.terminal_lap_keys
    )

    assert (
        readiness.pair_eligibility.candidate_pairs
        == readiness.pair_eligibility.eligible_pairs + readiness.pair_eligibility.rejected_pairs
    )

    assert readiness.pair_eligibility.eligible_pairs == len(training) == len(expected_training_keys)

    assert len(features) == len(feature_index)

    assert set(feature_index) == set(eligible)

    assert len(training_keys) == len(set(training_keys))

    assert set(training_keys) == expected_training_keys

    assert list(feature_index) == sorted(feature_index)

    assert training_keys == sorted(training_keys)

    for key, feature in feature_index.items():
        expected = eligible[key]

        assert feature.current_lap_time_seconds == expected.lap_time_seconds

        assert feature.current_position == expected.position
        assert feature.source == expected.source

        assert feature.source_record_id == expected.source_record_id

        assert feature.retrieved_at == expected.retrieved_at
        assert feature.quality_flag == expected.quality_flag

    for row in training:
        key = _lap_key(row.features)

        target_key = (
            key[0],
            key[1],
            key[2],
            key[3] + 1,
        )

        expected_target = eligible[target_key]

        assert row.features == feature_index[key]

        assert row.target.season == expected_target.season
        assert row.target.round == expected_target.round

        assert row.target.driver_id == expected_target.driver_id

        assert row.target.target_lap_number == expected_target.lap_number

        assert row.target.target_lap_time_seconds == expected_target.lap_time_seconds

        assert row.target.source == expected_target.source

        assert row.target.source_record_id == expected_target.source_record_id

        assert row.target.retrieved_at == expected_target.retrieved_at

        assert row.target.quality_flag == expected_target.quality_flag

    reversed_records = list(reversed(records))

    assert analyzer.analyze(reversed_records) == readiness

    assert generator.generate_features(reversed_records) == features

    assert generator.generate_training_records(reversed_records) == training

    assert [record.model_dump_json() for record in records] == original_payloads


def test_empty_dataset_consistency() -> None:
    _assert_component_consistency([])


def test_single_observation_consistency() -> None:
    _assert_component_consistency([_make_record()])


@pytest.mark.parametrize("lap_count", [2, 3, 5, 10, 53])
def test_complete_driver_history_consistency(
    lap_count: int,
) -> None:
    records = [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=100.0 - lap_number / 10,
        )
        for lap_number in range(1, lap_count + 1)
    ]

    _assert_component_consistency(records)


@pytest.mark.parametrize(
    "lap_numbers",
    [
        (1, 3),
        (1, 2, 4, 5),
        (1, 3, 5, 7),
        (10, 11, 15, 16, 17),
    ],
)
def test_missing_lap_consistency(
    lap_numbers: tuple[int, ...],
) -> None:
    records = [_make_record(lap_number=lap_number) for lap_number in lap_numbers]

    _assert_component_consistency(records)


@pytest.mark.parametrize("missing_lap", [1, 2, 3])
def test_missing_time_consistency(
    missing_lap: int,
) -> None:
    records = [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=(None if lap_number == missing_lap else 95.0),
        )
        for lap_number in (1, 2, 3)
    ]

    _assert_component_consistency(records)


@pytest.mark.parametrize("invalid_lap", [1, 2, 3])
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
def test_invalid_time_consistency(
    invalid_lap: int,
    invalid_time: float,
) -> None:
    records = [_make_record(lap_number=lap_number) for lap_number in (1, 2, 3)]

    records[invalid_lap - 1] = records[invalid_lap - 1].model_copy(
        update={"lap_time_seconds": invalid_time}
    )

    _assert_component_consistency(records)


@pytest.mark.parametrize("duplicate_lap", [1, 2, 3])
@pytest.mark.parametrize(
    "duplicate_source",
    ["synthetic", "alternative"],
)
def test_duplicate_consistency(
    duplicate_lap: int,
    duplicate_source: str,
) -> None:
    records = [_make_record(lap_number=lap_number) for lap_number in (1, 2, 3)]

    records.append(
        _make_record(
            lap_number=duplicate_lap,
            lap_time_seconds=80.0,
            source=duplicate_source,
        )
    )

    _assert_component_consistency(records)


@pytest.mark.parametrize("rejected_lap", [1, 2, 3])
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
def test_default_quality_policy_consistency(
    rejected_lap: int,
    quality_flag: QualityFlag,
) -> None:
    records = [
        _make_record(
            lap_number=lap_number,
            quality_flag=(quality_flag if lap_number == rejected_lap else QualityFlag.VALID),
        )
        for lap_number in (1, 2, 3)
    ]

    _assert_component_consistency(records)


@pytest.mark.parametrize(
    "accepted_flags",
    [
        (QualityFlag.VALID,),
        (QualityFlag.VALID, QualityFlag.DERIVED),
        (QualityFlag.DERIVED,),
        (QualityFlag.SUSPECT,),
        tuple(QualityFlag),
    ],
)
def test_custom_quality_policy_consistency(
    accepted_flags: tuple[QualityFlag, ...],
) -> None:
    config = ModelingReadinessConfig(accepted_quality_flags=accepted_flags)

    flags = [
        QualityFlag.VALID,
        QualityFlag.DERIVED,
        QualityFlag.DERIVED,
        QualityFlag.SUSPECT,
        QualityFlag.SUSPECT,
        QualityFlag.VALID,
    ]

    records = [
        _make_record(
            lap_number=lap_number,
            quality_flag=quality_flag,
        )
        for lap_number, quality_flag in enumerate(
            flags,
            start=1,
        )
    ]

    _assert_component_consistency(records, config)


def test_missing_position_consistency() -> None:
    records = [
        _make_record(
            lap_number=lap_number,
            position=(None if lap_number % 2 == 0 else 1),
        )
        for lap_number in range(1, 7)
    ]

    _assert_component_consistency(records)


def test_entirely_ineligible_dataset_consistency() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=None),
        _make_record(
            lap_number=2,
            quality_flag=QualityFlag.SUSPECT,
        ),
        _make_record(lap_number=3),
        _make_record(lap_number=3),
    ]

    _assert_component_consistency(records)


def test_multiple_race_driver_groups_consistency() -> None:
    records = [
        _make_record(
            season=season,
            race_round=race_round,
            driver_id=driver_id,
            lap_number=lap_number,
            lap_time_seconds=100.0 - lap_number,
        )
        for season in (2024, 2025)
        for race_round in (4, 5)
        for driver_id in (
            "max_verstappen",
            "lando_norris",
        )
        for lap_number in range(1, 7)
    ]

    _assert_component_consistency(records)


def test_long_lap_time_consistency() -> None:
    records = [
        _make_record(lap_number=1, lap_time_seconds=95.0),
        _make_record(
            lap_number=2,
            lap_time_seconds=1714.647,
        ),
        _make_record(lap_number=3, lap_time_seconds=96.0),
    ]

    _assert_component_consistency(records)


def _make_mixed_dataset() -> list[CanonicalLapRecord]:
    records = [
        _make_record(
            season=season,
            race_round=race_round,
            driver_id=driver_id,
            lap_number=lap_number,
            lap_time_seconds=(None if lap_number == 3 else 100.0 - lap_number),
            position=(None if lap_number == 4 else 1),
            quality_flag=(QualityFlag.DERIVED if lap_number == 6 else QualityFlag.VALID),
        )
        for season in (2024, 2025)
        for race_round in (4, 5)
        for driver_id in (
            "max_verstappen",
            "lando_norris",
        )
        for lap_number in (1, 2, 3, 4, 6, 7, 8)
    ]

    records.append(
        _make_record(
            lap_number=7,
            lap_time_seconds=80.0,
            source="alternative",
        )
    )

    return records


def test_mixed_dataset_default_policy() -> None:
    _assert_component_consistency(_make_mixed_dataset())


def test_mixed_dataset_custom_policy() -> None:
    config = ModelingReadinessConfig(
        accepted_quality_flags=(
            QualityFlag.VALID,
            QualityFlag.DERIVED,
        )
    )

    _assert_component_consistency(
        _make_mixed_dataset(),
        config,
    )


@pytest.mark.parametrize("seed", range(10))
def test_randomized_mixed_dataset_consistency(
    seed: int,
) -> None:
    records = _make_mixed_dataset()

    random.Random(seed).shuffle(records)

    _assert_component_consistency(records)
