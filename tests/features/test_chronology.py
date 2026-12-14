from __future__ import annotations

from collections import Counter
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from itertools import permutations

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.chronology import (
    LapObservationGroup,
    RaceDriverObservationGroup,
    group_chronological_observations,
)
from f1_rsai.features.eligibility import (
    ObservationRejectionReason,
    evaluate_observation,
    is_observation_eligible,
)
from f1_rsai.features.readiness import ModelingReadinessAnalyzer


def _make_record(
    *,
    season: int = 2024,
    race_round: int = 4,
    driver_id: str = "max_verstappen",
    lap_number: int = 1,
    lap_time_seconds: float | None = 95.0,
    position: int | None = 1,
    source: str = "jolpica",
    quality_flag: QualityFlag = QualityFlag.VALID,
) -> CanonicalLapRecord:
    """Construct a canonical observation for chronology tests."""

    return CanonicalLapRecord(
        season=season,
        round=race_round,
        driver_id=driver_id,
        lap_number=lap_number,
        lap_time_seconds=lap_time_seconds,
        position=position,
        source=source,
        source_record_id=(f"{season}:{race_round}:{driver_id}:{lap_number}"),
        retrieved_at=datetime(
            2024,
            4,
            7,
            12,
            0,
            tzinfo=UTC,
        ),
        quality_flag=quality_flag,
    )


def test_empty_input() -> None:
    assert group_chronological_observations([]) == ()


def test_single_observation() -> None:
    record = _make_record()

    groups = group_chronological_observations([record])

    assert len(groups) == 1

    group = groups[0]

    assert group.season == 2024
    assert group.round == 4
    assert group.driver_id == "max_verstappen"
    assert len(group.laps) == 1

    lap = group.laps[0]

    assert lap.lap_number == 1
    assert lap.observations == (record,)


def test_return_container_types() -> None:
    groups = group_chronological_observations([_make_record()])

    assert isinstance(groups, tuple)
    assert isinstance(groups[0], RaceDriverObservationGroup)
    assert isinstance(groups[0].laps, tuple)
    assert isinstance(groups[0].laps[0], LapObservationGroup)
    assert isinstance(groups[0].laps[0].observations, tuple)


def test_unsorted_laps_are_ordered() -> None:
    records = [
        _make_record(lap_number=5),
        _make_record(lap_number=2),
        _make_record(lap_number=1),
        _make_record(lap_number=4),
        _make_record(lap_number=3),
    ]

    groups = group_chronological_observations(records)

    assert tuple(lap.lap_number for lap in groups[0].laps) == (1, 2, 3, 4, 5)


def test_driver_isolation() -> None:
    records = [
        _make_record(driver_id="norris", lap_number=2),
        _make_record(driver_id="max_verstappen", lap_number=1),
        _make_record(driver_id="norris", lap_number=1),
        _make_record(driver_id="max_verstappen", lap_number=2),
    ]

    groups = group_chronological_observations(records)

    assert len(groups) == 2

    assert tuple(group.driver_id for group in groups) == ("max_verstappen", "norris")

    for group in groups:
        assert tuple(lap.lap_number for lap in group.laps) == (1, 2)

        assert all(
            record.driver_id == group.driver_id for lap in group.laps for record in lap.observations
        )


def test_race_isolation() -> None:
    records = [
        _make_record(race_round=5),
        _make_record(race_round=4),
    ]

    groups = group_chronological_observations(records)

    assert len(groups) == 2

    assert tuple(group.round for group in groups) == (4, 5)


def test_season_isolation() -> None:
    records = [
        _make_record(season=2025),
        _make_record(season=2023),
        _make_record(season=2024),
    ]

    groups = group_chronological_observations(records)

    assert len(groups) == 3

    assert tuple(group.season for group in groups) == (2023, 2024, 2025)


def test_group_ordering_across_all_identity_fields() -> None:
    records = [
        _make_record(
            season=2025,
            race_round=1,
            driver_id="norris",
        ),
        _make_record(
            season=2024,
            race_round=5,
            driver_id="alonso",
        ),
        _make_record(
            season=2024,
            race_round=4,
            driver_id="norris",
        ),
        _make_record(
            season=2024,
            race_round=4,
            driver_id="alonso",
        ),
    ]

    groups = group_chronological_observations(records)

    keys = tuple((group.season, group.round, group.driver_id) for group in groups)

    assert keys == (
        (2024, 4, "alonso"),
        (2024, 4, "norris"),
        (2024, 5, "alonso"),
        (2025, 1, "norris"),
    )


def test_identical_duplicates_are_preserved() -> None:
    record = _make_record()

    groups = group_chronological_observations([record, record])

    assert len(groups) == 1
    assert len(groups[0].laps) == 1

    assert groups[0].laps[0].observations == (
        record,
        record,
    )


def test_cross_source_duplicates_are_preserved() -> None:
    first = _make_record(source="jolpica")

    second = _make_record(
        source="alternative_source",
        lap_time_seconds=96.0,
    )

    groups = group_chronological_observations([first, second])

    assert len(groups) == 1
    assert len(groups[0].laps) == 1

    assert groups[0].laps[0].observations == (
        first,
        second,
    )


def test_duplicate_observation_order_is_preserved() -> None:
    first = _make_record(lap_time_seconds=95.0)

    second = _make_record(lap_time_seconds=96.0)

    third = _make_record(lap_time_seconds=97.0)

    groups = group_chronological_observations([second, third, first])

    assert groups[0].laps[0].observations == (
        second,
        third,
        first,
    )


def test_duplicates_do_not_create_extra_logical_laps() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2),
        _make_record(lap_number=3),
    ]

    groups = group_chronological_observations(records)

    assert len(groups[0].laps) == 3

    assert tuple(len(lap.observations) for lap in groups[0].laps) == (1, 2, 1)


def test_missing_laps_are_not_synthesized() -> None:
    records = [
        _make_record(lap_number=7),
        _make_record(lap_number=1),
        _make_record(lap_number=4),
    ]

    groups = group_chronological_observations(records)

    assert tuple(lap.lap_number for lap in groups[0].laps) == (1, 4, 7)


def test_history_can_begin_after_first_lap() -> None:
    records = [
        _make_record(lap_number=8),
        _make_record(lap_number=6),
        _make_record(lap_number=7),
    ]

    groups = group_chronological_observations(records)

    assert tuple(lap.lap_number for lap in groups[0].laps) == (6, 7, 8)


def test_missing_lap_time_is_preserved() -> None:
    record = _make_record(
        lap_time_seconds=None,
    )

    groups = group_chronological_observations([record])

    assert groups[0].laps[0].observations == (record,)

    assert groups[0].laps[0].observations[0].lap_time_seconds is None


@pytest.mark.parametrize(
    "lap_time",
    [
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_lap_times_are_not_filtered(
    lap_time: float,
) -> None:
    record = _make_record().model_copy(update={"lap_time_seconds": lap_time})

    groups = group_chronological_observations([record])

    assert len(groups) == 1
    assert len(groups[0].laps) == 1
    assert len(groups[0].laps[0].observations) == 1

    assert groups[0].laps[0].observations[0] is record


@pytest.mark.parametrize(
    "quality_flag",
    tuple(QualityFlag),
)
def test_all_quality_flags_are_preserved(
    quality_flag: QualityFlag,
) -> None:
    record = _make_record(
        quality_flag=quality_flag,
    )

    groups = group_chronological_observations([record])

    assert groups[0].laps[0].observations[0].quality_flag == quality_flag


def test_missing_position_is_preserved() -> None:
    record = _make_record(position=None)

    groups = group_chronological_observations([record])

    assert groups[0].laps[0].observations[0].position is None


def test_tuple_input_is_supported() -> None:
    records = (
        _make_record(lap_number=2),
        _make_record(lap_number=1),
    )

    groups = group_chronological_observations(records)

    assert tuple(lap.lap_number for lap in groups[0].laps) == (1, 2)


def test_all_unique_input_permutations_produce_same_groups() -> None:
    records = [
        _make_record(lap_number=2),
        _make_record(lap_number=1),
        _make_record(driver_id="norris"),
        _make_record(season=2025),
    ]

    expected = group_chronological_observations(records)

    for ordering in permutations(records):
        assert group_chronological_observations(ordering) == expected


def test_duplicate_eligibility_is_order_independent() -> None:
    first = _make_record(lap_time_seconds=95.0)

    second = _make_record(lap_time_seconds=96.0)

    forward = group_chronological_observations([first, second])

    reverse = group_chronological_observations([second, first])

    forward_reasons = evaluate_observation(
        forward[0].laps[0].observations,
        (QualityFlag.VALID,),
    )

    reverse_reasons = evaluate_observation(
        reverse[0].laps[0].observations,
        (QualityFlag.VALID,),
    )

    assert forward_reasons == reverse_reasons == (ObservationRejectionReason.DUPLICATE_LAP,)


def test_lap_group_is_frozen() -> None:
    group = group_chronological_observations([_make_record()])[0].laps[0]

    with pytest.raises(FrozenInstanceError):
        group.lap_number = 2


def test_race_driver_group_is_frozen() -> None:
    group = group_chronological_observations([_make_record()])[0]

    with pytest.raises(FrozenInstanceError):
        group.driver_id = "norris"


def test_input_sequence_and_records_are_not_modified() -> None:
    records = [
        _make_record(lap_number=3),
        _make_record(lap_number=1),
        _make_record(lap_number=2),
    ]

    original_sequence = records.copy()

    original_payloads = tuple(record.model_dump_json() for record in records)

    group_chronological_observations(records)

    assert records == original_sequence

    assert tuple(record.model_dump_json() for record in records) == original_payloads


def test_all_observations_are_preserved_exactly() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2),
        _make_record(
            lap_number=4,
            lap_time_seconds=None,
        ),
        _make_record(driver_id="norris"),
        _make_record(race_round=5),
        _make_record(season=2025),
    ]

    groups = group_chronological_observations(records)

    flattened = [record for group in groups for lap in group.laps for record in lap.observations]

    assert len(flattened) == len(records)

    assert Counter(record.model_dump_json() for record in flattened) == Counter(
        record.model_dump_json() for record in records
    )


def test_observations_match_their_group_identity() -> None:
    records = [
        _make_record(lap_number=3),
        _make_record(lap_number=1),
        _make_record(driver_id="norris"),
        _make_record(race_round=5),
        _make_record(season=2025),
    ]

    groups = group_chronological_observations(records)

    for group in groups:
        for lap in group.laps:
            for record in lap.observations:
                assert (
                    record.season,
                    record.round,
                    record.driver_id,
                    record.lap_number,
                ) == (
                    group.season,
                    group.round,
                    group.driver_id,
                    lap.lap_number,
                )


def test_shared_eligibility_integration() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2),
        _make_record(
            lap_number=3,
            lap_time_seconds=None,
        ),
        _make_record(
            lap_number=4,
            quality_flag=QualityFlag.SUSPECT,
        ),
        _make_record(
            lap_number=5,
            position=None,
        ),
    ]

    groups = group_chronological_observations(records)

    eligible_laps = tuple(
        lap.lap_number
        for lap in groups[0].laps
        if is_observation_eligible(
            lap.observations,
            (QualityFlag.VALID,),
        )
    )

    assert eligible_laps == (1, 5)


def test_readiness_accounting_consistency() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2),
        _make_record(lap_number=4),
        _make_record(driver_id="norris"),
        _make_record(
            driver_id="norris",
            lap_number=2,
        ),
        _make_record(season=2025),
    ]

    groups = group_chronological_observations(records)

    report = ModelingReadinessAnalyzer().analyze(records)

    logical_laps = sum(len(group.laps) for group in groups)

    grouped_observations = sum(len(lap.observations) for group in groups for lap in group.laps)

    candidate_pairs = sum(len(group.laps) - 1 for group in groups)

    assert report.total_records == grouped_observations
    assert report.race_driver_groups == len(groups)
    assert report.unique_lap_keys == logical_laps

    assert report.excess_duplicate_records == (grouped_observations - logical_laps)

    assert report.terminal_lap_keys == len(groups)

    assert report.pair_eligibility.candidate_pairs == candidate_pairs
