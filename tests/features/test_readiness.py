from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.readiness import (
    MODELING_READINESS_REPORT_VERSION,
    ModelingReadinessAnalyzer,
    ModelingReadinessConfig,
    ModelingReadinessReport,
    PairEligibilitySummary,
    PairRejectionReason,
)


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
    """Create a canonical observation for readiness tests."""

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


def test_empty_dataset() -> None:
    report = ModelingReadinessAnalyzer().analyze([])

    assert report.report_version == MODELING_READINESS_REPORT_VERSION
    assert report.total_records == 0
    assert report.unique_races == 0
    assert report.race_driver_groups == 0
    assert report.unique_lap_keys == 0
    assert report.excess_duplicate_records == 0
    assert report.terminal_lap_keys == 0

    assert report.pair_eligibility.candidate_pairs == 0
    assert report.pair_eligibility.eligible_pairs == 0
    assert report.pair_eligibility.rejected_pairs == 0
    assert report.pair_eligibility.eligible_pair_percentage == 0.0

    assert report.driver_readiness == ()
    assert report.rejected_pairs == ()

    assert set(report.rejection_reason_counts) == set(PairRejectionReason)

    assert all(count == 0 for count in report.rejection_reason_counts.values())


def test_single_observation() -> None:
    report = ModelingReadinessAnalyzer().analyze([_make_record()])

    assert report.total_records == 1
    assert report.unique_lap_keys == 1
    assert report.race_driver_groups == 1
    assert report.terminal_lap_keys == 1
    assert report.pair_eligibility.candidate_pairs == 0
    assert report.pair_eligibility.eligible_pairs == 0
    assert report.rejected_pairs == ()


def test_consecutive_valid_laps() -> None:
    records = [_make_record(lap_number=lap) for lap in range(1, 6)]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.total_records == 5
    assert report.unique_lap_keys == 5
    assert report.terminal_lap_keys == 1

    summary = report.pair_eligibility

    assert summary.candidate_pairs == 4
    assert summary.eligible_pairs == 4
    assert summary.rejected_pairs == 0
    assert summary.eligible_pair_percentage == 100.0


def test_non_consecutive_laps() -> None:
    records = [_make_record(lap_number=lap) for lap in [1, 2, 4, 5]]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.pair_eligibility.candidate_pairs == 3
    assert report.pair_eligibility.eligible_pairs == 2
    assert report.pair_eligibility.rejected_pairs == 1

    assert report.pair_eligibility.eligible_pair_percentage == (pytest.approx(2 / 3 * 100))

    rejected = report.rejected_pairs[0]

    assert rejected.current_lap_number == 2
    assert rejected.target_lap_number == 4

    assert rejected.reasons == (PairRejectionReason.NON_CONSECUTIVE_LAPS,)


def test_duplicate_current_lap() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=1),
        _make_record(lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.total_records == 3
    assert report.unique_lap_keys == 2
    assert report.excess_duplicate_records == 1

    assert report.pair_eligibility.candidate_pairs == 1
    assert report.pair_eligibility.eligible_pairs == 0

    assert report.rejected_pairs[0].reasons == (PairRejectionReason.DUPLICATE_CURRENT_LAP,)


def test_duplicate_target_lap() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.pair_eligibility.rejected_pairs == 1

    assert report.rejected_pairs[0].reasons == (PairRejectionReason.DUPLICATE_TARGET_LAP,)


def test_duplicates_on_both_sides() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.excess_duplicate_records == 2
    assert report.pair_eligibility.candidate_pairs == 1
    assert report.pair_eligibility.rejected_pairs == 1

    assert report.rejected_pairs[0].reasons == (
        PairRejectionReason.DUPLICATE_CURRENT_LAP,
        PairRejectionReason.DUPLICATE_TARGET_LAP,
    )


def test_duplicate_across_sources() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=1, source="secondary"),
        _make_record(lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.excess_duplicate_records == 1

    assert report.rejected_pairs[0].reasons == (PairRejectionReason.DUPLICATE_CURRENT_LAP,)


def test_missing_current_lap_time() -> None:
    records = [
        _make_record(
            lap_number=1,
            lap_time_seconds=None,
        ),
        _make_record(lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.rejected_pairs[0].reasons == (PairRejectionReason.MISSING_CURRENT_LAP_TIME,)


def test_missing_target_lap_time() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(
            lap_number=2,
            lap_time_seconds=None,
        ),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.rejected_pairs[0].reasons == (PairRejectionReason.MISSING_TARGET_LAP_TIME,)


@pytest.mark.parametrize(
    "invalid_time",
    [0.0, -1.0, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_current_lap_time(
    invalid_time: float,
) -> None:
    invalid_record = _make_record(lap_number=1).model_copy(
        update={"lap_time_seconds": invalid_time}
    )

    records = [
        invalid_record,
        _make_record(lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.rejected_pairs[0].reasons == (PairRejectionReason.INVALID_CURRENT_LAP_TIME,)


@pytest.mark.parametrize(
    "invalid_time",
    [0.0, -1.0, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_target_lap_time(
    invalid_time: float,
) -> None:
    invalid_record = _make_record(lap_number=2).model_copy(
        update={"lap_time_seconds": invalid_time}
    )

    records = [
        _make_record(lap_number=1),
        invalid_record,
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.rejected_pairs[0].reasons == (PairRejectionReason.INVALID_TARGET_LAP_TIME,)


def test_missing_positions_are_accepted() -> None:
    records = [
        _make_record(lap_number=1, position=None),
        _make_record(lap_number=2, position=None),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.pair_eligibility.eligible_pairs == 1
    assert report.pair_eligibility.rejected_pairs == 0


def test_current_quality_flag_rejection() -> None:
    records = [
        _make_record(
            lap_number=1,
            quality_flag=QualityFlag.SUSPECT,
        ),
        _make_record(lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.rejected_pairs[0].reasons == (
        PairRejectionReason.CURRENT_QUALITY_FLAG_NOT_ACCEPTED,
    )


def test_target_quality_flag_rejection() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(
            lap_number=2,
            quality_flag=QualityFlag.INTERPOLATED,
        ),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.rejected_pairs[0].reasons == (
        PairRejectionReason.TARGET_QUALITY_FLAG_NOT_ACCEPTED,
    )


def test_custom_quality_flag_policy() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(
            lap_number=2,
            quality_flag=QualityFlag.DERIVED,
        ),
    ]

    default_report = ModelingReadinessAnalyzer().analyze(records)

    assert default_report.pair_eligibility.rejected_pairs == 1

    config = ModelingReadinessConfig(
        accepted_quality_flags=(
            QualityFlag.VALID,
            QualityFlag.DERIVED,
        )
    )

    custom_report = ModelingReadinessAnalyzer(config=config).analyze(records)

    assert custom_report.config == config
    assert custom_report.pair_eligibility.eligible_pairs == 1
    assert custom_report.pair_eligibility.rejected_pairs == 0


def test_multiple_rejection_reasons() -> None:
    records = [
        _make_record(
            lap_number=1,
            lap_time_seconds=None,
            quality_flag=QualityFlag.MISSING,
        ),
        _make_record(
            lap_number=3,
            lap_time_seconds=None,
            quality_flag=QualityFlag.UNAVAILABLE,
        ),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.pair_eligibility.rejected_pairs == 1

    expected_reasons = {
        PairRejectionReason.NON_CONSECUTIVE_LAPS,
        PairRejectionReason.MISSING_CURRENT_LAP_TIME,
        PairRejectionReason.MISSING_TARGET_LAP_TIME,
        PairRejectionReason.CURRENT_QUALITY_FLAG_NOT_ACCEPTED,
        PairRejectionReason.TARGET_QUALITY_FLAG_NOT_ACCEPTED,
    }

    assert set(report.rejected_pairs[0].reasons) == (expected_reasons)

    assert sum(report.rejection_reason_counts.values()) == 5

    for reason in expected_reasons:
        assert report.rejection_reason_counts[reason] == 1


def test_driver_isolation() -> None:
    records = [
        _make_record(
            driver_id="max_verstappen",
            lap_number=1,
        ),
        _make_record(
            driver_id="leclerc",
            lap_number=2,
        ),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.race_driver_groups == 2
    assert report.terminal_lap_keys == 2
    assert report.pair_eligibility.candidate_pairs == 0


def test_race_isolation() -> None:
    records = [
        _make_record(race_round=4, lap_number=1),
        _make_record(race_round=5, lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.unique_races == 2
    assert report.race_driver_groups == 2
    assert report.pair_eligibility.candidate_pairs == 0


def test_season_isolation() -> None:
    records = [
        _make_record(season=2024, lap_number=1),
        _make_record(season=2025, lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.unique_races == 2
    assert report.race_driver_groups == 2
    assert report.pair_eligibility.candidate_pairs == 0


def test_driver_readiness_summary() -> None:
    records = [
        _make_record(lap_number=3),
        _make_record(lap_number=4),
        _make_record(lap_number=4),
        _make_record(lap_number=5),
        _make_record(lap_number=6),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    summary = report.driver_readiness[0]

    assert summary.driver_id == "max_verstappen"
    assert summary.total_records == 5
    assert summary.unique_laps == 4
    assert summary.first_lap == 3
    assert summary.last_lap == 6

    assert summary.pair_eligibility.candidate_pairs == 3
    assert summary.pair_eligibility.eligible_pairs == 1
    assert summary.pair_eligibility.rejected_pairs == 2


def test_dataset_accounting_invariants() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2),
        _make_record(lap_number=3),
        _make_record(lap_number=5),
        _make_record(driver_id="leclerc", lap_number=1),
        _make_record(driver_id="leclerc", lap_number=2),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.total_records == 7
    assert report.unique_lap_keys == 6
    assert report.excess_duplicate_records == 1
    assert report.terminal_lap_keys == 2

    assert report.pair_eligibility.candidate_pairs == 4
    assert report.pair_eligibility.eligible_pairs == 1
    assert report.pair_eligibility.rejected_pairs == 3

    assert report.total_records == report.unique_lap_keys + report.excess_duplicate_records

    assert (
        report.unique_lap_keys == report.pair_eligibility.candidate_pairs + report.terminal_lap_keys
    )

    assert sum(summary.total_records for summary in report.driver_readiness) == report.total_records

    assert len(report.rejected_pairs) == (report.pair_eligibility.rejected_pairs)


def test_empty_quality_flag_configuration() -> None:
    with pytest.raises(ValidationError):
        ModelingReadinessConfig(accepted_quality_flags=())


def test_duplicate_quality_flag_configuration() -> None:
    with pytest.raises(ValidationError):
        ModelingReadinessConfig(
            accepted_quality_flags=(
                QualityFlag.VALID,
                QualityFlag.VALID,
            )
        )


def test_inconsistent_pair_counts() -> None:
    with pytest.raises(ValidationError):
        PairEligibilitySummary(
            candidate_pairs=5,
            eligible_pairs=4,
            rejected_pairs=2,
            eligible_pair_percentage=80.0,
        )


def test_inconsistent_pair_percentage() -> None:
    with pytest.raises(ValidationError):
        PairEligibilitySummary(
            candidate_pairs=5,
            eligible_pairs=4,
            rejected_pairs=1,
            eligible_pair_percentage=50.0,
        )


def test_zero_candidate_percentage_validation() -> None:
    with pytest.raises(ValidationError):
        PairEligibilitySummary(
            candidate_pairs=0,
            eligible_pairs=0,
            rejected_pairs=0,
            eligible_pair_percentage=100.0,
        )


def test_report_json_round_trip() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=3),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    restored = ModelingReadinessReport.model_validate_json(report.model_dump_json())

    assert restored == report


def test_report_is_deterministic() -> None:
    records = [
        _make_record(lap_number=3),
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2),
        _make_record(driver_id="leclerc", lap_number=1),
        _make_record(driver_id="leclerc", lap_number=3),
    ]

    analyzer = ModelingReadinessAnalyzer()

    original = analyzer.analyze(records)

    reversed_report = analyzer.analyze(list(reversed(records)))

    assert original == reversed_report

    assert original.model_dump_json() == (reversed_report.model_dump_json())


def test_analyzer_does_not_modify_input() -> None:
    records = [
        _make_record(lap_number=3),
        _make_record(lap_number=1),
        _make_record(lap_number=2),
    ]

    original = [record.model_dump(mode="json") for record in records]

    ModelingReadinessAnalyzer().analyze(records)

    assert original == [record.model_dump(mode="json") for record in records]


def test_unusually_long_laps_remain_eligible() -> None:
    records = [
        _make_record(
            lap_number=1,
            lap_time_seconds=95.0,
        ),
        _make_record(
            lap_number=2,
            lap_time_seconds=1700.0,
        ),
        _make_record(
            lap_number=3,
            lap_time_seconds=96.0,
        ),
    ]

    report = ModelingReadinessAnalyzer().analyze(records)

    assert report.pair_eligibility.candidate_pairs == 2
    assert report.pair_eligibility.eligible_pairs == 2
    assert report.pair_eligibility.rejected_pairs == 0
