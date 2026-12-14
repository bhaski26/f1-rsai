from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.eligibility import is_observation_eligible
from f1_rsai.features.readiness import (
    ModelingReadinessAnalyzer,
    ModelingReadinessConfig,
    PairRejectionReason,
)

SCENARIOS = (
    "valid",
    "missing_time",
    "invalid_time",
    "unaccepted_flag",
    "missing_time_and_flag",
    "invalid_time_and_flag",
    "duplicate",
    "missing_position",
)


def _make_record(
    lap_number: int,
) -> CanonicalLapRecord:
    """Construct a valid canonical observation."""

    return CanonicalLapRecord(
        season=2024,
        round=4,
        driver_id="max_verstappen",
        lap_number=lap_number,
        lap_time_seconds=95.0,
        position=1,
        source="jolpica",
        source_record_id=f"2024:4:max_verstappen:{lap_number}",
        retrieved_at=datetime(
            2024,
            4,
            7,
            12,
            0,
            tzinfo=UTC,
        ),
        quality_flag=QualityFlag.VALID,
    )


def _make_observations(
    scenario: str,
    lap_number: int,
) -> list[CanonicalLapRecord]:
    """Construct observations for an eligibility scenario."""

    record = _make_record(lap_number)

    if scenario == "valid":
        return [record]

    if scenario == "missing_time":
        return [record.model_copy(update={"lap_time_seconds": None})]

    if scenario == "invalid_time":
        return [record.model_copy(update={"lap_time_seconds": float("inf")})]

    if scenario == "unaccepted_flag":
        return [record.model_copy(update={"quality_flag": QualityFlag.SUSPECT})]

    if scenario == "missing_time_and_flag":
        return [
            record.model_copy(
                update={
                    "lap_time_seconds": None,
                    "quality_flag": QualityFlag.SUSPECT,
                }
            )
        ]

    if scenario == "invalid_time_and_flag":
        return [
            record.model_copy(
                update={
                    "lap_time_seconds": float("inf"),
                    "quality_flag": QualityFlag.SUSPECT,
                }
            )
        ]

    if scenario == "duplicate":
        return [
            record,
            record.model_copy(update={"source": "alternative_source"}),
        ]

    if scenario == "missing_position":
        return [record.model_copy(update={"position": None})]

    raise ValueError(f"Unknown scenario: {scenario}")


def _expected_legacy_reasons(
    current_records: list[CanonicalLapRecord],
    target_records: list[CanonicalLapRecord],
    consecutive: bool,
    accepted_flags: tuple[QualityFlag, ...],
) -> tuple[PairRejectionReason, ...]:
    """Reproduce the original pair rejection contract independently."""

    reasons: list[PairRejectionReason] = []

    if not consecutive:
        reasons.append(PairRejectionReason.NON_CONSECUTIVE_LAPS)

    if len(current_records) != 1:
        reasons.append(PairRejectionReason.DUPLICATE_CURRENT_LAP)

    if len(target_records) != 1:
        reasons.append(PairRejectionReason.DUPLICATE_TARGET_LAP)

    if len(current_records) == 1:
        current = current_records[0]

        current_time = current.lap_time_seconds

        if current_time is None:
            reasons.append(PairRejectionReason.MISSING_CURRENT_LAP_TIME)

        elif not math.isfinite(current_time) or current_time <= 0:
            reasons.append(PairRejectionReason.INVALID_CURRENT_LAP_TIME)

        if current.quality_flag not in accepted_flags:
            reasons.append(PairRejectionReason.CURRENT_QUALITY_FLAG_NOT_ACCEPTED)

    if len(target_records) == 1:
        target = target_records[0]

        target_time = target.lap_time_seconds

        if target_time is None:
            reasons.append(PairRejectionReason.MISSING_TARGET_LAP_TIME)

        elif not math.isfinite(target_time) or target_time <= 0:
            reasons.append(PairRejectionReason.INVALID_TARGET_LAP_TIME)

        if target.quality_flag not in accepted_flags:
            reasons.append(PairRejectionReason.TARGET_QUALITY_FLAG_NOT_ACCEPTED)

    return tuple(reasons)


@pytest.mark.parametrize(
    "current_scenario",
    SCENARIOS,
)
@pytest.mark.parametrize(
    "target_scenario",
    SCENARIOS,
)
@pytest.mark.parametrize(
    "consecutive",
    [True, False],
    ids=["consecutive", "gap"],
)
@pytest.mark.parametrize(
    "accept_suspect",
    [False, True],
    ids=["default_policy", "custom_policy"],
)
def test_shared_eligibility_matches_readiness(
    current_scenario: str,
    target_scenario: str,
    consecutive: bool,
    accept_suspect: bool,
) -> None:
    """Verify shared eligibility and legacy readiness equivalence."""

    accepted_flags = (
        (QualityFlag.VALID, QualityFlag.SUSPECT) if accept_suspect else (QualityFlag.VALID,)
    )

    config = ModelingReadinessConfig(
        accepted_quality_flags=accepted_flags,
    )

    current_lap_number = 1

    target_lap_number = 2 if consecutive else 3

    current_records = _make_observations(
        current_scenario,
        current_lap_number,
    )

    target_records = _make_observations(
        target_scenario,
        target_lap_number,
    )

    records = current_records + target_records

    current_eligible = is_observation_eligible(
        current_records,
        accepted_flags,
    )

    target_eligible = is_observation_eligible(
        target_records,
        accepted_flags,
    )

    expected_eligible = consecutive and current_eligible and target_eligible

    expected_reasons = _expected_legacy_reasons(
        current_records,
        target_records,
        consecutive,
        accepted_flags,
    )

    report = ModelingReadinessAnalyzer(
        config=config,
    ).analyze(records)

    summary = report.pair_eligibility

    assert report.total_records == len(records)

    assert report.unique_races == 1

    assert report.race_driver_groups == 1

    assert report.unique_lap_keys == 2

    assert report.terminal_lap_keys == 1

    assert report.excess_duplicate_records == len(records) - 2

    assert summary.candidate_pairs == 1

    assert expected_eligible == (not expected_reasons)

    assert summary.eligible_pairs == int(expected_eligible)

    assert summary.rejected_pairs == int(not expected_eligible)

    assert summary.eligible_pair_percentage == (100.0 if expected_eligible else 0.0)

    if expected_eligible:
        assert report.rejected_pairs == ()

    else:
        assert len(report.rejected_pairs) == 1

        rejected_pair = report.rejected_pairs[0]

        assert rejected_pair.current_lap_number == current_lap_number

        assert rejected_pair.target_lap_number == target_lap_number

        assert rejected_pair.reasons == expected_reasons

    for reason in PairRejectionReason:
        assert report.rejection_reason_counts[reason] == (int(reason in expected_reasons))

    reversed_report = ModelingReadinessAnalyzer(
        config=config,
    ).analyze(list(reversed(records)))

    assert report == reversed_report
