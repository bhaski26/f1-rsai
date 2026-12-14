from __future__ import annotations

from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.eligibility import (
    ObservationRejectionReason,
    evaluate_observation,
    is_observation_eligible,
    is_valid_lap_time,
)

DEFAULT_ACCEPTED_FLAGS = (QualityFlag.VALID,)


def _make_record(
    *,
    lap_time_seconds: float | None = 95.0,
    position: int | None = 1,
    quality_flag: QualityFlag = QualityFlag.VALID,
    source: str = "jolpica",
) -> CanonicalLapRecord:
    """Construct a canonical observation for eligibility tests."""

    return CanonicalLapRecord(
        season=2024,
        round=4,
        driver_id="max_verstappen",
        lap_number=1,
        lap_time_seconds=lap_time_seconds,
        position=position,
        source=source,
        source_record_id="2024:4:max_verstappen:1",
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


@pytest.mark.parametrize(
    "lap_time",
    [
        0.001,
        95.0,
        130.735,
        1711.131,
    ],
)
def test_valid_lap_times(
    lap_time: float,
) -> None:
    assert is_valid_lap_time(lap_time)


@pytest.mark.parametrize(
    "lap_time",
    [
        0.0,
        -0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_lap_times(
    lap_time: float,
) -> None:
    assert not is_valid_lap_time(lap_time)


def test_valid_observation() -> None:
    record = _make_record()

    reasons = evaluate_observation(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == ()


def test_missing_lap_time() -> None:
    record = _make_record(
        lap_time_seconds=None,
    )

    reasons = evaluate_observation(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == (ObservationRejectionReason.MISSING_LAP_TIME,)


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
def test_invalid_observation_lap_time(
    lap_time: float,
) -> None:
    record = _make_record().model_copy(
        update={
            "lap_time_seconds": lap_time,
        }
    )

    reasons = evaluate_observation(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == (ObservationRejectionReason.INVALID_LAP_TIME,)


def test_duplicate_observations() -> None:
    record = _make_record()

    reasons = evaluate_observation(
        [record, record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == (ObservationRejectionReason.DUPLICATE_LAP,)


def test_multiple_duplicate_observations() -> None:
    record = _make_record()

    reasons = evaluate_observation(
        [record, record, record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == (ObservationRejectionReason.DUPLICATE_LAP,)


def test_duplicates_across_sources() -> None:
    first = _make_record(
        source="jolpica",
    )

    second = _make_record(
        source="alternative_source",
    )

    reasons = evaluate_observation(
        [first, second],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == (ObservationRejectionReason.DUPLICATE_LAP,)


def test_duplicate_rejection_takes_precedence() -> None:
    first = _make_record(
        lap_time_seconds=None,
        quality_flag=QualityFlag.MISSING,
    )

    second = _make_record(
        quality_flag=QualityFlag.SUSPECT,
    )

    reasons = evaluate_observation(
        [first, second],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == (ObservationRejectionReason.DUPLICATE_LAP,)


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
def test_unaccepted_quality_flags(
    quality_flag: QualityFlag,
) -> None:
    record = _make_record(
        quality_flag=quality_flag,
    )

    reasons = evaluate_observation(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == (ObservationRejectionReason.QUALITY_FLAG_NOT_ACCEPTED,)


def test_custom_quality_flag_policy() -> None:
    record = _make_record(
        quality_flag=QualityFlag.DERIVED,
    )

    accepted_flags = (
        QualityFlag.VALID,
        QualityFlag.DERIVED,
    )

    assert (
        evaluate_observation(
            [record],
            accepted_flags,
        )
        == ()
    )


def test_custom_policy_still_rejects_other_flags() -> None:
    record = _make_record(
        quality_flag=QualityFlag.SUSPECT,
    )

    accepted_flags = (
        QualityFlag.VALID,
        QualityFlag.DERIVED,
    )

    assert evaluate_observation(
        [record],
        accepted_flags,
    ) == (ObservationRejectionReason.QUALITY_FLAG_NOT_ACCEPTED,)


def test_quality_policy_supports_sets() -> None:
    record = _make_record(
        quality_flag=QualityFlag.DERIVED,
    )

    accepted_flags = {
        QualityFlag.VALID,
        QualityFlag.DERIVED,
    }

    assert is_observation_eligible(
        [record],
        accepted_flags,
    )


def test_empty_quality_policy_rejects_observation() -> None:
    record = _make_record()

    assert evaluate_observation(
        [record],
        (),
    ) == (ObservationRejectionReason.QUALITY_FLAG_NOT_ACCEPTED,)


def test_missing_time_and_unaccepted_quality_flag() -> None:
    record = _make_record(
        lap_time_seconds=None,
        quality_flag=QualityFlag.MISSING,
    )

    reasons = evaluate_observation(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == (
        ObservationRejectionReason.MISSING_LAP_TIME,
        ObservationRejectionReason.QUALITY_FLAG_NOT_ACCEPTED,
    )


def test_invalid_time_and_unaccepted_quality_flag() -> None:
    record = _make_record(
        quality_flag=QualityFlag.SUSPECT,
    ).model_copy(
        update={
            "lap_time_seconds": float("inf"),
        }
    )

    reasons = evaluate_observation(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert reasons == (
        ObservationRejectionReason.INVALID_LAP_TIME,
        ObservationRejectionReason.QUALITY_FLAG_NOT_ACCEPTED,
    )


def test_accepted_quality_flag_does_not_override_missing_time() -> None:
    record = _make_record(
        lap_time_seconds=None,
        quality_flag=QualityFlag.DERIVED,
    )

    accepted_flags = (
        QualityFlag.VALID,
        QualityFlag.DERIVED,
    )

    assert evaluate_observation(
        [record],
        accepted_flags,
    ) == (ObservationRejectionReason.MISSING_LAP_TIME,)


def test_missing_position_remains_eligible() -> None:
    record = _make_record(
        position=None,
    )

    assert (
        evaluate_observation(
            [record],
            DEFAULT_ACCEPTED_FLAGS,
        )
        == ()
    )


def test_unusually_long_lap_remains_eligible() -> None:
    record = _make_record(
        lap_time_seconds=1711.131,
    )

    assert (
        evaluate_observation(
            [record],
            DEFAULT_ACCEPTED_FLAGS,
        )
        == ()
    )


def test_empty_observation_sequence() -> None:
    with pytest.raises(
        ValueError,
        match="At least one observation is required",
    ):
        evaluate_observation(
            [],
            DEFAULT_ACCEPTED_FLAGS,
        )


def test_boolean_interface_accepts_valid_observation() -> None:
    record = _make_record()

    assert is_observation_eligible(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )


def test_boolean_interface_rejects_missing_time() -> None:
    record = _make_record(
        lap_time_seconds=None,
    )

    assert not is_observation_eligible(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )


def test_boolean_interface_rejects_duplicates() -> None:
    record = _make_record()

    assert not is_observation_eligible(
        [record, record],
        DEFAULT_ACCEPTED_FLAGS,
    )


def test_boolean_interface_rejects_unaccepted_flag() -> None:
    record = _make_record(
        quality_flag=QualityFlag.SUSPECT,
    )

    assert not is_observation_eligible(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )


def test_boolean_interface_rejects_invalid_time() -> None:
    record = _make_record().model_copy(
        update={
            "lap_time_seconds": float("nan"),
        }
    )

    assert not is_observation_eligible(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )


def test_boolean_interface_rejects_empty_sequence() -> None:
    with pytest.raises(
        ValueError,
        match="At least one observation is required",
    ):
        is_observation_eligible(
            [],
            DEFAULT_ACCEPTED_FLAGS,
        )


def test_boolean_and_detailed_interfaces_are_consistent() -> None:
    valid = _make_record()

    missing = _make_record(
        lap_time_seconds=None,
    )

    suspect = _make_record(
        quality_flag=QualityFlag.SUSPECT,
    )

    invalid = _make_record().model_copy(
        update={
            "lap_time_seconds": float("inf"),
        }
    )

    observation_groups = [
        [valid],
        [missing],
        [suspect],
        [invalid],
        [valid, valid],
    ]

    for observations in observation_groups:
        reasons = evaluate_observation(
            observations,
            DEFAULT_ACCEPTED_FLAGS,
        )

        eligible = is_observation_eligible(
            observations,
            DEFAULT_ACCEPTED_FLAGS,
        )

        assert eligible == (not reasons)


def test_evaluation_is_deterministic() -> None:
    record = _make_record(
        lap_time_seconds=None,
        quality_flag=QualityFlag.SUSPECT,
    )

    first = evaluate_observation(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    second = evaluate_observation(
        [record],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert first == second


def test_duplicate_evaluation_is_order_independent() -> None:
    first = _make_record()

    second = _make_record(
        lap_time_seconds=None,
        quality_flag=QualityFlag.MISSING,
    )

    forward = evaluate_observation(
        [first, second],
        DEFAULT_ACCEPTED_FLAGS,
    )

    reverse = evaluate_observation(
        [second, first],
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert forward == reverse


def test_evaluation_does_not_modify_input() -> None:
    record = _make_record(
        quality_flag=QualityFlag.SUSPECT,
    )

    observations = [record]

    original_records = observations.copy()

    original_record = record.model_dump()

    evaluate_observation(
        observations,
        DEFAULT_ACCEPTED_FLAGS,
    )

    is_observation_eligible(
        observations,
        DEFAULT_ACCEPTED_FLAGS,
    )

    assert observations == original_records

    assert record.model_dump() == original_record


def test_rejection_reason_contract() -> None:
    assert {reason.value for reason in ObservationRejectionReason} == {
        "DUPLICATE_LAP",
        "MISSING_LAP_TIME",
        "INVALID_LAP_TIME",
        "QUALITY_FLAG_NOT_ACCEPTED",
    }
