from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from itertools import pairwise

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.eligibility import is_observation_eligible
from f1_rsai.features.temporal import (
    _HistoricalState,
    _PersonalBestFeatures,
    _PersonalBestState,
)


def _make_record(
    *,
    lap_number: int = 1,
    lap_time_seconds: float | None = 95.0,
    position: int | None = 1,
    driver_id: str = "max_verstappen",
    season: int = 2024,
    race_round: int = 4,
    quality_flag: QualityFlag = QualityFlag.VALID,
) -> CanonicalLapRecord:
    """Construct a canonical observation for personal-best tests."""

    return CanonicalLapRecord(
        season=season,
        round=race_round,
        driver_id=driver_id,
        lap_number=lap_number,
        lap_time_seconds=lap_time_seconds,
        position=position,
        source="synthetic",
        source_record_id=(f"{season}:{race_round}:{driver_id}:{lap_number}"),
        retrieved_at=datetime(2024, 4, 7, 12, 0, tzinfo=UTC),
        quality_flag=quality_flag,
    )


def _observe_times(
    state: _PersonalBestState,
    times: list[float],
    *,
    start_lap: int = 1,
) -> list[_PersonalBestFeatures]:
    """Process consecutive synthetic observations."""

    return [
        state.observe(
            _make_record(
                lap_number=lap_number,
                lap_time_seconds=lap_time,
            )
        )
        for lap_number, lap_time in enumerate(
            times,
            start=start_lap,
        )
    ]


def test_first_observation_initializes_personal_best() -> None:
    features = _PersonalBestState().observe(_make_record(lap_time_seconds=100.0))

    assert features.personal_best_so_far == 100.0
    assert features.delta_to_personal_best == 0.0


@pytest.mark.parametrize(
    ("current_time", "expected_best", "expected_delta"),
    [
        (95.0, 95.0, 0.0),
        (100.0, 100.0, 0.0),
        (105.0, 100.0, 5.0),
    ],
)
def test_second_observation(
    current_time: float,
    expected_best: float,
    expected_delta: float,
) -> None:
    state = _PersonalBestState()

    features = _observe_times(
        state,
        [100.0, current_time],
    )[-1]

    assert features.personal_best_so_far == expected_best
    assert features.delta_to_personal_best == expected_delta


def test_running_personal_best_sequence() -> None:
    times = [
        100.0,
        98.0,
        99.0,
        96.0,
        97.0,
        95.0,
        95.0,
        98.0,
    ]

    features = _observe_times(
        _PersonalBestState(),
        times,
    )

    assert [feature.personal_best_so_far for feature in features] == [
        100.0,
        98.0,
        98.0,
        96.0,
        96.0,
        95.0,
        95.0,
        95.0,
    ]

    assert [feature.delta_to_personal_best for feature in features] == [
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        0.0,
        3.0,
    ]


@pytest.mark.parametrize(
    "times",
    [
        [100.0, 99.0, 98.0, 97.0],
        [97.0, 98.0, 99.0, 100.0],
        [95.0, 95.0, 95.0, 95.0],
        [100.0, 95.0, 98.0, 94.0, 96.0],
        [130.735, 1711.131, 105.0, 98.0],
    ],
)
def test_personal_best_against_prefix_minimum(
    times: list[float],
) -> None:
    features = _observe_times(
        _PersonalBestState(),
        times,
    )

    for index, feature in enumerate(features):
        expected_best = min(times[: index + 1])

        expected_delta = times[index] - expected_best

        assert feature.personal_best_so_far == expected_best

        assert feature.delta_to_personal_best == pytest.approx(expected_delta)


def test_personal_best_is_monotonically_non_increasing() -> None:
    features = _observe_times(
        _PersonalBestState(),
        [100.0, 98.0, 99.0, 95.0, 97.0, 94.0],
    )

    for previous, current in pairwise(features):
        assert current.personal_best_so_far <= previous.personal_best_so_far


def test_delta_to_personal_best_is_non_negative() -> None:
    times = [100.0, 95.0, 98.0, 94.0, 100.0]

    features = _observe_times(
        _PersonalBestState(),
        times,
    )

    for lap_time, feature in zip(
        times,
        features,
        strict=True,
    ):
        assert feature.delta_to_personal_best >= 0.0
        assert feature.personal_best_so_far <= lap_time


def test_personal_best_survives_gap() -> None:
    state = _PersonalBestState()

    _observe_times(
        state,
        [100.0, 95.0],
    )

    features = state.observe(
        _make_record(
            lap_number=5,
            lap_time_seconds=97.0,
        )
    )

    assert features.personal_best_so_far == 95.0
    assert features.delta_to_personal_best == 2.0


def test_new_personal_best_after_gap() -> None:
    state = _PersonalBestState()

    _observe_times(
        state,
        [100.0, 95.0],
    )

    features = state.observe(
        _make_record(
            lap_number=10,
            lap_time_seconds=93.0,
        )
    )

    assert features.personal_best_so_far == 93.0
    assert features.delta_to_personal_best == 0.0


def test_multiple_gaps_preserve_personal_best() -> None:
    state = _PersonalBestState()

    observations = [
        (1, 100.0),
        (4, 95.0),
        (9, 97.0),
        (15, 94.0),
        (30, 98.0),
    ]

    features = [
        state.observe(
            _make_record(
                lap_number=lap_number,
                lap_time_seconds=lap_time,
            )
        )
        for lap_number, lap_time in observations
    ]

    assert [feature.personal_best_so_far for feature in features] == [100.0, 95.0, 95.0, 94.0, 94.0]


def test_personal_best_can_start_after_lap_one() -> None:
    features = _PersonalBestState().observe(
        _make_record(
            lap_number=20,
            lap_time_seconds=97.0,
        )
    )

    assert features.personal_best_so_far == 97.0
    assert features.delta_to_personal_best == 0.0


@pytest.mark.parametrize(
    "invalid_lap_number",
    [1, 2, 3],
)
def test_repeated_or_backward_laps_are_rejected(
    invalid_lap_number: int,
) -> None:
    state = _PersonalBestState()

    _observe_times(
        state,
        [100.0, 98.0, 95.0],
    )

    with pytest.raises(
        ValueError,
        match="strictly increasing lap order",
    ):
        state.observe(
            _make_record(
                lap_number=invalid_lap_number,
                lap_time_seconds=90.0,
            )
        )


def test_chronological_rejection_preserves_state() -> None:
    state = _PersonalBestState()

    _observe_times(
        state,
        [100.0, 95.0],
    )

    with pytest.raises(ValueError):
        state.observe(
            _make_record(
                lap_number=2,
                lap_time_seconds=90.0,
            )
        )

    features = state.observe(
        _make_record(
            lap_number=3,
            lap_time_seconds=97.0,
        )
    )

    assert features.personal_best_so_far == 95.0
    assert features.delta_to_personal_best == 2.0


@pytest.mark.parametrize(
    "invalid_time",
    [
        None,
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_lap_times_are_rejected(
    invalid_time: float | None,
) -> None:
    record = _make_record().model_copy(update={"lap_time_seconds": invalid_time})

    with pytest.raises(
        ValueError,
        match="finite positive lap time",
    ):
        _PersonalBestState().observe(record)


@pytest.mark.parametrize(
    "invalid_time",
    [
        None,
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_observations_preserve_existing_state(
    invalid_time: float | None,
) -> None:
    state = _PersonalBestState()

    _observe_times(
        state,
        [100.0, 95.0],
    )

    invalid_record = _make_record(
        lap_number=3,
    ).model_copy(update={"lap_time_seconds": invalid_time})

    with pytest.raises(ValueError):
        state.observe(invalid_record)

    features = state.observe(
        _make_record(
            lap_number=3,
            lap_time_seconds=97.0,
        )
    )

    assert features.personal_best_so_far == 95.0
    assert features.delta_to_personal_best == 2.0


def test_missing_position_does_not_affect_personal_best() -> None:
    state = _PersonalBestState()

    state.observe(
        _make_record(
            lap_number=1,
            lap_time_seconds=100.0,
        )
    )

    features = state.observe(
        _make_record(
            lap_number=2,
            lap_time_seconds=95.0,
            position=None,
        )
    )

    assert features.personal_best_so_far == 95.0
    assert features.delta_to_personal_best == 0.0


def test_long_lap_times_are_preserved() -> None:
    features = _observe_times(
        _PersonalBestState(),
        [130.735, 1711.131],
    )[-1]

    assert features.personal_best_so_far == 130.735

    assert features.delta_to_personal_best == pytest.approx(1711.131 - 130.735)


def test_independent_state_instances() -> None:
    first_state = _PersonalBestState()
    second_state = _PersonalBestState()

    _observe_times(
        first_state,
        [100.0, 95.0],
    )

    second_features = second_state.observe(
        _make_record(
            driver_id="norris",
            lap_time_seconds=105.0,
        )
    )

    assert second_features.personal_best_so_far == 105.0
    assert second_features.delta_to_personal_best == 0.0

    first_features = first_state.observe(
        _make_record(
            lap_number=3,
            lap_time_seconds=97.0,
        )
    )

    assert first_features.personal_best_so_far == 95.0
    assert first_features.delta_to_personal_best == 2.0


def test_new_race_state_does_not_inherit_personal_best() -> None:
    first_state = _PersonalBestState()

    first_state.observe(
        _make_record(
            race_round=4,
            lap_time_seconds=90.0,
        )
    )

    second_state = _PersonalBestState()

    features = second_state.observe(
        _make_record(
            race_round=5,
            lap_time_seconds=105.0,
        )
    )

    assert features.personal_best_so_far == 105.0
    assert features.delta_to_personal_best == 0.0


def test_historical_reset_preserves_personal_best() -> None:
    historical_state = _HistoricalState()
    personal_best_state = _PersonalBestState()

    for lap_number, lap_time in (
        (1, 100.0),
        (2, 95.0),
    ):
        record = _make_record(
            lap_number=lap_number,
            lap_time_seconds=lap_time,
        )

        historical_state.observe(record)
        personal_best_state.observe(record)

    historical_state.reset()

    record = _make_record(
        lap_number=4,
        lap_time_seconds=97.0,
    )

    historical = historical_state.observe(record)
    personal_best = personal_best_state.observe(record)

    assert historical.consecutive_history_laps == 1
    assert historical.previous_lap_time_seconds is None
    assert historical.rolling_mean_3 is None

    assert personal_best.personal_best_so_far == 95.0
    assert personal_best.delta_to_personal_best == 2.0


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
def test_skipped_ineligible_lap_does_not_update_personal_best(
    quality_flag: QualityFlag,
) -> None:
    state = _PersonalBestState()

    state.observe(
        _make_record(
            lap_number=1,
            lap_time_seconds=100.0,
        )
    )

    ineligible = _make_record(
        lap_number=2,
        lap_time_seconds=80.0,
        quality_flag=quality_flag,
    )

    assert not is_observation_eligible(
        (ineligible,),
        (QualityFlag.VALID,),
    )

    features = state.observe(
        _make_record(
            lap_number=3,
            lap_time_seconds=105.0,
        )
    )

    assert features.personal_best_so_far == 100.0
    assert features.delta_to_personal_best == 5.0


def test_skipped_duplicate_lap_does_not_update_personal_best() -> None:
    state = _PersonalBestState()

    state.observe(
        _make_record(
            lap_number=1,
            lap_time_seconds=100.0,
        )
    )

    duplicates = (
        _make_record(
            lap_number=2,
            lap_time_seconds=80.0,
        ),
        _make_record(
            lap_number=2,
            lap_time_seconds=85.0,
        ),
    )

    assert not is_observation_eligible(
        duplicates,
        (QualityFlag.VALID,),
    )

    features = state.observe(
        _make_record(
            lap_number=3,
            lap_time_seconds=105.0,
        )
    )

    assert features.personal_best_so_far == 100.0
    assert features.delta_to_personal_best == 5.0


def test_personal_best_snapshot_is_frozen() -> None:
    features = _PersonalBestState().observe(_make_record())

    with pytest.raises(FrozenInstanceError):
        features.personal_best_so_far = 90.0


def test_future_observations_do_not_modify_prior_snapshots() -> None:
    state = _PersonalBestState()

    first = state.observe(
        _make_record(
            lap_number=1,
            lap_time_seconds=100.0,
        )
    )

    _observe_times(
        state,
        [98.0, 95.0, 90.0],
        start_lap=2,
    )

    assert first.personal_best_so_far == 100.0
    assert first.delta_to_personal_best == 0.0


def test_input_record_is_not_modified() -> None:
    record = _make_record()

    original = record.model_dump_json()

    _PersonalBestState().observe(record)

    assert record.model_dump_json() == original


def test_personal_best_calculations_are_deterministic() -> None:
    times = [100.0, 98.0, 99.0, 95.0, 97.0]

    first = _observe_times(
        _PersonalBestState(),
        times,
    )

    second = _observe_times(
        _PersonalBestState(),
        times,
    )

    assert first == second


def test_personal_best_prefix_independence() -> None:
    times = [
        100.0,
        98.0,
        99.0,
        95.0,
        97.0,
        94.0,
        96.0,
    ]

    full = _observe_times(
        _PersonalBestState(),
        times,
    )

    for prefix_length in range(1, len(times) + 1):
        prefix = _observe_times(
            _PersonalBestState(),
            times[:prefix_length],
        )

        assert prefix == full[:prefix_length]


def test_future_lap_time_changes_do_not_affect_prefix() -> None:
    first = _observe_times(
        _PersonalBestState(),
        [100.0, 98.0, 95.0, 94.0, 93.0],
    )

    second = _observe_times(
        _PersonalBestState(),
        [100.0, 98.0, 95.0, 80.0, 79.0],
    )

    assert first[:3] == second[:3]
    assert first[3:] != second[3:]


def test_personal_best_retains_old_minimum_beyond_rolling_window() -> None:
    state = _PersonalBestState()

    features = _observe_times(
        state,
        [90.0] + [100.0] * 100,
    )[-1]

    assert features.personal_best_so_far == 90.0
    assert features.delta_to_personal_best == 10.0
