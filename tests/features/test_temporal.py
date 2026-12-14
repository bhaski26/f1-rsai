from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord
from f1_rsai.features.temporal import (
    _HistoricalFeatures,
    _HistoricalState,
)


def _make_record(
    *,
    lap_number: int = 1,
    lap_time_seconds: float | None = 95.0,
    position: int | None = 1,
    driver_id: str = "max_verstappen",
    season: int = 2024,
    race_round: int = 4,
) -> CanonicalLapRecord:
    """Construct a canonical observation for historical tests."""

    return CanonicalLapRecord(
        season=season,
        round=race_round,
        driver_id=driver_id,
        lap_number=lap_number,
        lap_time_seconds=lap_time_seconds,
        position=position,
        source="synthetic",
        source_record_id=(f"{season}:{race_round}:{driver_id}:{lap_number}"),
        retrieved_at=datetime(
            2024,
            4,
            7,
            12,
            0,
            tzinfo=UTC,
        ),
    )


def _observe_times(
    state: _HistoricalState,
    times: list[float],
    *,
    start_lap: int = 1,
) -> list[_HistoricalFeatures]:
    """Observe consecutive synthetic lap times."""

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


def test_first_lap_features() -> None:
    state = _HistoricalState()

    features = state.observe(
        _make_record(
            lap_time_seconds=100.0,
            position=5,
        )
    )

    assert features.current_lap_time_seconds == 100.0
    assert features.previous_lap_time_seconds is None
    assert features.lap_time_delta_seconds is None

    assert features.rolling_mean_3 is None
    assert features.rolling_mean_5 is None
    assert features.rolling_median_5 is None
    assert features.rolling_std_5 is None

    assert features.current_position == 5
    assert features.previous_position is None
    assert features.positions_gained is None

    assert features.consecutive_history_laps == 1


def test_second_lap_features() -> None:
    state = _HistoricalState()

    state.observe(
        _make_record(
            lap_number=1,
            lap_time_seconds=100.0,
            position=5,
        )
    )

    features = state.observe(
        _make_record(
            lap_number=2,
            lap_time_seconds=98.0,
            position=4,
        )
    )

    assert features.current_lap_time_seconds == 98.0
    assert features.previous_lap_time_seconds == 100.0
    assert features.lap_time_delta_seconds == -2.0

    assert features.current_position == 4
    assert features.previous_position == 5
    assert features.positions_gained == 1

    assert features.rolling_mean_3 is None
    assert features.rolling_mean_5 is None

    assert features.consecutive_history_laps == 2


@pytest.mark.parametrize(
    ("previous_time", "current_time", "expected_delta"),
    [
        (100.0, 98.0, -2.0),
        (98.0, 100.0, 2.0),
        (95.0, 95.0, 0.0),
    ],
)
def test_lap_time_delta(
    previous_time: float,
    current_time: float,
    expected_delta: float,
) -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [previous_time, current_time],
    )[-1]

    assert features.lap_time_delta_seconds == expected_delta


def test_three_lap_rolling_mean() -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [100.0, 98.0, 97.0],
    )[-1]

    assert features.rolling_mean_3 == pytest.approx(295.0 / 3.0)

    assert features.rolling_mean_5 is None
    assert features.rolling_median_5 is None
    assert features.rolling_std_5 is None


def test_three_lap_window_slides_forward() -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [100.0, 98.0, 97.0, 96.0],
    )[-1]

    assert features.rolling_mean_3 == 97.0


def test_five_lap_rolling_statistics() -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [100.0, 98.0, 97.0, 96.0, 95.0],
    )[-1]

    assert features.rolling_mean_3 == 96.0
    assert features.rolling_mean_5 == pytest.approx(97.2)
    assert features.rolling_median_5 == 97.0

    assert features.rolling_std_5 == pytest.approx(math.sqrt(2.96))


def test_five_lap_window_evicts_oldest_observation() -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [100.0, 98.0, 97.0, 96.0, 95.0, 94.0],
    )[-1]

    assert features.rolling_mean_3 == 95.0
    assert features.rolling_mean_5 == 96.0
    assert features.rolling_median_5 == 96.0

    assert features.rolling_std_5 == pytest.approx(math.sqrt(2.0))

    assert features.consecutive_history_laps == 6


def test_constant_lap_times_have_zero_standard_deviation() -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [95.0] * 5,
    )[-1]

    assert features.rolling_mean_3 == 95.0
    assert features.rolling_mean_5 == 95.0
    assert features.rolling_median_5 == 95.0
    assert features.rolling_std_5 == 0.0


def test_population_standard_deviation() -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [90.0, 92.0, 94.0, 96.0, 98.0],
    )[-1]

    assert features.rolling_mean_5 == 94.0

    assert features.rolling_std_5 == pytest.approx(math.sqrt(8.0))


@pytest.mark.parametrize(
    "history_length",
    [1, 2, 3, 4, 5, 6, 20],
)
def test_feature_availability_thresholds(
    history_length: int,
) -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [95.0] * history_length,
    )[-1]

    assert (features.previous_lap_time_seconds is not None) == (history_length >= 2)

    assert (features.lap_time_delta_seconds is not None) == (history_length >= 2)

    assert (features.rolling_mean_3 is not None) == (history_length >= 3)

    assert (features.rolling_mean_5 is not None) == (history_length >= 5)

    assert (features.rolling_median_5 is not None) == (history_length >= 5)

    assert (features.rolling_std_5 is not None) == (history_length >= 5)

    assert features.consecutive_history_laps == history_length


def test_consecutive_history_is_not_capped_at_five() -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [95.0] * 100,
    )[-1]

    assert features.consecutive_history_laps == 100
    assert features.rolling_mean_5 == 95.0


def test_rolling_storage_is_bounded() -> None:
    state = _HistoricalState()

    _observe_times(
        state,
        [95.0] * 100,
    )

    assert len(state._history) == 5
    assert state._history.maxlen == 5


@pytest.mark.parametrize(
    ("previous_position", "current_position", "expected"),
    [
        (5, 3, 2),
        (3, 5, -2),
        (4, 4, 0),
        (None, 3, None),
        (3, None, None),
        (None, None, None),
    ],
)
def test_positions_gained(
    previous_position: int | None,
    current_position: int | None,
    expected: int | None,
) -> None:
    state = _HistoricalState()

    state.observe(
        _make_record(
            lap_number=1,
            position=previous_position,
        )
    )

    features = state.observe(
        _make_record(
            lap_number=2,
            position=current_position,
        )
    )

    assert features.previous_position == previous_position
    assert features.current_position == current_position
    assert features.positions_gained == expected

    assert features.consecutive_history_laps == 2


def test_missing_position_does_not_interrupt_history() -> None:
    state = _HistoricalState()

    records = [
        _make_record(
            lap_number=1,
            lap_time_seconds=98.0,
            position=5,
        ),
        _make_record(
            lap_number=2,
            lap_time_seconds=97.0,
            position=None,
        ),
        _make_record(
            lap_number=3,
            lap_time_seconds=96.0,
            position=3,
        ),
    ]

    features = [state.observe(record) for record in records]

    assert features[1].positions_gained is None
    assert features[2].positions_gained is None

    assert features[2].previous_position is None
    assert features[2].previous_lap_time_seconds == 97.0
    assert features[2].rolling_mean_3 == 97.0

    assert features[2].consecutive_history_laps == 3


def test_missing_position_is_not_forward_filled() -> None:
    state = _HistoricalState()

    state.observe(
        _make_record(
            lap_number=1,
            position=5,
        )
    )

    state.observe(
        _make_record(
            lap_number=2,
            position=None,
        )
    )

    features = state.observe(
        _make_record(
            lap_number=3,
            position=3,
        )
    )

    assert features.previous_position is None
    assert features.positions_gained is None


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
    state = _HistoricalState()

    record = _make_record().model_copy(update={"lap_time_seconds": invalid_time})

    with pytest.raises(
        ValueError,
        match="finite positive lap time",
    ):
        state.observe(record)


def test_invalid_observation_does_not_mutate_history() -> None:
    state = _HistoricalState()

    _observe_times(
        state,
        [100.0, 98.0],
    )

    invalid_record = _make_record(
        lap_number=3,
    ).model_copy(update={"lap_time_seconds": float("inf")})

    with pytest.raises(ValueError):
        state.observe(invalid_record)

    features = state.observe(
        _make_record(
            lap_number=3,
            lap_time_seconds=97.0,
        )
    )

    assert features.previous_lap_time_seconds == 98.0
    assert features.lap_time_delta_seconds == -1.0

    assert features.rolling_mean_3 == pytest.approx(295.0 / 3.0)

    assert features.consecutive_history_laps == 3


@pytest.mark.parametrize(
    "invalid_lap_number",
    [1, 2, 4, 10],
)
def test_non_consecutive_laps_are_rejected(
    invalid_lap_number: int,
) -> None:
    state = _HistoricalState()

    _observe_times(
        state,
        [100.0, 98.0],
    )

    with pytest.raises(
        ValueError,
        match="must be consecutive",
    ):
        state.observe(
            _make_record(
                lap_number=invalid_lap_number,
            )
        )


def test_gap_rejection_does_not_mutate_history() -> None:
    state = _HistoricalState()

    _observe_times(
        state,
        [100.0, 98.0],
    )

    with pytest.raises(ValueError):
        state.observe(
            _make_record(
                lap_number=5,
                lap_time_seconds=90.0,
            )
        )

    features = state.observe(
        _make_record(
            lap_number=3,
            lap_time_seconds=97.0,
        )
    )

    assert features.previous_lap_time_seconds == 98.0
    assert features.consecutive_history_laps == 3

    assert features.rolling_mean_3 == pytest.approx(295.0 / 3.0)


def test_reset_clears_all_consecutive_history() -> None:
    state = _HistoricalState()

    _observe_times(
        state,
        [100.0, 98.0, 97.0, 96.0, 95.0],
    )

    state.reset()

    features = state.observe(
        _make_record(
            lap_number=10,
            lap_time_seconds=94.0,
        )
    )

    assert features.previous_lap_time_seconds is None
    assert features.lap_time_delta_seconds is None

    assert features.rolling_mean_3 is None
    assert features.rolling_mean_5 is None
    assert features.rolling_median_5 is None
    assert features.rolling_std_5 is None

    assert features.previous_position is None
    assert features.positions_gained is None

    assert features.consecutive_history_laps == 1


def test_history_rebuilds_after_reset() -> None:
    state = _HistoricalState()

    _observe_times(
        state,
        [100.0, 98.0, 97.0],
    )

    state.reset()

    features = _observe_times(
        state,
        [94.0, 93.0, 92.0, 91.0, 90.0],
        start_lap=10,
    )[-1]

    assert features.previous_lap_time_seconds == 91.0
    assert features.rolling_mean_3 == 91.0
    assert features.rolling_mean_5 == 92.0
    assert features.rolling_median_5 == 92.0

    assert features.rolling_std_5 == pytest.approx(math.sqrt(2.0))

    assert features.consecutive_history_laps == 5


def test_reset_is_idempotent() -> None:
    state = _HistoricalState()

    state.reset()
    state.reset()

    features = state.observe(_make_record(lap_number=5))

    assert features.consecutive_history_laps == 1
    assert features.previous_lap_time_seconds is None


def test_history_can_start_after_lap_one() -> None:
    state = _HistoricalState()

    features = state.observe(
        _make_record(
            lap_number=20,
            lap_time_seconds=95.0,
        )
    )

    assert features.consecutive_history_laps == 1
    assert features.previous_lap_time_seconds is None


def test_independent_state_instances() -> None:
    first_state = _HistoricalState()
    second_state = _HistoricalState()

    _observe_times(
        first_state,
        [100.0, 98.0, 97.0],
    )

    second_features = second_state.observe(
        _make_record(
            driver_id="norris",
            lap_time_seconds=90.0,
        )
    )

    assert second_features.current_lap_time_seconds == 90.0
    assert second_features.previous_lap_time_seconds is None
    assert second_features.consecutive_history_laps == 1

    first_features = first_state.observe(
        _make_record(
            lap_number=4,
            lap_time_seconds=96.0,
        )
    )

    assert first_features.previous_lap_time_seconds == 97.0
    assert first_features.rolling_mean_3 == 97.0
    assert first_features.consecutive_history_laps == 4


def test_long_lap_times_are_preserved() -> None:
    state = _HistoricalState()

    features = _observe_times(
        state,
        [130.735, 1711.131, 105.0],
    )

    assert features[1].current_lap_time_seconds == 1711.131

    assert features[2].rolling_mean_3 == pytest.approx((130.735 + 1711.131 + 105.0) / 3.0)


def test_historical_snapshot_is_frozen() -> None:
    features = _HistoricalState().observe(_make_record())

    with pytest.raises(FrozenInstanceError):
        features.current_lap_time_seconds = 90.0


def test_future_observations_do_not_mutate_prior_snapshots() -> None:
    state = _HistoricalState()

    first = state.observe(
        _make_record(
            lap_number=1,
            lap_time_seconds=100.0,
        )
    )

    _observe_times(
        state,
        [98.0, 97.0, 96.0, 95.0, 94.0],
        start_lap=2,
    )

    assert first.current_lap_time_seconds == 100.0
    assert first.previous_lap_time_seconds is None
    assert first.rolling_mean_3 is None
    assert first.rolling_mean_5 is None
    assert first.consecutive_history_laps == 1


def test_input_record_is_not_modified() -> None:
    record = _make_record()

    original = record.model_dump_json()

    _HistoricalState().observe(record)

    assert record.model_dump_json() == original


def test_deterministic_historical_calculations() -> None:
    times = [
        100.0,
        98.0,
        97.0,
        96.0,
        95.0,
        94.0,
    ]

    first = _observe_times(
        _HistoricalState(),
        times,
    )

    second = _observe_times(
        _HistoricalState(),
        times,
    )

    assert first == second


def test_prefix_independence() -> None:
    times = [
        100.0,
        98.0,
        97.0,
        96.0,
        95.0,
        94.0,
        93.0,
        92.0,
    ]

    full_history = _observe_times(
        _HistoricalState(),
        times,
    )

    for prefix_length in range(1, len(times) + 1):
        prefix_history = _observe_times(
            _HistoricalState(),
            times[:prefix_length],
        )

        assert prefix_history == full_history[:prefix_length]


def test_rolling_statistics_against_mathematical_reference() -> None:
    times = [
        130.735,
        1711.131,
        105.0,
        98.5,
        97.2,
        96.8,
        97.4,
        95.9,
        96.1,
        94.8,
    ]

    features = _observe_times(
        _HistoricalState(),
        times,
    )

    for index, feature in enumerate(features):
        history = times[: index + 1]

        assert feature.current_lap_time_seconds == history[-1]

        assert feature.consecutive_history_laps == len(history)

        if len(history) >= 2:
            assert feature.previous_lap_time_seconds == history[-2]

            assert feature.lap_time_delta_seconds == (pytest.approx(history[-1] - history[-2]))

        if len(history) >= 3:
            window_three = history[-3:]

            expected_mean_three = sum(window_three) / 3.0

            assert feature.rolling_mean_3 == pytest.approx(expected_mean_three)

        if len(history) >= 5:
            window_five = history[-5:]

            expected_mean = sum(window_five) / 5.0

            expected_median = sorted(window_five)[2]

            expected_variance = sum((value - expected_mean) ** 2 for value in window_five) / 5.0

            expected_std = math.sqrt(expected_variance)

            assert feature.rolling_mean_5 == pytest.approx(expected_mean)

            assert feature.rolling_median_5 == expected_median

            assert feature.rolling_std_5 == pytest.approx(expected_std)
