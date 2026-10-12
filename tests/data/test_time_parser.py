import pytest

from f1_rsai.data.time_parser import (
    LapTimeParseError,
    parse_lap_time_seconds,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1:32.456", 92.456),
        ("2:05.125", 125.125),
        ("59.875", 59.875),
        ("1:00.000", 60.0),
        ("0:30.500", 30.5),
    ],
)
def test_valid_lap_times_are_converted(
    value: str,
    expected: float,
) -> None:
    result = parse_lap_time_seconds(value)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "   ",
    ],
)
def test_missing_lap_times_return_none(
    value: str | None,
) -> None:
    assert parse_lap_time_seconds(value) is None


@pytest.mark.parametrize(
    "value",
    [
        "abc",
        "1:60.000",
        "-1:30.000",
        "1:2:3.000",
        "1:",
        ":30.000",
        "nan",
        "inf",
        "0",
        "-1.5",
    ],
)
def test_invalid_lap_times_raise_error(
    value: str,
) -> None:
    with pytest.raises(LapTimeParseError):
        parse_lap_time_seconds(value)
