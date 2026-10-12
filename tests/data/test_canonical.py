from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from f1_rsai.data.canonical import (
    CanonicalLapRecord,
    QualityFlag,
)


@pytest.fixture
def valid_lap_data() -> dict:
    """Return a valid canonical lap record."""

    return {
        "season": 2024,
        "round": 4,
        "driver_id": "max_verstappen",
        "lap_number": 20,
        "lap_time_seconds": 92.456,
        "position": 1,
        "source": "jolpica",
        "source_record_id": "2024:4:max_verstappen:20",
        "retrieved_at": datetime(
            2026,
            9,
            22,
            6,
            1,
            21,
            tzinfo=UTC,
        ),
        "quality_flag": QualityFlag.VALID,
    }


def test_valid_canonical_lap_is_created(
    valid_lap_data: dict,
) -> None:
    record = CanonicalLapRecord(**valid_lap_data)

    assert record.season == 2024
    assert record.round == 4
    assert record.driver_id == "max_verstappen"
    assert record.lap_number == 20
    assert record.lap_time_seconds == 92.456


def test_retrieved_at_is_normalized_to_utc(
    valid_lap_data: dict,
) -> None:
    record = CanonicalLapRecord(**valid_lap_data)

    assert record.retrieved_at.utcoffset().total_seconds() == 0


def test_naive_retrieval_timestamp_is_rejected(
    valid_lap_data: dict,
) -> None:
    valid_lap_data["retrieved_at"] = datetime(  # noqa: DTZ001
        2026,
        9,
        22,
        6,
        1,
        21,
    )

    with pytest.raises(ValidationError):
        CanonicalLapRecord(**valid_lap_data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("season", 1949),
        ("round", 0),
        ("driver_id", ""),
        ("lap_number", 0),
        ("lap_time_seconds", 0),
        ("position", 0),
    ],
)
def test_invalid_field_values_are_rejected(
    valid_lap_data: dict,
    field: str,
    value: object,
) -> None:
    valid_lap_data[field] = value

    with pytest.raises(ValidationError):
        CanonicalLapRecord(**valid_lap_data)


def test_missing_lap_time_can_be_represented(
    valid_lap_data: dict,
) -> None:
    valid_lap_data["lap_time_seconds"] = None
    valid_lap_data["quality_flag"] = QualityFlag.MISSING

    record = CanonicalLapRecord(**valid_lap_data)

    assert record.lap_time_seconds is None
    assert record.quality_flag == QualityFlag.MISSING


def test_unknown_fields_are_rejected(
    valid_lap_data: dict,
) -> None:
    valid_lap_data["unexpected_field"] = "not allowed"

    with pytest.raises(ValidationError):
        CanonicalLapRecord(**valid_lap_data)


def test_canonical_record_is_immutable(
    valid_lap_data: dict,
) -> None:
    record = CanonicalLapRecord(**valid_lap_data)

    with pytest.raises(ValidationError):
        record.lap_number = 21  # type: ignore[misc]
