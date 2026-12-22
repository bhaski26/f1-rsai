from datetime import UTC, datetime

import pandas as pd
import pytest
from pydantic import ValidationError

from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
)
from f1_rsai.data.fastf1_canonical import (
    FastF1CanonicalTransformer,
)


@pytest.fixture
def transformer():
    return FastF1CanonicalTransformer(
        season=2024,
        round_number=4,
        retrieved_at=datetime(
            2026,
            12,
            15,
            tzinfo=UTC,
        ),
        provider_version="3.10.0",
        manifest_sha256="1" * 64,
    )


@pytest.fixture
def drivers(transformer):
    return {
        number: CanonicalDriverEntry(
            session=transformer.session,
            provenance=transformer._provenance(f"driver:{number}"),
            driver_id=f"driver_{number}",
            driver_number=number,
        )
        for number in range(1, 8)
    }


@pytest.fixture
def results(transformer, drivers):
    inventory = (
        (1, 5400, 53, "Finished"),
        (2, 12.5, 53, "Finished"),
        (3, 1.6, 52, "Lapped"),
        (4, None, 10, "Retired"),
        (5, 0, 53, "Finished"),
        (6, -5, 53, "Finished"),
        (7, 8.5, 52, "+1 Lap"),
    )

    frame = pd.DataFrame(
        [
            {
                "DriverNumber": str(number),
                "Position": number,
                "ClassifiedPosition": str(number),
                "GridPosition": number,
                "Laps": laps,
                "Time": (pd.Timedelta(seconds=seconds) if seconds is not None else pd.NaT),
                "Points": 0,
                "Status": status,
            }
            for number, seconds, laps, status in inventory
        ]
    )

    return {
        record.driver_number: record
        for record in transformer._results(
            frame,
            drivers,
        )
    }


def test_winner_elapsed_time(results):
    winner = results[1]

    assert winner.race_time_seconds == 5400
    assert winner.provider_result_time_seconds == 5400
    assert winner.gap_to_winner_seconds is None


def test_nonwinner_time_gap(results):
    runner_up = results[2]

    assert runner_up.race_time_seconds is None
    assert runner_up.gap_to_winner_seconds == 12.5
    assert runner_up.provider_result_time_seconds == 12.5


def test_lapped_driver_time_preserved_without_gap(results):
    lapped = results[3]

    assert lapped.race_time_seconds is None
    assert lapped.gap_to_winner_seconds is None
    assert lapped.provider_result_time_seconds == 1.6


def test_retired_driver_missing_time(results):
    retired = results[4]

    assert retired.race_time_seconds is None
    assert retired.gap_to_winner_seconds is None
    assert retired.provider_result_time_seconds is None


def test_zero_gap_preserved_by_transformer(results):
    tied = results[5]

    assert tied.race_time_seconds is None
    assert tied.gap_to_winner_seconds == 0
    assert tied.provider_result_time_seconds == 0


def test_negative_provider_time_rejected(results):
    invalid = results[6]

    assert invalid.race_time_seconds is None
    assert invalid.gap_to_winner_seconds is None
    assert invalid.provider_result_time_seconds is None


def test_lap_deficit_status_not_interpreted_as_gap(results):
    lapped = results[7]

    assert lapped.gap_to_winner_seconds is None
    assert lapped.provider_result_time_seconds == 8.5


def test_result_inventory_preserved(results):
    assert len(results) == 7
    assert results[3].completed_laps == 52
    assert results[4].status == "Retired"


@pytest.mark.parametrize(
    "field",
    [
        "gap_to_winner_seconds",
        "provider_result_time_seconds",
    ],
)
@pytest.mark.parametrize(
    "invalid",
    [
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_result_time_rejected(
    results,
    field,
    invalid,
):
    payload = results[2].model_dump()

    payload[field] = invalid

    with pytest.raises(ValidationError):
        type(results[2]).model_validate(payload)
