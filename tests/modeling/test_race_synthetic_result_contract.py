"""Regression coverage for synthetic race-time result validation."""

from dataclasses import replace

import pytest
import test_race_synthetic_optimizer_bridge as fixtures

from f1_rsai.modeling.pit_race_time import (
    anchor_age_matches,
)
from f1_rsai.modeling.pit_race_time_contract import (
    PitRaceTimeError,
)


def make_result():
    context = fixtures.make_context()

    optimizer = fixtures.make_bridge().optimizer(context)

    result = optimizer.optimize(
        context.snapshot.race_state,
        context.snapshot.inventory,
    )

    assert result.best_strategy is not None

    return result.best_strategy


@pytest.mark.parametrize(
    ("anchor_age", "physical_age", "synthetic_age", "expected"),
    [
        (1, 0, None, False),
        (1, 0, 0, True),
        (1, 0, 1, False),
        (2, 0, 0, False),
        (1, 1, None, True),
        (1, 1, 1, True),
        (3, 3, None, True),
        (3, 3, 3, True),
        (3, 3, 0, False),
        (3, 3, 2, False),
        (2, 3, 3, False),
    ],
)
def test_anchor_age_validation(
    anchor_age,
    physical_age,
    synthetic_age,
    expected,
):
    assert (
        anchor_age_matches(
            anchor_age,
            physical_age,
            synthetic_age,
        )
        is expected
    )


def test_synthetic_result_preserves_physical_age():
    result = make_result()

    assert result.synthetic_anchor

    assert result.synthetic_anchor_physical_age_laps == 0

    assert result.plan.race_state.current_tyre.age_laps == 0

    assert result.laps[0].anchor.tyre_age_laps == 1

    assert result.laps[0].tyre_age_laps == 1


def test_synthetic_result_records_provenance():
    result = make_result()

    payload = result.payload()

    assert payload["anchor_kind"] == "synthetic_model_reference"

    assert payload["synthetic_anchor_physical_age_laps"] == 0

    assert payload["observed_anchor"] is False

    assert payload["deployment_authorized"] is False


def test_synthetic_result_rejects_removed_authorization():
    result = make_result()

    with pytest.raises(
        PitRaceTimeError,
        match="Forecast anchor age mismatch",
    ):
        replace(
            result,
            synthetic_anchor_physical_age_laps=None,
        )


@pytest.mark.parametrize(
    "age",
    [1, 2, 5],
)
def test_synthetic_result_rejects_wrong_physical_age(age):
    result = make_result()

    with pytest.raises(
        PitRaceTimeError,
        match="Forecast anchor age mismatch",
    ):
        replace(
            result,
            synthetic_anchor_physical_age_laps=age,
        )


@pytest.mark.parametrize(
    "age",
    [-1, True, 0.5, "0"],
)
def test_synthetic_result_rejects_invalid_authorization(age):
    result = make_result()

    with pytest.raises(
        PitRaceTimeError,
        match="Invalid synthetic anchor physical age",
    ):
        replace(
            result,
            synthetic_anchor_physical_age_laps=age,
        )


def test_synthetic_result_time_conservation():
    result = make_result()

    expected = sum(lap.lap_time_seconds for lap in result.laps) + sum(
        loss.loss_seconds for loss in result.pit_losses
    )

    assert result.remaining_race_time_seconds == pytest.approx(expected)


def test_synthetic_result_reproducibility():
    first = make_result()
    second = make_result()

    assert first == second
    assert first.fingerprint() == second.fingerprint()
