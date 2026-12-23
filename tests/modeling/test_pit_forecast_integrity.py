"""Regression tests for forecast condition and evidence integrity."""

from dataclasses import replace

import pytest
from test_pit_race_time import (
    make_anchor,
    make_evaluator,
    make_pit_loss,
    make_plan,
)
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_lap_pace import PitLapPaceEngine
from f1_rsai.modeling.pit_loss_contract import PitLossRequest
from f1_rsai.modeling.pit_offset_reference import PitOffsetDomainError
from f1_rsai.modeling.pit_race_time_contract import PitRaceTimeError
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    PlannedPitStop,
)
from f1_rsai.modeling.pit_strategy_optimizer import PitStrategyOptimizer
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import TyreHierarchyDomainError

HARD = TyreDegradationCompound.HARD


@pytest.fixture(scope="module")
def inference():
    fitted = make_inference_engine()

    return type(fitted)(
        replace(
            fitted.artifact,
            allow_extrapolation=True,
        )
    )


@pytest.mark.parametrize(
    "condition",
    [
        PitTrackCondition.YELLOW,
        PitTrackCondition.SAFETY_CAR,
        PitTrackCondition.VIRTUAL_SAFETY_CAR,
        PitTrackCondition.RED,
        PitTrackCondition.UNKNOWN,
    ],
)
def test_non_green_state_rejected(inference, condition):
    plan = make_plan()

    changed = replace(
        plan,
        race_state=replace(
            plan.race_state,
            track_condition=condition,
        ),
    )

    with pytest.raises(PitRaceTimeError):
        make_evaluator(inference).evaluate(changed)


def test_green_state_accepted(inference):
    result = make_evaluator(inference).evaluate(make_plan())

    assert result.future_laps == 10
    assert result.remaining_race_time_seconds > 0.0


def test_non_green_explicit_condition_rejected(inference):
    with pytest.raises(PitRaceTimeError):
        make_evaluator(inference).evaluate(
            make_plan(),
            condition=PitTrackCondition.SAFETY_CAR,
        )


def test_additional_delay_tampering_rejected(inference):
    result = make_evaluator(inference).evaluate(make_plan(PlannedPitStop(25, "H02")))

    changed_loss = make_pit_loss().predict(
        PitLossRequest(
            circuit_id="circuit_a",
            race_lap=25,
            condition=PitTrackCondition.GREEN,
            additional_delay_seconds=2.0,
        )
    )

    with pytest.raises(
        PitRaceTimeError,
        match="additional pit delay",
    ):
        replace(
            result,
            pit_losses=(changed_loss,),
        )


def test_missing_offsets_typed_rejection(inference):
    with pytest.raises(PitOffsetDomainError):
        make_evaluator(inference).evaluate(make_plan(PlannedPitStop(25, "M01")))


def test_missing_offsets_candidate_classification(inference):
    optimizer = PitStrategyOptimizer(make_evaluator(inference))

    outcome = optimizer.evaluate_candidate(make_plan(PlannedPitStop(25, "M01")))

    assert outcome.status.value == "model_domain"
    assert outcome.result is None
    assert outcome.reason is not None


def test_missing_offsets_do_not_abort_optimizer(inference):
    optimizer = PitStrategyOptimizer(make_evaluator(inference))

    plan = make_plan()

    result = optimizer.optimize(
        plan.race_state,
        plan.inventory,
    )

    assert result.evaluated_candidates > 0
    assert result.model_domain_candidates > 0
    assert result.best_strategy is not None
    assert not result.all_feasible_candidates_scored


def test_strict_artifact_not_silently_extrapolated():
    fitted = make_inference_engine()

    strict = type(fitted)(
        replace(
            fitted.artifact,
            allow_extrapolation=False,
        )
    )

    with pytest.raises(TyreHierarchyDomainError):
        PitLapPaceEngine(
            strict,
            make_anchor(),
            HARD,
        )

    assert strict.artifact.allow_extrapolation is False


def test_original_artifact_unchanged():
    fitted = make_inference_engine()
    fingerprint = fitted.artifact.fingerprint()

    modified = type(fitted)(
        replace(
            fitted.artifact,
            allow_extrapolation=True,
        )
    )

    assert modified.artifact.allow_extrapolation
    assert fitted.artifact.fingerprint() == fingerprint


def test_valid_forecast_deterministic(inference):
    evaluator = make_evaluator(inference)

    plan = make_plan(PlannedPitStop(25, "H02"))

    first = evaluator.evaluate(plan)
    second = evaluator.evaluate(plan)

    assert first.fingerprint() == second.fingerprint()


def test_forecast_evidence_restrictions(inference):
    result = make_evaluator(inference).evaluate(make_plan())

    payload = result.payload()

    assert payload["historically_validated"] is False
    assert payload["coverage_calibrated"] is False
    assert payload["deployment_authorized"] is False
