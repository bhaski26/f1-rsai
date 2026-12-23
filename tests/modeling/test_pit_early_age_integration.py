"""Verify strict-domain pit strategy forecasting."""

from dataclasses import replace

import pytest
from test_pit_race_time import (
    make_anchor,
    make_pit_loss,
    make_plan,
)
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_compound_normalization import (
    PitCompoundNormalizer,
    PitCompoundState,
)
from f1_rsai.modeling.pit_early_age_bridge import (
    PitEarlyAgePolicy,
    PitEarlyAgePrediction,
)
from f1_rsai.modeling.pit_lap_pace import PitLapPaceEngine
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_race_time import PitRaceTimeEvaluator
from f1_rsai.modeling.pit_strategy_constraints import (
    PitStrategyConstraints,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PlannedPitStop,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyDomainError,
)

HARD = TyreDegradationCompound.HARD

POLICY = PitEarlyAgePolicy(
    maximum_bridge_laps=20.0,
    maximum_rate_seconds_per_lap=1.0,
)


@pytest.fixture(scope="module")
def inference():
    engine = make_inference_engine()

    return type(engine)(
        replace(
            engine.artifact,
            allow_extrapolation=False,
        )
    )


def make_pace(inference):
    return PitLapPaceEngine(
        inference,
        make_anchor(),
        HARD,
        early_age_policy=POLICY,
    )


def make_evaluator(inference):
    return PitRaceTimeEvaluator(
        make_pace(inference),
        make_pit_loss(),
        constraints=PitStrategyConstraints(
            minimum_distinct_compounds=1,
        ),
    )


def test_strict_artifact_remains_strict(inference):
    before = inference.artifact.fingerprint()

    make_pace(inference)

    assert not inference.artifact.allow_extrapolation
    assert inference.artifact.fingerprint() == before


def test_explicit_policy_required(inference):
    with pytest.raises(TyreHierarchyDomainError):
        PitLapPaceEngine(
            inference,
            make_anchor(),
            HARD,
        )


def test_fresh_tyre_forecast(inference):
    pace = make_pace(inference)

    result = pace.predict(
        race_lap=21,
        tyre=StrategyTyreSet("FRESH", HARD, 0),
        tyre_age_laps=1,
    )

    assert result.tyre_age_laps == 1
    assert result.lap_time_seconds > 0
    assert isinstance(
        result.tyre_prediction,
        PitEarlyAgePrediction,
    )


def test_used_tyre_forecast(inference):
    result = make_pace(inference).predict(
        race_lap=21,
        tyre=StrategyTyreSet("USED", HARD, 3),
        tyre_age_laps=4,
    )

    assert result.tyre_age_laps == 4
    assert result.lap_time_seconds > 0


def test_late_domain_rejection(inference):
    curve = inference.artifact.curve_for(HARD)

    with pytest.raises(TyreHierarchyDomainError):
        make_pace(inference).predict(
            race_lap=21,
            tyre=StrategyTyreSet("OLD", HARD, 0),
            tyre_age_laps=int(curve.maximum_observed_age_laps) + 1,
        )


def test_signed_early_normalization(inference):
    normalizer = PitCompoundNormalizer(
        inference,
        reference_age_laps=5.0,
        early_age_policy=POLICY,
    )

    result = normalizer.normalize(
        PitCompoundState(
            HARD,
            1.0,
            "D00",
            "circuit_a",
        )
    )

    assert result.signed_degradation_seconds < 0


def test_normalization_reference_identity(inference):
    normalizer = PitCompoundNormalizer(
        inference,
        reference_age_laps=5.0,
        early_age_policy=POLICY,
    )

    result = normalizer.normalize(
        PitCompoundState(
            HARD,
            5.0,
            "D00",
            "circuit_a",
        )
    )

    assert result.signed_degradation_seconds == 0


def test_fresh_tyre_race_forecast(inference):
    plan = make_plan(
        PlannedPitStop(25, "H02"),
    )

    result = make_evaluator(inference).evaluate(plan)

    assert result.future_pit_stops == 1
    assert result.remaining_race_time_seconds > 0

    lap = next(lap for lap in result.laps if lap.race_lap == 26)

    assert lap.tyre_age_laps == 1
    assert isinstance(
        lap.tyre_prediction,
        PitEarlyAgePrediction,
    )


def test_forecast_normalization_consistency(inference):
    result = make_evaluator(inference).evaluate(make_plan(PlannedPitStop(25, "H02")))

    for lap in result.laps:
        assert lap.normalized_change is not None

        assert lap.normalized_change.total_change_seconds == (
            pytest.approx(lap.tyre_change_seconds)
        )


def test_forecast_determinism(inference):
    evaluator = make_evaluator(inference)
    plan = make_plan(PlannedPitStop(25, "H02"))

    first = evaluator.evaluate(plan)
    second = evaluator.evaluate(plan)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_optimizer_with_strict_artifact(inference):
    plan = make_plan()

    optimizer = PitStrategyOptimizer(
        make_evaluator(inference),
        PitOptimizationConfig(
            minimum_stops=1,
            maximum_stops=1,
            minimum_pit_lap=24,
            maximum_pit_lap=26,
        ),
    )

    result = optimizer.optimize(
        plan.race_state,
        plan.inventory,
    )

    assert result.evaluated_candidates > 0
    assert result.best_strategy is not None
    assert result.search_complete
    assert not result.deployment_authorized


def test_remounting_with_strict_artifact(inference):
    original = make_plan()

    plan = replace(
        original,
        allow_remounting=True,
        stops=(
            PlannedPitStop(22, "H02"),
            PlannedPitStop(
                25,
                original.race_state.current_tyre.set_id,
            ),
        ),
    )

    result = make_evaluator(inference).evaluate(plan)

    assert result.future_pit_stops == 2

    lap = next(lap for lap in result.laps if lap.race_lap == 26)

    assert lap.tyre_age_laps == 13


def test_early_age_evidence_preserved(inference):
    result = make_pace(inference).predict(
        race_lap=21,
        tyre=StrategyTyreSet("FRESH", HARD, 0),
        tyre_age_laps=1,
    )

    prediction = result.tyre_prediction

    assert isinstance(prediction, PitEarlyAgePrediction)
    assert prediction.policy == POLICY
    assert prediction.payload()["historically_validated"] is False
    assert not prediction.deployment_authorized
