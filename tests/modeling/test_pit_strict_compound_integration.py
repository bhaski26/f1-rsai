"""Verify strict-domain cross-compound strategy forecasts."""

from dataclasses import replace

import pytest
from test_pit_race_time import make_pit_loss, make_plan
from test_tyre_hierarchical_model import make_config, make_inventory
from tyre_offset_fixtures import make_offset_dataset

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
from f1_rsai.modeling.pit_race_time_contract import PitPaceAnchor
from f1_rsai.modeling.pit_strategy_constraints import (
    PitStrategyConstraints,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_strategy_optimizer import PitStrategyOptimizer
from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetConfig,
)
from f1_rsai.modeling.tyre_compound_offset_model import (
    TyreCompoundOffsetModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)
from f1_rsai.modeling.tyre_hierarchical_model import TyreHierarchicalModel
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyArtifactBuilder,
    TyreHierarchyDomainError,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT

POLICY = PitEarlyAgePolicy(
    maximum_bridge_laps=20.0,
    maximum_rate_seconds_per_lap=1.0,
)


@pytest.fixture(scope="module")
def models():
    dataset, context = make_offset_dataset()

    fitted = TyreHierarchicalModel(make_config(allow_extrapolation=False)).fit(
        dataset,
        make_inventory(dataset),
    )

    artifact = TyreHierarchyArtifactBuilder().build(fitted)
    inference = TyreHierarchyInferenceEngine(artifact)

    offsets = TyreCompoundOffsetModel(
        TyreCompoundOffsetConfig(
            reference_age_laps=5,
            minimum_matched_drivers=2,
            minimum_matched_pairs=6,
            maximum_race_lap_distance=60,
        ),
        context_config=context,
    ).fit(dataset)

    return inference, offsets


def make_inputs():
    original = make_plan()

    state = replace(
        original.race_state,
        driver_id="D0",
    )

    inventory = StrategyTyreInventory(
        (
            StrategyTyreSet("STRICT_HARD", HARD, 0),
            StrategyTyreSet("STRICT_MEDIUM", MEDIUM, 0),
            StrategyTyreSet("STRICT_SOFT", SOFT, 0),
            StrategyTyreSet("STRICT_USED", MEDIUM, 3),
        )
    )

    return state, inventory


def make_pace(models):
    inference, offsets = models
    state, _ = make_inputs()

    anchor = PitPaceAnchor(
        driver_id=state.driver_id,
        circuit_id=state.circuit_id,
        race_lap=state.completed_laps,
        lap_time_seconds=90.0,
        tyre_age_laps=state.current_tyre.age_laps,
    )

    return PitLapPaceEngine(
        inference,
        anchor,
        HARD,
        offsets=offsets,
        early_age_policy=POLICY,
    )


def make_evaluator(models):
    return PitRaceTimeEvaluator(
        make_pace(models),
        make_pit_loss(),
        constraints=PitStrategyConstraints(
            minimum_distinct_compounds=2,
        ),
    )


def make_strict_plan(*stops):
    state, inventory = make_inputs()

    return replace(
        make_plan(),
        race_state=state,
        inventory=inventory,
        stops=stops,
    )


@pytest.mark.parametrize("compound", [MEDIUM, SOFT])
def test_fresh_cross_compound_forecast(models, compound):
    result = make_pace(models).predict(
        race_lap=21,
        tyre=StrategyTyreSet("FRESH", compound, 0),
        tyre_age_laps=1,
    )

    assert result.compound == compound
    assert result.tyre_age_laps == 1
    assert result.lap_time_seconds > 0
    assert result.reference_translation is not None
    assert result.normalized_change is not None

    assert result.normalized_change.total_change_seconds == (
        pytest.approx(result.tyre_change_seconds)
    )


@pytest.mark.parametrize("compound", [MEDIUM, SOFT])
def test_used_cross_compound_forecast(models, compound):
    result = make_pace(models).predict(
        race_lap=21,
        tyre=StrategyTyreSet("USED", compound, 3),
        tyre_age_laps=4,
    )

    assert result.tyre_age_laps == 4
    assert result.normalized_change is not None

    assert result.normalized_change.total_change_seconds == (
        pytest.approx(result.tyre_change_seconds)
    )


def test_signed_cross_compound_antisymmetry(models):
    inference, offsets = models

    normalizer = PitCompoundNormalizer(
        inference,
        offsets=offsets,
        early_age_policy=POLICY,
    )

    baseline = PitCompoundState(
        HARD,
        10.0,
        "D0",
        "circuit_a",
    )

    scenario = PitCompoundState(
        MEDIUM,
        1.0,
        "D0",
        "circuit_a",
    )

    forward = normalizer.compare(baseline, scenario)
    reverse = normalizer.compare(scenario, baseline)

    assert forward.total_change_seconds == pytest.approx(-reverse.total_change_seconds)


def test_cross_compound_transitivity(models):
    inference, offsets = models

    normalizer = PitCompoundNormalizer(
        inference,
        offsets=offsets,
        early_age_policy=POLICY,
    )

    hard = PitCompoundState(
        HARD,
        10.0,
        "D0",
        "circuit_a",
    )

    medium = PitCompoundState(
        MEDIUM,
        1.0,
        "D0",
        "circuit_a",
    )

    soft = PitCompoundState(
        SOFT,
        4.0,
        "D0",
        "circuit_a",
    )

    first = normalizer.compare(hard, medium)
    second = normalizer.compare(medium, soft)
    direct = normalizer.compare(hard, soft)

    assert direct.total_change_seconds == pytest.approx(
        first.total_change_seconds + second.total_change_seconds
    )


@pytest.mark.parametrize("compound", [HARD, MEDIUM, SOFT])
def test_late_domain_rejected(models, compound):
    inference, _ = models

    curve = inference.artifact.curve_for(compound)

    with pytest.raises(TyreHierarchyDomainError):
        make_pace(models).predict(
            race_lap=21,
            tyre=StrategyTyreSet("OLD", compound, 0),
            tyre_age_laps=int(curve.maximum_observed_age_laps) + 1,
        )


@pytest.mark.parametrize(
    "set_id",
    ["STRICT_MEDIUM", "STRICT_SOFT", "STRICT_USED"],
)
def test_cross_compound_race_forecast(models, set_id):
    plan = make_strict_plan(
        PlannedPitStop(25, set_id),
    )

    result = make_evaluator(models).evaluate(plan)

    assert result.future_pit_stops == 1
    assert result.remaining_race_time_seconds > 0
    assert result.feasibility.feasible

    for lap in result.laps:
        assert lap.normalized_change is not None

        assert lap.normalized_change.total_change_seconds == (
            pytest.approx(lap.tyre_change_seconds)
        )


def test_two_stop_cross_compound_forecast(models):
    plan = make_strict_plan(
        PlannedPitStop(23, "STRICT_MEDIUM"),
        PlannedPitStop(27, "STRICT_SOFT"),
    )

    result = make_evaluator(models).evaluate(plan)

    assert result.future_pit_stops == 2

    assert {lap.compound for lap in result.laps} == {
        HARD,
        MEDIUM,
        SOFT,
    }


def test_cross_compound_remounting(models):
    state, _ = make_inputs()

    plan = replace(
        make_strict_plan(),
        allow_remounting=True,
        stops=(
            PlannedPitStop(22, "STRICT_MEDIUM"),
            PlannedPitStop(25, state.current_tyre.set_id),
            PlannedPitStop(27, "STRICT_MEDIUM"),
        ),
    )

    result = make_evaluator(models).evaluate(plan)

    ages = {lap.race_lap: lap.tyre_age_laps for lap in result.laps}

    assert result.future_pit_stops == 3
    assert ages[26] == 13
    assert ages[28] == 4


def test_cross_compound_optimizer(models):
    state, inventory = make_inputs()

    optimizer = PitStrategyOptimizer(
        make_evaluator(models),
        PitOptimizationConfig(
            minimum_stops=1,
            maximum_stops=1,
            minimum_pit_lap=24,
            maximum_pit_lap=26,
        ),
    )

    result = optimizer.optimize(state, inventory)

    assert result.generated_candidates == 12
    assert result.evaluated_candidates == 9
    assert result.infeasible_candidates == 3
    assert result.model_domain_candidates == 0
    assert result.best_strategy is not None
    assert result.search_complete
    assert not result.deployment_authorized


def test_forecast_determinism(models):
    evaluator = make_evaluator(models)

    plan = make_strict_plan(
        PlannedPitStop(25, "STRICT_MEDIUM"),
    )

    first = evaluator.evaluate(plan)
    second = evaluator.evaluate(plan)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_artifact_and_offsets_unchanged(models):
    inference, offsets = models

    artifact_before = inference.artifact.fingerprint()
    offsets_before = offsets.fingerprint()

    make_evaluator(models).evaluate(
        make_strict_plan(
            PlannedPitStop(25, "STRICT_MEDIUM"),
        )
    )

    assert inference.artifact.fingerprint() == artifact_before
    assert offsets.fingerprint() == offsets_before
    assert not inference.artifact.allow_extrapolation


def test_assumption_provenance(models):
    result = make_pace(models).predict(
        race_lap=21,
        tyre=StrategyTyreSet("FRESH", MEDIUM, 0),
        tyre_age_laps=1,
    )

    prediction = result.tyre_prediction

    assert isinstance(prediction, PitEarlyAgePrediction)
    assert prediction.policy == POLICY
    assert prediction.payload()["historically_validated"] is False
    assert not prediction.deployment_authorized
