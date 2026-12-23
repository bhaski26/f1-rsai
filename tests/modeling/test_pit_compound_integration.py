"""End-to-end fitted multi-compound strategy regression tests."""

from dataclasses import replace

import pytest
from test_pit_race_time import (
    make_anchor,
    make_pit_loss,
    make_state,
)
from test_tyre_hierarchical_model import (
    make_config,
    make_inventory,
)
from tyre_offset_fixtures import make_offset_dataset

from f1_rsai.modeling.pit_lap_pace import PitLapPaceEngine
from f1_rsai.modeling.pit_offset_reference import (
    PitOffsetDomainError,
    PitOffsetReferenceTranslator,
)
from f1_rsai.modeling.pit_race_time import PitRaceTimeEvaluator
from f1_rsai.modeling.pit_race_time_contract import PitRaceTimeError
from f1_rsai.modeling.pit_strategy_constraints import PitStrategyConstraints
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_strategy_optimizer import PitStrategyOptimizer
from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetConfig,
    TyreCompoundOffsetStatus,
)
from f1_rsai.modeling.tyre_compound_offset_model import (
    TyreCompoundOffsetModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)
from f1_rsai.modeling.tyre_hierarchical_model import TyreHierarchicalModel
from f1_rsai.modeling.tyre_hierarchy_artifact import TyreHierarchyArtifactBuilder
from f1_rsai.modeling.tyre_hierarchy_inference import TyreHierarchyInferenceEngine

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT


@pytest.fixture(scope="module")
def fitted_models():
    dataset, context = make_offset_dataset()

    hierarchy = TyreHierarchicalModel(make_config(allow_extrapolation=True)).fit(
        dataset,
        make_inventory(dataset),
    )

    artifact = TyreHierarchyArtifactBuilder().build(hierarchy)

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


def make_inventory_sets():
    return StrategyTyreInventory(
        (
            StrategyTyreSet("H02", HARD, 0),
            StrategyTyreSet("M01", MEDIUM, 0),
            StrategyTyreSet("S01", SOFT, 0),
            StrategyTyreSet("M02", MEDIUM, 3),
        )
    )


def make_plan(*stops):
    return PitStrategyPlan(
        race_state=replace(
            make_state(),
            driver_id="D0",
        ),
        inventory=make_inventory_sets(),
        stops=tuple(stops),
    )


def make_evaluator(models, *, minimum_compounds=1):
    inference, offsets = models

    pace = PitLapPaceEngine(
        inference,
        replace(
            make_anchor(),
            driver_id="D0",
        ),
        HARD,
        offsets=offsets,
    )

    return PitRaceTimeEvaluator(
        pace,
        make_pit_loss(),
        constraints=PitStrategyConstraints(
            minimum_distinct_compounds=minimum_compounds,
        ),
    )


def translate(models, baseline=HARD, scenario=MEDIUM):
    inference, offsets = models

    return PitOffsetReferenceTranslator(
        inference,
        offsets,
    ).translate(
        baseline,
        scenario,
        driver_id="D0",
        circuit_id="circuit_a",
    )


@pytest.mark.parametrize("compound", [MEDIUM, SOFT])
def test_fitted_offset_available(fitted_models, compound):
    _, offsets = fitted_models

    estimate = offsets.estimate_for(compound)

    assert estimate.status is TyreCompoundOffsetStatus.ESTIMATED
    assert estimate.offset_seconds is not None


@pytest.mark.parametrize("compound", [MEDIUM, SOFT])
def test_reference_translation_identity(fitted_models, compound):
    result = translate(fitted_models, HARD, compound)

    assert result.translated_difference_seconds == pytest.approx(
        result.fitted_difference_seconds
        - result.scenario.degradation_seconds
        + result.baseline.degradation_seconds
    )


def test_reference_translation_antisymmetry(fitted_models):
    forward = translate(fitted_models, HARD, MEDIUM)
    reverse = translate(fitted_models, MEDIUM, HARD)

    assert forward.translated_difference_seconds == pytest.approx(
        -reverse.translated_difference_seconds
    )


def test_reference_translation_transitivity(fitted_models):
    hm = translate(fitted_models, HARD, MEDIUM)
    ms = translate(fitted_models, MEDIUM, SOFT)
    hs = translate(fitted_models, HARD, SOFT)

    assert hs.translated_difference_seconds == pytest.approx(
        hm.translated_difference_seconds + ms.translated_difference_seconds
    )


def test_same_compound_translation_zero(fitted_models):
    result = translate(fitted_models, HARD, HARD)

    assert result.translated_difference_seconds == pytest.approx(0.0)


def test_translation_deterministic(fitted_models):
    first = translate(fitted_models)
    second = translate(fitted_models)

    assert first.fingerprint() == second.fingerprint()


def test_translation_tampering_rejected(fitted_models):
    result = translate(fitted_models)

    with pytest.raises(PitRaceTimeError):
        replace(
            result,
            translated_difference_seconds=999.0,
        )


def test_dataset_mismatch_rejected(fitted_models):
    inference, offsets = fitted_models

    with pytest.raises(PitRaceTimeError, match="dataset mismatch"):
        PitOffsetReferenceTranslator(
            inference,
            replace(
                offsets,
                adjusted_dataset_fingerprint="a" * 64,
            ),
        )


@pytest.mark.parametrize(
    ("set_id", "compound"),
    [
        ("M01", MEDIUM),
        ("S01", SOFT),
    ],
)
def test_fresh_cross_compound_forecast(
    fitted_models,
    set_id,
    compound,
):
    result = make_evaluator(fitted_models).evaluate(make_plan(PlannedPitStop(25, set_id)))

    first_new_lap = result.laps[5]

    assert first_new_lap.compound is compound
    assert first_new_lap.tyre_age_laps == 1
    assert first_new_lap.reference_translation is not None
    assert result.future_laps == 10
    assert result.total_pit_loss_seconds == 21.0


def test_used_cross_compound_forecast(fitted_models):
    result = make_evaluator(fitted_models).evaluate(make_plan(PlannedPitStop(25, "M02")))

    assert result.laps[5].tyre_age_laps == 4
    assert result.laps[5].compound is MEDIUM


def test_reference_age_mathematical_equivalence(fitted_models):
    result = make_evaluator(fitted_models).evaluate(make_plan(PlannedPitStop(25, "M01")))

    for lap in result.laps[5:]:
        translation = lap.reference_translation

        assert translation is not None

        scenario_signed = (
            lap.tyre_prediction.degradation_seconds - translation.scenario.degradation_seconds
        )

        baseline_signed = (
            lap.anchor_prediction.degradation_seconds - translation.baseline.degradation_seconds
        )

        expected = translation.fitted_difference_seconds + scenario_signed - baseline_signed

        assert lap.tyre_change_seconds == pytest.approx(expected)


def test_same_compound_compatibility(fitted_models):
    result = make_evaluator(fitted_models).evaluate(make_plan(PlannedPitStop(25, "H02")))

    assert all(lap.reference_translation is None for lap in result.laps)

    assert all(lap.compound_change_seconds == 0.0 for lap in result.laps)


def test_multi_compound_two_stop(fitted_models):
    result = make_evaluator(fitted_models).evaluate(
        make_plan(
            PlannedPitStop(23, "M01"),
            PlannedPitStop(27, "S01"),
        )
    )

    assert result.future_pit_stops == 2
    assert result.total_pit_loss_seconds == 42.0

    assert {lap.compound for lap in result.laps} == {
        HARD,
        MEDIUM,
        SOFT,
    }


def test_mandatory_compound_change(fitted_models):
    evaluator = make_evaluator(
        fitted_models,
        minimum_compounds=2,
    )

    result = evaluator.evaluate(make_plan(PlannedPitStop(25, "M01")))

    assert result.feasibility.feasible


def test_multi_compound_optimizer(fitted_models):
    evaluator = make_evaluator(
        fitted_models,
        minimum_compounds=2,
    )

    optimizer = PitStrategyOptimizer(evaluator)

    plan = make_plan()

    result = optimizer.optimize(
        plan.race_state,
        plan.inventory,
    )

    assert result.generated_candidates > 0
    assert result.evaluated_candidates > 0
    assert result.infeasible_candidates > 0
    assert result.model_domain_candidates == 0

    assert result.best_strategy is not None

    assert len(result.best_strategy.plan.final_compounds) >= 2


def make_unsupported_models(models):
    inference, offsets = models

    estimates = tuple(
        (
            replace(
                estimate,
                status=TyreCompoundOffsetStatus.INSUFFICIENT_EVIDENCE,
                offset_seconds=None,
            )
            if estimate.compound is MEDIUM
            else estimate
        )
        for estimate in offsets.estimates
    )

    return inference, replace(
        offsets,
        estimates=estimates,
    )


def test_unsupported_offset_rejected(fitted_models):
    models = make_unsupported_models(fitted_models)

    with pytest.raises(PitOffsetDomainError):
        translate(models)


def test_unsupported_candidate_classified(fitted_models):
    models = make_unsupported_models(fitted_models)

    optimizer = PitStrategyOptimizer(make_evaluator(models))

    outcome = optimizer.evaluate_candidate(make_plan(PlannedPitStop(25, "M01")))

    assert outcome.status.value == "model_domain"
    assert outcome.result is None
    assert outcome.reason is not None


def test_unsupported_compound_does_not_abort_search(fitted_models):
    models = make_unsupported_models(fitted_models)

    optimizer = PitStrategyOptimizer(make_evaluator(models))

    plan = make_plan()

    result = optimizer.optimize(
        plan.race_state,
        plan.inventory,
    )

    assert result.model_domain_candidates > 0
    assert result.evaluated_candidates > 0
    assert result.best_strategy is not None
    assert not result.all_feasible_candidates_scored


def test_forecast_timing_comparison(fitted_models):
    evaluator = make_evaluator(fitted_models)

    earlier = evaluator.evaluate(make_plan(PlannedPitStop(21, "M01")))

    later = evaluator.evaluate(make_plan(PlannedPitStop(23, "M01")))

    advantage = later.remaining_race_time_seconds - earlier.remaining_race_time_seconds

    assert advantage == pytest.approx(
        later.driving_time_seconds
        - earlier.driving_time_seconds
        + later.total_pit_loss_seconds
        - earlier.total_pit_loss_seconds
    )


def test_translation_evidence_restrictions(fitted_models):
    payload = translate(fitted_models).payload()

    assert payload["independently_fitted"] is False
    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False
