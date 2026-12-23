"""Exhaustive strategy search and pit-window verification."""

from dataclasses import replace

import pytest
from test_pit_race_time import make_evaluator, make_plan
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
    PitOptimizationBudgetError,
    PitOptimizationConfig,
    PitOptimizationError,
)
from f1_rsai.modeling.pit_strategy_candidates import (
    PitStrategyCandidateGenerator,
)
from f1_rsai.modeling.pit_strategy_contract import (
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitCandidateOutcome,
    PitStrategyOptimizer,
    strategy_ranking_key,
)
from f1_rsai.modeling.pit_window_analysis import (
    PitWindowAnalyzer,
    PitWindowPoint,
    PitWindowResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyDomainError,
)

HARD = TyreDegradationCompound.HARD


@pytest.fixture(scope="module")
def hierarchy():
    fitted = make_inference_engine()

    return type(fitted)(
        replace(
            fitted.artifact,
            allow_extrapolation=True,
        )
    )


def make_search_inputs():
    plan = make_plan()

    inventory = StrategyTyreInventory(
        (
            StrategyTyreSet(
                set_id="OPT_HARD_FRESH",
                compound=HARD,
                age_laps=0,
                available=True,
            ),
            StrategyTyreSet(
                set_id="OPT_HARD_USED",
                compound=HARD,
                age_laps=3,
                available=True,
            ),
        )
    )

    return plan.race_state, inventory


def make_optimizer(hierarchy, **changes):
    return PitStrategyOptimizer(
        make_evaluator(hierarchy),
        PitOptimizationConfig(**changes),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"minimum_stops": -1},
        {"maximum_stops": -1},
        {"minimum_stops": 3},
        {"maximum_stops": 6},
        {"minimum_pit_lap": 0},
        {"maximum_pit_lap": 0},
        {"minimum_pit_lap": 101},
        {"minimum_stop_spacing_laps": 0},
        {"maximum_candidates": 0},
        {"top_k": 0},
        {"top_k": 100_001},
        {"maximum_stops": True},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises(TyreDegradationError):
        PitOptimizationConfig(**changes)


def test_invalid_generator_configuration():
    with pytest.raises(PitOptimizationError):
        PitStrategyCandidateGenerator(configuration="invalid")


def test_invalid_race_state():
    _, inventory = make_search_inputs()

    with pytest.raises(PitOptimizationError):
        tuple(
            PitStrategyCandidateGenerator().generate(
                None,
                inventory,
            )
        )


def test_invalid_inventory():
    state, _ = make_search_inputs()

    with pytest.raises(PitOptimizationError):
        tuple(
            PitStrategyCandidateGenerator().generate(
                state,
                None,
            )
        )


def test_search_inventory_contract():
    state, inventory = make_search_inputs()

    assert len(inventory.sets) == 2
    assert len(inventory.available_sets) == 2

    assert all(tyre.compound is HARD for tyre in inventory.sets)

    assert all(tyre.set_id != state.current_tyre.set_id for tyre in inventory.sets)


def test_no_stop_enumeration():
    state, inventory = make_search_inputs()

    generator = PitStrategyCandidateGenerator(PitOptimizationConfig(maximum_stops=0))

    candidates = tuple(generator.generate(state, inventory))

    assert len(candidates) == 1
    assert candidates[0].stops == ()


def test_one_stop_candidate_count():
    state, inventory = make_search_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=1,
            maximum_stops=1,
        )
    )

    candidates = tuple(generator.generate(state, inventory))

    assert len(candidates) == 18


def test_two_stop_candidate_count():
    state, inventory = make_search_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=2,
            maximum_stops=2,
        )
    )

    candidates = tuple(generator.generate(state, inventory))

    assert len(candidates) == 72


def test_combined_candidate_count():
    state, inventory = make_search_inputs()

    candidates = tuple(
        PitStrategyCandidateGenerator().generate(
            state,
            inventory,
        )
    )

    assert len(candidates) == 91


def test_unique_candidates():
    state, inventory = make_search_inputs()

    candidates = tuple(
        PitStrategyCandidateGenerator().generate(
            state,
            inventory,
        )
    )

    assert len({plan.fingerprint() for plan in candidates}) == len(candidates)


def test_no_final_lap_stop():
    state, inventory = make_search_inputs()

    candidates = PitStrategyCandidateGenerator().generate(
        state,
        inventory,
    )

    assert all(stop.pit_lap < state.scheduled_laps for plan in candidates for stop in plan.stops)


def test_no_historical_stop():
    state, inventory = make_search_inputs()

    candidates = PitStrategyCandidateGenerator().generate(
        state,
        inventory,
    )

    assert all(stop.pit_lap > state.completed_laps for plan in candidates for stop in plan.stops)


def test_configured_pit_window():
    state, inventory = make_search_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=1,
            maximum_stops=1,
            minimum_pit_lap=24,
            maximum_pit_lap=26,
        )
    )

    candidates = tuple(generator.generate(state, inventory))

    assert len(candidates) == 6

    assert {plan.stops[0].pit_lap for plan in candidates} == {24, 25, 26}


def test_stop_spacing():
    state, inventory = make_search_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=2,
            maximum_stops=2,
            minimum_stop_spacing_laps=3,
        )
    )

    candidates = tuple(generator.generate(state, inventory))

    assert len(candidates) == 42

    assert all(plan.stops[1].pit_lap - plan.stops[0].pit_lap >= 3 for plan in candidates)


def test_budget_exhaustion():
    state, inventory = make_search_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            maximum_candidates=5,
            top_k=5,
        )
    )

    with pytest.raises(PitOptimizationBudgetError):
        tuple(generator.generate(state, inventory))


def test_exact_budget_boundary():
    state, inventory = make_search_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            maximum_candidates=91,
        )
    )

    candidates = tuple(generator.generate(state, inventory))

    assert len(candidates) == 91


def test_empty_search_window():
    state, inventory = make_search_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=1,
            maximum_stops=1,
            minimum_pit_lap=40,
        )
    )

    assert tuple(generator.generate(state, inventory)) == ()


def test_generator_determinism():
    state, inventory = make_search_inputs()

    generator = PitStrategyCandidateGenerator()

    first = tuple(generator.generate(state, inventory))
    second = tuple(generator.generate(state, inventory))

    assert first == second


def test_inventory_order_independence():
    state, inventory = make_search_inputs()

    reversed_inventory = StrategyTyreInventory(tuple(reversed(inventory.sets)))

    generator = PitStrategyCandidateGenerator()

    first = tuple(plan.fingerprint() for plan in generator.generate(state, inventory))

    second = tuple(
        plan.fingerprint()
        for plan in generator.generate(
            state,
            reversed_inventory,
        )
    )

    assert first == second


def test_unavailable_set_excluded():
    state, inventory = make_search_inputs()

    unavailable = StrategyTyreSet(
        set_id="OPT_UNAVAILABLE",
        compound=HARD,
        age_laps=0,
        available=False,
    )

    extended_inventory = StrategyTyreInventory(inventory.sets + (unavailable,))

    candidates = tuple(
        PitStrategyCandidateGenerator().generate(
            state,
            extended_inventory,
        )
    )

    assert len(candidates) == 91

    assert all(stop.tyre_set_id != unavailable.set_id for plan in candidates for stop in plan.stops)

    assert all(plan.inventory == extended_inventory for plan in candidates)


def test_all_sets_unavailable():
    state, inventory = make_search_inputs()

    unavailable_inventory = StrategyTyreInventory(
        tuple(replace(tyre, available=False) for tyre in inventory.sets)
    )

    candidates = tuple(
        PitStrategyCandidateGenerator().generate(
            state,
            unavailable_inventory,
        )
    )

    assert len(candidates) == 1
    assert candidates[0].stops == ()


def test_empty_inventory_allows_no_stop():
    state, _ = make_search_inputs()

    candidates = tuple(
        PitStrategyCandidateGenerator().generate(
            state,
            StrategyTyreInventory(()),
        )
    )

    assert len(candidates) == 1
    assert candidates[0].stops == ()


def test_empty_inventory_with_required_stop():
    state, _ = make_search_inputs()

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=1,
            maximum_stops=2,
        )
    )

    assert (
        tuple(
            generator.generate(
                state,
                StrategyTyreInventory(()),
            )
        )
        == ()
    )


def test_mounted_set_in_inventory_rejected():
    state, inventory = make_search_inputs()

    invalid_inventory = StrategyTyreInventory(inventory.sets + (state.current_tyre,))

    with pytest.raises(
        PitOptimizationError,
        match="Mounted tyre set",
    ):
        tuple(
            PitStrategyCandidateGenerator().generate(
                state,
                invalid_inventory,
            )
        )


def test_mounted_set_rejected_even_with_empty_search():
    state, inventory = make_search_inputs()

    invalid_inventory = StrategyTyreInventory(inventory.sets + (state.current_tyre,))

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            minimum_stops=1,
            maximum_stops=1,
            minimum_pit_lap=40,
        )
    )

    with pytest.raises(PitOptimizationError):
        tuple(
            generator.generate(
                state,
                invalid_inventory,
            )
        )


def test_no_physical_set_reuse():
    state, inventory = make_search_inputs()

    candidates = tuple(
        PitStrategyCandidateGenerator().generate(
            state,
            inventory,
        )
    )

    for plan in candidates:
        identifiers = tuple(stop.tyre_set_id for stop in plan.stops)

        assert len(identifiers) == len(set(identifiers))


def test_finished_race():
    state, inventory = make_search_inputs()

    finished = replace(
        state,
        completed_laps=state.scheduled_laps,
    )

    candidates = tuple(
        PitStrategyCandidateGenerator().generate(
            finished,
            inventory,
        )
    )

    assert len(candidates) == 1
    assert candidates[0].stops == ()


def test_optimizer_accounting(hierarchy):
    state, inventory = make_search_inputs()

    result = make_optimizer(hierarchy).optimize(
        state,
        inventory,
    )

    assert result.generated_candidates == 91

    assert result.generated_candidates == (
        result.evaluated_candidates + result.infeasible_candidates + result.model_domain_candidates
    )


def test_top_k(hierarchy):
    state, inventory = make_search_inputs()

    result = make_optimizer(
        hierarchy,
        top_k=3,
    ).optimize(state, inventory)

    assert len(result.ranked_results) == 3


def test_ranking_order(hierarchy):
    state, inventory = make_search_inputs()

    result = make_optimizer(hierarchy).optimize(
        state,
        inventory,
    )

    assert result.ranked_results == tuple(
        sorted(
            result.ranked_results,
            key=strategy_ranking_key,
        )
    )


def test_best_strategy(hierarchy):
    state, inventory = make_search_inputs()

    result = make_optimizer(hierarchy).optimize(
        state,
        inventory,
    )

    assert result.best_strategy is not None
    assert result.best_strategy.future_pit_stops == 0


def test_no_candidate_result(hierarchy):
    state, inventory = make_search_inputs()

    result = make_optimizer(
        hierarchy,
        minimum_stops=1,
        maximum_stops=1,
        minimum_pit_lap=40,
    ).optimize(state, inventory)

    assert result.generated_candidates == 0
    assert result.best_strategy is None


def test_optimizer_determinism(hierarchy):
    state, inventory = make_search_inputs()

    optimizer = make_optimizer(hierarchy)

    first = optimizer.optimize(state, inventory)
    second = optimizer.optimize(state, inventory)

    assert first.fingerprint() == second.fingerprint()


def test_optimizer_budget_failure(hierarchy):
    state, inventory = make_search_inputs()

    optimizer = make_optimizer(
        hierarchy,
        maximum_candidates=2,
        top_k=2,
    )

    with pytest.raises(PitOptimizationBudgetError):
        optimizer.optimize(state, inventory)


def test_model_domain_accounting(hierarchy, monkeypatch):
    state, inventory = make_search_inputs()

    optimizer = make_optimizer(
        hierarchy,
        maximum_stops=0,
    )

    def reject(plan):
        raise TyreHierarchyDomainError("Unsupported age.")

    monkeypatch.setattr(
        optimizer.evaluator,
        "evaluate",
        reject,
    )

    result = optimizer.optimize(state, inventory)

    assert result.model_domain_candidates == 1
    assert result.evaluated_candidates == 0
    assert result.best_strategy is None
    assert not result.all_feasible_candidates_scored


def test_unexpected_failure_propagates(hierarchy, monkeypatch):
    state, inventory = make_search_inputs()

    optimizer = make_optimizer(
        hierarchy,
        maximum_stops=0,
    )

    def reject(plan):
        raise RuntimeError("Unexpected internal failure.")

    monkeypatch.setattr(
        optimizer.evaluator,
        "evaluate",
        reject,
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected internal failure",
    ):
        optimizer.optimize(state, inventory)


def test_invalid_successful_outcome():
    with pytest.raises(PitOptimizationError):
        PitCandidateOutcome(
            plan=make_plan(),
            status=PitCandidateStatus.EVALUATED,
        )


def test_invalid_rejected_outcome():
    with pytest.raises(PitOptimizationError):
        PitCandidateOutcome(
            plan=make_plan(),
            status=PitCandidateStatus.INFEASIBLE,
        )


def test_tampered_accounting(hierarchy):
    state, inventory = make_search_inputs()

    result = make_optimizer(hierarchy).optimize(
        state,
        inventory,
    )

    with pytest.raises(PitOptimizationError):
        replace(
            result,
            generated_candidates=999,
        )


def test_reversed_ranking(hierarchy):
    state, inventory = make_search_inputs()

    result = make_optimizer(hierarchy).optimize(
        state,
        inventory,
    )

    with pytest.raises(PitOptimizationError):
        replace(
            result,
            ranked_results=tuple(reversed(result.ranked_results)),
        )


def test_evidence_restrictions(hierarchy):
    state, inventory = make_search_inputs()

    result = make_optimizer(hierarchy).optimize(
        state,
        inventory,
    )

    assert result.search_complete
    assert not result.deployment_authorized

    assert result.payload()["global_physical_optimum_established"] is False


def test_window_analysis(hierarchy):
    state, inventory = make_search_inputs()

    optimizer = make_optimizer(
        hierarchy,
        minimum_stops=1,
        maximum_stops=1,
    )

    result = PitWindowAnalyzer(optimizer).analyze(
        state,
        inventory,
    )

    assert result.best_point is not None
    assert len(result.points) > 0

    assert result.best_point.pit_lap in (result.competitive_laps)


def test_window_independent_of_top_k(hierarchy):
    state, inventory = make_search_inputs()

    first = PitWindowAnalyzer(make_optimizer(hierarchy, top_k=1)).analyze(state, inventory)

    second = PitWindowAnalyzer(make_optimizer(hierarchy, top_k=10)).analyze(state, inventory)

    assert first == second


def test_empty_window():
    result = PitWindowResult(
        tolerance_seconds=1.0,
        points=(),
    )

    assert result.best_point is None
    assert result.competitive_laps == ()
    assert result.contiguous_windows == ()


def test_disjoint_competitive_windows():
    result = PitWindowResult(
        tolerance_seconds=1.0,
        points=(
            PitWindowPoint(21, 100.0, 1, "a" * 64),
            PitWindowPoint(22, 100.5, 1, "b" * 64),
            PitWindowPoint(23, 105.0, 1, "c" * 64),
            PitWindowPoint(24, 100.8, 1, "d" * 64),
        ),
    )

    assert result.competitive_laps == (21, 22, 24)

    assert result.contiguous_windows == (
        (21, 22),
        (24, 24),
    )


def test_zero_tolerance():
    result = PitWindowResult(
        tolerance_seconds=0.0,
        points=(
            PitWindowPoint(21, 100.0, 1, "a" * 64),
            PitWindowPoint(22, 100.1, 1, "b" * 64),
        ),
    )

    assert result.competitive_laps == (21,)


def test_invalid_window_tolerance():
    with pytest.raises(TyreDegradationError):
        PitWindowResult(
            tolerance_seconds=-1.0,
            points=(),
        )


def test_duplicate_window_laps():
    point = PitWindowPoint(
        21,
        100.0,
        1,
        "a" * 64,
    )

    with pytest.raises(PitOptimizationError):
        PitWindowResult(
            tolerance_seconds=1.0,
            points=(point, point),
        )
