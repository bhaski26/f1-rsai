"""Verify uncertainty-aware dynamic replanning and forecast provenance."""

from dataclasses import replace

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_dynamic_forecast_context import (
    PitDynamicForecastContext,
)
from f1_rsai.modeling.pit_dynamic_replanning import (
    PitReplanningStatus,
)
from f1_rsai.modeling.pit_dynamic_risk import (
    PitDynamicRiskAdapter,
    PitDynamicRiskConfig,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateEngine,
    PitDynamicStateError,
    PitObservedUpdate,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_dynamic_strategy import (
    PitDynamicStrategyEngine,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_race_time_contract import (
    PitPaceAnchor,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PitTrackCondition,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertainLap,
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioFactors,
    PitScenarioSet,
)

SOURCE = "a" * 64


@pytest.fixture
def hierarchy():
    return race_time_fixtures.hierarchy.__wrapped__()


@pytest.fixture
def snapshot():
    plan = race_time_fixtures.make_plan()

    return PitRaceSnapshot(
        plan.race_state,
        plan.inventory,
        1800.0,
    )


@pytest.fixture
def optimizer(hierarchy):
    return PitStrategyOptimizer(
        race_time_fixtures.make_evaluator(hierarchy),
        PitOptimizationConfig(
            minimum_stops=0,
            maximum_stops=1,
            minimum_pit_lap=21,
            maximum_pit_lap=23,
            top_k=1,
        ),
    )


@pytest.fixture
def scenarios():
    return PitScenarioSet(
        (
            PitJointScenario(
                PitScenarioProbability(
                    "nominal",
                    0.9,
                ),
                PitScenarioFactors(),
            ),
            PitJointScenario(
                PitScenarioProbability(
                    "adverse",
                    0.1,
                ),
                PitScenarioFactors(
                    degradation_multiplier=2.0,
                ),
            ),
        )
    )


def make_context(snapshot):
    state = snapshot.race_state

    return PitDynamicForecastContext(
        snapshot=snapshot,
        anchor=PitPaceAnchor(
            driver_id=state.driver_id,
            circuit_id=state.circuit_id,
            race_lap=state.completed_laps,
            lap_time_seconds=90.0,
            tyre_age_laps=state.current_tyre.age_laps,
        ),
        source_fingerprint=SOURCE,
    )


def synthetic_baseline(plan):
    state = plan.race_state

    return PitUncertaintyBaseline(
        strategy_fingerprint=plan.fingerprint(),
        forecast_fingerprint=SOURCE,
        source_kind="explicit_components",
        laps=tuple(
            PitUncertainLap(
                race_lap=lap,
                driving_time_seconds=(90.0 if plan.future_pit_stops == 0 else 91.0),
                degradation_change_seconds=(5.0 if plan.future_pit_stops == 0 else 0.0),
                compound_change_seconds=0.0,
                fuel_change_seconds=0.0,
                track_change_seconds=0.0,
            )
            for lap in range(
                state.completed_laps + 1,
                state.scheduled_laps + 1,
            )
        ),
    )


def make_adapter(
    optimizer,
    snapshot,
    scenarios,
    objective=PitRiskObjective.EXPECTED_TIME,
    **kwargs,
):
    return PitDynamicRiskAdapter(
        optimizer,
        snapshot,
        scenarios,
        make_context(snapshot).fingerprint(),
        risk_configuration=PitRiskConfig(
            objective=objective,
            confidence_level=0.9,
        ),
        **kwargs,
    )


def test_current_anchor(snapshot):
    context = make_context(snapshot)

    assert context.anchor.race_lap == 20
    assert not context.deployment_authorized


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("driver_id", "WRONG"),
        ("circuit_id", "WRONG"),
        ("race_lap", 19),
        ("tyre_age_laps", 9),
    ],
)
def test_incompatible_anchor(snapshot, field, value):
    context = make_context(snapshot)

    with pytest.raises(PitDynamicStateError):
        replace(
            context,
            anchor=replace(
                context.anchor,
                **{field: value},
            ),
        )


def test_neutralized_anchor_rejected(snapshot):
    with pytest.raises(PitDynamicStateError):
        replace(
            make_context(snapshot),
            anchor_condition=PitTrackCondition.SAFETY_CAR,
        )


def test_expected_time_preference(
    optimizer,
    snapshot,
    scenarios,
):
    adapter = make_adapter(
        optimizer,
        snapshot,
        scenarios,
        baseline_provider=synthetic_baseline,
    )

    best = adapter.best(snapshot)

    assert best is not None
    assert best.plan.future_pit_stops == 0
    assert best.score_seconds == pytest.approx(905.0)


def test_tail_risk_preference(
    optimizer,
    snapshot,
    scenarios,
):
    adapter = make_adapter(
        optimizer,
        snapshot,
        scenarios,
        PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
        baseline_provider=synthetic_baseline,
    )

    best = adapter.best(snapshot)

    assert best is not None
    assert best.plan.future_pit_stops == 1
    assert best.score_seconds == pytest.approx(910.0)


def test_real_race_time_baseline(
    optimizer,
    snapshot,
    scenarios,
):
    adapter = make_adapter(
        optimizer,
        snapshot,
        scenarios,
    )

    decision = adapter.replanner().replan(snapshot)

    assert decision.status == PitReplanningStatus.INITIAL
    assert decision.selected is not None
    assert decision.selected.score_seconds > 0.0


def test_stale_adapter_rejected(
    optimizer,
    snapshot,
    scenarios,
):
    adapter = make_adapter(
        optimizer,
        snapshot,
        scenarios,
    )

    updated = (
        PitDynamicStateEngine()
        .advance(
            snapshot,
            PitObservedUpdate(
                21,
                1890.0,
                PitTrackCondition.GREEN,
            ),
        )
        .after
    )

    with pytest.raises(PitDynamicStateError):
        adapter.best(updated)


def test_stale_plan_rejected(
    optimizer,
    snapshot,
    scenarios,
):
    updated = (
        PitDynamicStateEngine()
        .advance(
            snapshot,
            PitObservedUpdate(
                21,
                1890.0,
                PitTrackCondition.GREEN,
            ),
        )
        .after
    )

    adapter = make_adapter(
        optimizer,
        updated,
        scenarios,
    )

    with pytest.raises(PitDynamicStateError):
        adapter.evaluate(
            PitStrategyPlan(
                snapshot.race_state,
                snapshot.inventory,
            )
        )


def test_search_budget(
    optimizer,
    snapshot,
    scenarios,
):
    adapter = make_adapter(
        optimizer,
        snapshot,
        scenarios,
        configuration=PitDynamicRiskConfig(
            maximum_scenario_evaluations=2,
        ),
        baseline_provider=synthetic_baseline,
    )

    with pytest.raises(PitDynamicStateError):
        adapter.best(snapshot)


def test_incomplete_baseline_rejected(
    optimizer,
    snapshot,
    scenarios,
):
    def incomplete(plan):
        baseline = synthetic_baseline(plan)

        return replace(
            baseline,
            laps=baseline.laps[:-1],
        )

    adapter = make_adapter(
        optimizer,
        snapshot,
        scenarios,
        baseline_provider=incomplete,
    )

    with pytest.raises(PitDynamicStateError):
        adapter.best(snapshot)


def test_wrong_baseline_identity(
    optimizer,
    snapshot,
    scenarios,
):
    def wrong(plan):
        return replace(
            synthetic_baseline(plan),
            strategy_fingerprint="f" * 64,
        )

    adapter = make_adapter(
        optimizer,
        snapshot,
        scenarios,
        baseline_provider=wrong,
    )

    with pytest.raises(PitDynamicStateError):
        adapter.best(snapshot)


def test_unavailable_baselines(
    optimizer,
    snapshot,
    scenarios,
):
    adapter = make_adapter(
        optimizer,
        snapshot,
        scenarios,
        baseline_provider=lambda _: None,
    )

    decision = adapter.replanner().replan(snapshot)

    assert decision.selected is None

    assert decision.status == PitReplanningStatus.NO_FEASIBLE_STRATEGY


def test_risk_context_changes_with_objective(
    optimizer,
    snapshot,
    scenarios,
):
    expected = make_adapter(
        optimizer,
        snapshot,
        scenarios,
    )

    tail = make_adapter(
        optimizer,
        snapshot,
        scenarios,
        PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
    )

    assert expected.evaluation_context_fingerprint != tail.evaluation_context_fingerprint


def test_dynamic_risk_history(
    optimizer,
    snapshot,
    scenarios,
):
    def factory(current):
        return make_adapter(
            optimizer,
            current,
            scenarios,
            baseline_provider=synthetic_baseline,
        ).replanner()

    engine = PitDynamicStrategyEngine(factory)

    observations = (
        PitObservedUpdate(
            21,
            1890.0,
            PitTrackCondition.GREEN,
        ),
        PitObservedUpdate(
            22,
            1980.0,
            PitTrackCondition.GREEN,
        ),
    )

    history = engine.replay(
        snapshot,
        observations,
    )

    assert history.decision_count == 3

    contexts = {record.decision.evaluation_context_fingerprint for record in history.records}

    assert len(contexts) == 3

    scores = [
        record.decision.selected.score_seconds
        for record in history.records
        if record.decision.selected is not None
    ]

    assert scores == pytest.approx([905.0, 814.5, 724.0])

    assert (
        history.fingerprint()
        == engine.replay(
            snapshot,
            observations,
        ).fingerprint()
    )


def test_finished_race_anchor_rejected(snapshot):
    finished = (
        PitDynamicStateEngine()
        .advance(
            snapshot,
            PitObservedUpdate(
                30,
                2700.0,
                PitTrackCondition.GREEN,
            ),
        )
        .after
    )

    with pytest.raises(PitDynamicStateError):
        make_context(finished)
