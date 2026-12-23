"""Verify traffic gaps, sequential forecasts and strategy optimization."""

from dataclasses import replace

import pytest
from test_pit_race_time import make_evaluator, make_plan
from tyre_calibration_fixtures import make_inference_engine

from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_contract import PlannedPitStop
from f1_rsai.modeling.pit_strategy_optimizer import PitStrategyOptimizer
from f1_rsai.modeling.pit_traffic_contract import (
    PitOpponentForecast,
    PitTrafficConfig,
    PitTrafficContext,
    PitTrafficError,
    PitTrafficExposure,
)
from f1_rsai.modeling.pit_traffic_integration import (
    PitTrafficForecaster,
)
from f1_rsai.modeling.pit_traffic_model import (
    PitTrafficGap,
    PitTrafficModel,
)
from f1_rsai.modeling.pit_traffic_optimizer import (
    PitTrafficOptimizer,
    traffic_ranking_key,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


@pytest.fixture(scope="module")
def hierarchy():
    engine = make_inference_engine()

    return type(engine)(
        replace(
            engine.artifact,
            allow_extrapolation=True,
        )
    )


def make_opponent(
    driver_id="OPPONENT",
    initial_time=1799.5,
    lap_time=90.0,
    laps=11,
):
    return PitOpponentForecast(
        driver_id=driver_id,
        first_lap=20,
        passage_times_seconds=tuple(initial_time + index * lap_time for index in range(laps)),
    )


def make_context(*opponents):
    return PitTrafficContext(
        driver_id="D00",
        circuit_id="circuit_a",
        completed_laps=20,
        elapsed_time_seconds=1800.0,
        opponents=opponents,
    )


def make_gap(distance):
    return PitTrafficGap(
        context=make_context(
            make_opponent(
                initial_time=1800.0 - distance,
            )
        ),
        race_lap=20,
        passage_time_seconds=1800.0,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"following_threshold_seconds": -1.0},
        {"following_threshold_seconds": float("nan")},
        {"close_following_threshold_seconds": 0.0},
        {"close_following_threshold_seconds": 2.0},
        {"maximum_following_loss_seconds": -1.0},
        {"maximum_close_following_loss_seconds": -1.0},
        {"maximum_close_following_loss_seconds": 0.1},
        {"maximum_forecast_laps": 0},
        {"maximum_forecast_laps": True},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises(TyreDegradationError):
        PitTrafficConfig(**changes)


@pytest.mark.parametrize(
    "times",
    [
        (),
        (1800.0, 1800.0),
        (1800.0, 1799.0),
        (-1.0, 90.0),
        (float("nan"),),
        (float("inf"),),
    ],
)
def test_invalid_opponent_times(times):
    with pytest.raises(TyreDegradationError):
        PitOpponentForecast(
            driver_id="OPPONENT",
            first_lap=20,
            passage_times_seconds=times,
        )


def test_opponent_passage_lookup():
    opponent = make_opponent()

    assert opponent.passage_at(20) == 1799.5
    assert opponent.passage_at(21) == 1889.5
    assert opponent.last_lap == 30


@pytest.mark.parametrize("lap", [19, 31])
def test_opponent_domain_rejection(lap):
    with pytest.raises(PitTrafficError):
        make_opponent().passage_at(lap)


def test_duplicate_opponents():
    with pytest.raises(PitTrafficError):
        make_context(
            make_opponent(),
            make_opponent(),
        )


def test_subject_cannot_be_opponent():
    with pytest.raises(PitTrafficError):
        make_context(make_opponent(driver_id="D00"))


def test_context_requires_origin_coverage():
    opponent = replace(
        make_opponent(),
        first_lap=21,
    )

    with pytest.raises(PitTrafficError):
        make_context(opponent)


def test_nearest_ahead_and_behind():
    context = make_context(
        make_opponent("A", 1799.5),
        make_opponent("B", 1797.0),
        make_opponent("C", 1801.0),
        make_opponent("D", 1804.0),
    )

    gap = PitTrafficGap(
        context=context,
        race_lap=20,
        passage_time_seconds=1800.0,
    )

    assert gap.nearest_ahead == ("A", 0.5)
    assert gap.nearest_behind == ("C", 1.0)
    assert gap.relative_rank == 3


def test_empty_opponent_context():
    gap = PitTrafficGap(
        context=make_context(),
        race_lap=20,
        passage_time_seconds=1800.0,
    )

    assert gap.nearest_ahead is None
    assert gap.nearest_behind is None
    assert gap.relative_rank == 1


def test_equal_passage_time():
    gap = make_gap(0.0)

    assert gap.nearest_ahead == ("OPPONENT", 0.0)
    assert gap.relative_rank == 2


def test_gap_before_timing_origin():
    with pytest.raises(PitTrafficError):
        PitTrafficGap(
            context=make_context(),
            race_lap=20,
            passage_time_seconds=1799.0,
        )


@pytest.mark.parametrize(
    ("distance", "exposure", "loss"),
    [
        (-1.0, PitTrafficExposure.CLEAN_AIR, 0.0),
        (5.0, PitTrafficExposure.CLEAN_AIR, 0.0),
        (2.0, PitTrafficExposure.CLEAN_AIR, 0.0),
        (1.5, PitTrafficExposure.FOLLOWING, 0.2),
        (1.0, PitTrafficExposure.CLOSE_FOLLOWING, 0.4),
        (0.5, PitTrafficExposure.CLOSE_FOLLOWING, 0.6),
        (0.0, PitTrafficExposure.CLOSE_FOLLOWING, 0.8),
    ],
)
def test_traffic_loss(distance, exposure, loss):
    result = PitTrafficModel().predict(make_gap(distance))

    assert result.exposure == exposure
    assert result.loss_seconds == pytest.approx(loss)


def test_traffic_loss_continuity():
    model = PitTrafficModel()

    left = model.predict(make_gap(1.0 - 1e-6))

    right = model.predict(make_gap(1.0 + 1e-6))

    assert left.loss_seconds == pytest.approx(
        right.loss_seconds,
        abs=1e-5,
    )


def test_zero_loss_configuration():
    model = PitTrafficModel(
        PitTrafficConfig(
            maximum_following_loss_seconds=0.0,
            maximum_close_following_loss_seconds=0.0,
        )
    )

    result = model.predict(make_gap(0.5))

    assert result.loss_seconds == 0
    assert result.exposure == PitTrafficExposure.CLOSE_FOLLOWING


def test_tampered_loss_rejected():
    result = PitTrafficModel().predict(make_gap(0.5))

    with pytest.raises(PitTrafficError):
        replace(result, loss_seconds=10.0)


def test_tampered_exposure_rejected():
    result = PitTrafficModel().predict(make_gap(0.5))

    with pytest.raises(PitTrafficError):
        replace(
            result,
            exposure=PitTrafficExposure.CLEAN_AIR,
        )


def test_context_fingerprint_order_independent():
    first = make_opponent("A", 1799.0)
    second = make_opponent("B", 1801.0)

    assert (
        make_context(
            first,
            second,
        ).fingerprint()
        == make_context(
            second,
            first,
        ).fingerprint()
    )


def test_forecast_without_opponents(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    result = PitTrafficForecaster().evaluate(
        baseline,
        make_context(),
    )

    assert result.total_traffic_loss_seconds == 0
    assert result.traffic_exposed_laps == 0
    assert result.clean_air_laps == 10

    assert result.remaining_race_time_seconds == pytest.approx(baseline.remaining_race_time_seconds)


def test_forecast_with_traffic(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    result = PitTrafficForecaster().evaluate(
        baseline,
        make_context(make_opponent()),
    )

    assert result.total_traffic_loss_seconds > 0
    assert result.traffic_exposed_laps > 0

    assert result.laps[0].traffic_loss_seconds == pytest.approx(0.6)

    assert result.remaining_race_time_seconds == pytest.approx(
        baseline.remaining_race_time_seconds + result.total_traffic_loss_seconds
    )


def test_sequential_traffic_feedback(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    result = PitTrafficForecaster().evaluate(
        baseline,
        make_context(make_opponent()),
    )

    for previous, current in zip(
        result.laps,
        result.laps[1:],
        strict=False,
    ):
        assert current.start_time_seconds == pytest.approx(previous.end_time_seconds)

        assert current.traffic.gap.passage_time_seconds == current.start_time_seconds


def test_single_stop_rejoin(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan(PlannedPitStop(25, "H02")))

    result = PitTrafficForecaster().evaluate(
        baseline,
        make_context(
            make_opponent("A", 1810.0),
            make_opponent("B", 1820.0),
        ),
    )

    assert len(result.rejoin_gaps) == 1
    assert result.rejoin_gaps[0].race_lap == 25

    stop_lap = next(lap for lap in result.laps if lap.race_lap == 25)

    assert stop_lap.rejoin_gap is not None

    assert stop_lap.rejoin_gap.passage_time_seconds == (pytest.approx(stop_lap.end_time_seconds))


def test_two_stop_rejoin(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(
        make_plan(
            PlannedPitStop(23, "H02"),
            PlannedPitStop(27, "H03"),
        )
    )

    result = PitTrafficForecaster().evaluate(
        baseline,
        make_context(make_opponent()),
    )

    assert tuple(gap.race_lap for gap in result.rejoin_gaps) == (23, 27)


def test_pit_loss_preserved(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan(PlannedPitStop(25, "H02")))

    result = PitTrafficForecaster().evaluate(
        baseline,
        make_context(make_opponent()),
    )

    assert sum(lap.pit_loss_seconds for lap in result.laps) == pytest.approx(
        baseline.total_pit_loss_seconds
    )


def test_baseline_not_modified(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    before = baseline.fingerprint()

    PitTrafficForecaster().evaluate(
        baseline,
        make_context(make_opponent()),
    )

    assert baseline.fingerprint() == before


@pytest.mark.parametrize(
    "changes",
    [
        {"driver_id": "OTHER"},
        {"circuit_id": "other_circuit"},
        {"completed_laps": 21},
    ],
)
def test_context_mismatch(hierarchy, changes):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    context = replace(
        make_context(),
        **changes,
    )

    with pytest.raises(PitTrafficError):
        PitTrafficForecaster().evaluate(
            baseline,
            context,
        )


def test_incomplete_opponent_forecast(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    with pytest.raises(PitTrafficError):
        PitTrafficForecaster().evaluate(
            baseline,
            make_context(make_opponent(laps=5)),
        )


def test_forecast_horizon_enforced(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    forecaster = PitTrafficForecaster(PitTrafficConfig(maximum_forecast_laps=5))

    with pytest.raises(PitTrafficError):
        forecaster.evaluate(
            baseline,
            make_context(),
        )


def test_forecast_determinism(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    context = make_context(make_opponent())
    forecaster = PitTrafficForecaster()

    first = forecaster.evaluate(baseline, context)
    second = forecaster.evaluate(baseline, context)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_missing_forecast_lap_rejected(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    result = PitTrafficForecaster().evaluate(
        baseline,
        make_context(),
    )

    with pytest.raises(PitTrafficError):
        replace(
            result,
            laps=result.laps[:-1],
        )


def make_optimizer(hierarchy, **changes):
    parameters = {
        "minimum_stops": 0,
        "maximum_stops": 1,
        "minimum_pit_lap": 23,
        "maximum_pit_lap": 27,
        "top_k": 3,
    }

    parameters.update(changes)

    return PitStrategyOptimizer(
        make_evaluator(hierarchy),
        PitOptimizationConfig(**parameters),
    )


def test_clean_air_optimizer_equivalence(hierarchy):
    plan = make_plan()
    optimizer = make_optimizer(hierarchy)

    baseline = optimizer.optimize(
        plan.race_state,
        plan.inventory,
    )

    adjusted = PitTrafficOptimizer(optimizer).optimize(
        plan.race_state,
        plan.inventory,
        make_context(),
    )

    assert adjusted.generated_candidates == (baseline.generated_candidates)

    assert adjusted.evaluated_candidates == (baseline.evaluated_candidates)

    assert tuple(result.baseline.plan.fingerprint() for result in adjusted.ranked_results) == tuple(
        result.plan.fingerprint() for result in baseline.ranked_results
    )


def test_traffic_optimizer_accounting(hierarchy):
    plan = make_plan()

    result = PitTrafficOptimizer(make_optimizer(hierarchy)).optimize(
        plan.race_state,
        plan.inventory,
        make_context(make_opponent()),
    )

    assert result.generated_candidates == (
        result.evaluated_candidates + result.infeasible_candidates + result.model_domain_candidates
    )

    assert result.best_strategy is not None
    assert result.search_complete

    assert result.ranked_results == tuple(
        sorted(
            result.ranked_results,
            key=traffic_ranking_key,
        )
    )


def test_top_k_does_not_limit_search(hierarchy):
    plan = make_plan()
    context = make_context(make_opponent())

    small = PitTrafficOptimizer(make_optimizer(hierarchy, top_k=1)).optimize(
        plan.race_state,
        plan.inventory,
        context,
    )

    large = PitTrafficOptimizer(make_optimizer(hierarchy, top_k=10)).optimize(
        plan.race_state,
        plan.inventory,
        context,
    )

    assert small.generated_candidates == (large.generated_candidates)

    assert small.evaluated_candidates == (large.evaluated_candidates)

    assert small.best_strategy == large.best_strategy


def test_traffic_optimizer_determinism(hierarchy):
    plan = make_plan()

    optimizer = PitTrafficOptimizer(make_optimizer(hierarchy))

    context = make_context(make_opponent())

    first = optimizer.optimize(
        plan.race_state,
        plan.inventory,
        context,
    )

    second = optimizer.optimize(
        plan.race_state,
        plan.inventory,
        context,
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_evidence_boundary(hierarchy):
    baseline = make_evaluator(hierarchy).evaluate(make_plan())

    result = PitTrafficForecaster().evaluate(
        baseline,
        make_context(make_opponent()),
    )

    assert not result.deployment_authorized
    assert result.payload()["historically_validated"] is False
    assert result.payload()["physical_pit_exit_verified"] is False
    assert result.payload()["opponent_interaction_modeled"] is False
