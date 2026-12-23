"""Regression coverage for Monte Carlo and counterfactual simulation."""

from dataclasses import replace
from math import fsum, sqrt

import pytest
import test_race_adaptive_simulation as fixtures
import test_race_vehicle_simulation as vehicle_fixtures

from f1_rsai.modeling.pit_strategy_contract import PlannedPitStop
from f1_rsai.modeling.race_counterfactual import (
    CounterfactualComparison,
    CounterfactualSimulator,
    CounterfactualStrategy,
    CounterfactualTrialDifference,
)
from f1_rsai.modeling.race_monte_carlo import (
    MonteCarloBudgetError,
    MonteCarloConfig,
    MonteCarloSimulator,
    derive_trial_seed,
    validate_workload,
)
from f1_rsai.modeling.race_outcome_distribution import (
    RaceOutcomeAnalysis,
    SimulationSampleStatistics,
    driver_outcome_distribution,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventConfig,
    SimulationEventGenerator,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


def make_generator(**changes):
    configuration = SimulationEventConfig(
        minor_incident_probability=0.0,
        major_incident_probability=0.0,
        mechanical_retirement_probability=0.0,
        safety_car_probability=0.0,
        virtual_safety_car_probability=0.0,
        rain_start_probability=0.0,
        rain_end_probability=0.0,
    )

    return SimulationEventGenerator(replace(configuration, **changes))


def make_simulator(
    *,
    trials=4,
    seed=42,
    generator=None,
):
    return MonteCarloSimulator(
        fixtures.make_engine().run,
        generator or make_generator(),
        MonteCarloConfig(
            trials=trials,
            seed=seed,
        ),
    )


def make_result(**changes):
    return make_simulator(**changes).run(vehicle_fixtures.make_state())


def make_strategies():
    return (
        CounterfactualStrategy(
            "baseline",
            "D00",
            (PlannedPitStop(5, "D00_HARD"),),
        ),
        CounterfactualStrategy(
            "early",
            "D00",
            (PlannedPitStop(3, "D00_HARD"),),
        ),
        CounterfactualStrategy(
            "late",
            "D00",
            (PlannedPitStop(7, "D00_HARD"),),
        ),
    )


def make_counterfactual(
    *,
    strategies=None,
    generator=None,
    trials=3,
):
    return CounterfactualSimulator(
        fixtures.make_engine().run,
        generator or make_generator(),
        MonteCarloConfig(trials=trials),
    ).run(
        vehicle_fixtures.make_state(),
        strategies or make_strategies(),
    )


def test_statistics_mean():
    statistics = SimulationSampleStatistics((1.0, 2.0, 3.0, 4.0))

    assert statistics.mean == 2.5
    assert statistics.variance == 1.25
    assert statistics.standard_deviation == pytest.approx(sqrt(1.25))


def test_sample_standard_error():
    statistics = SimulationSampleStatistics((1.0, 2.0, 3.0))

    assert statistics.sample_standard_deviation == 1.0
    assert statistics.standard_error == pytest.approx(1.0 / sqrt(3.0))


def test_single_sample_statistics():
    statistics = SimulationSampleStatistics((5.0,))

    assert statistics.mean == 5.0
    assert statistics.standard_deviation == 0.0
    assert statistics.sample_standard_deviation is None
    assert statistics.standard_error is None


def test_quantile_interpolation():
    statistics = SimulationSampleStatistics((0.0, 10.0, 20.0, 30.0))

    assert statistics.quantile(0.0) == 0.0
    assert statistics.quantile(0.25) == 7.5
    assert statistics.median == 15.0
    assert statistics.quantile(0.75) == 22.5
    assert statistics.quantile(1.0) == 30.0


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("nan")],
)
def test_invalid_quantile(probability):
    with pytest.raises(TyreDegradationError):
        SimulationSampleStatistics((1.0, 2.0)).quantile(probability)


def test_empty_statistics_rejected():
    with pytest.raises(RaceSimulationError):
        SimulationSampleStatistics(())


def test_nonfinite_statistics_rejected():
    with pytest.raises(TyreDegradationError):
        SimulationSampleStatistics((1.0, float("inf")))


def test_trial_seed_reproducibility():
    assert derive_trial_seed(42, 1) == derive_trial_seed(42, 1)


def test_trial_seed_separation():
    seeds = {derive_trial_seed(42, index) for index in range(100)}

    assert len(seeds) == 100
    assert derive_trial_seed(42, 0) != derive_trial_seed(43, 0)


def test_trial_budget():
    with pytest.raises(MonteCarloBudgetError):
        MonteCarloConfig(
            trials=11,
            maximum_trials=10,
        )


def test_driver_lap_budget():
    with pytest.raises(MonteCarloBudgetError):
        validate_workload(
            vehicle_fixtures.make_state(),
            MonteCarloConfig(
                trials=10,
                maximum_driver_laps=299,
            ),
        )


def test_workload_accounting():
    assert (
        validate_workload(
            vehicle_fixtures.make_state(),
            MonteCarloConfig(trials=10),
            alternatives=3,
        )
        == 900
    )


def test_budget_checked_before_runner():
    calls = []

    def runner(state, schedule):
        calls.append((state, schedule))
        pytest.fail("Budget should prevent runner invocation.")

    simulator = MonteCarloSimulator(
        runner,
        make_generator(),
        MonteCarloConfig(
            trials=10,
            maximum_driver_laps=1,
        ),
    )

    with pytest.raises(MonteCarloBudgetError):
        simulator.run(vehicle_fixtures.make_state())

    assert not calls


def test_complete_monte_carlo():
    result = make_result()

    assert result.trial_count == 4
    assert result.driver_ids == ("D00", "D01", "D02")

    assert all(trial.result.race_finished for trial in result.trials)


def test_monte_carlo_reproducibility():
    first = make_result(
        generator=SimulationEventGenerator(),
    )

    second = make_result(
        generator=SimulationEventGenerator(),
    )

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_different_seed_changes_trial_identity():
    first = make_result(seed=42)
    second = make_result(seed=43)

    assert first.fingerprint() != second.fingerprint()

    assert first.trials[0].seed != second.trials[0].seed


def test_zero_event_variance():
    result = make_result()

    distribution = driver_outcome_distribution(
        result,
        "D00",
    )

    assert distribution.position_statistics.variance == 0.0

    times = distribution.completed_race_time_statistics

    assert times is not None
    assert times.variance == pytest.approx(0.0)


def test_missing_trial_rejected():
    result = make_result()

    with pytest.raises(RaceSimulationError):
        replace(
            result,
            trials=result.trials[:-1],
        )


def test_wrong_trial_seed_rejected():
    result = make_result()

    trial = replace(
        result.trials[0],
        seed=0,
    )

    with pytest.raises(RaceSimulationError):
        replace(
            result,
            trials=(trial, *result.trials[1:]),
        )


def test_partial_trial_rejected():
    def runner(state, schedule):
        return fixtures.make_engine().run(
            state,
            schedule,
            maximum_steps=2,
        )

    simulator = MonteCarloSimulator(
        runner,
        make_generator(),
        MonteCarloConfig(trials=1),
    )

    with pytest.raises(
        RaceSimulationError,
        match="complete the race",
    ):
        simulator.run(vehicle_fixtures.make_state())


def test_unknown_driver_rejected():
    with pytest.raises(RaceSimulationError):
        driver_outcome_distribution(
            make_result(),
            "UNKNOWN",
        )


def test_position_probabilities_normalized():
    analysis = RaceOutcomeAnalysis(make_result())

    for distribution in analysis.distributions:
        assert fsum(distribution.position_probabilities) == pytest.approx(1.0)


def test_field_position_probability_conservation():
    analysis = RaceOutcomeAnalysis(make_result())

    for position in range(1, 4):
        assert fsum(
            distribution.position_probability(position) for distribution in analysis.distributions
        ) == pytest.approx(1.0)


def test_finish_retirement_probability_conservation():
    analysis = RaceOutcomeAnalysis(make_result())

    for distribution in analysis.distributions:
        assert (
            distribution.finish_probability + distribution.retirement_probability
        ) == pytest.approx(1.0)


def test_win_probability_conservation():
    analysis = RaceOutcomeAnalysis(make_result())

    assert fsum(
        distribution.win_probability for distribution in analysis.distributions
    ) == pytest.approx(1.0)


def test_podium_probability():
    analysis = RaceOutcomeAnalysis(make_result())

    assert all(distribution.podium_probability == 1.0 for distribution in analysis.distributions)


def test_expected_classification():
    analysis = RaceOutcomeAnalysis(make_result())

    positions = tuple(
        distribution.expected_position for distribution in analysis.expected_classification
    )

    assert positions == tuple(sorted(positions))
    assert fsum(positions) == pytest.approx(6.0)


def test_guaranteed_retirement_distribution():
    result = make_result(
        generator=make_generator(
            mechanical_retirement_probability=1.0,
        ),
    )

    analysis = RaceOutcomeAnalysis(result)

    assert analysis.expected_retirements == 3.0
    assert analysis.no_finisher_probability == 1.0

    for distribution in analysis.distributions:
        assert distribution.retirement_probability == 1.0
        assert distribution.finish_probability == 0.0
        assert distribution.win_probability == 0.0
        assert distribution.podium_probability == 0.0
        assert distribution.points_position_probability == 0.0
        assert distribution.completed_race_time_statistics is None


def test_outcome_analysis_fingerprint():
    first = RaceOutcomeAnalysis(make_result())
    second = RaceOutcomeAnalysis(make_result())

    assert first.fingerprint() == second.fingerprint()


def test_counterfactual_strategy_application():
    state = vehicle_fixtures.make_state()

    strategy = make_strategies()[1]

    revised = strategy.apply(state)

    assert revised.race == state.race

    assert revised.entry_for("D00").planned_stops == (PlannedPitStop(3, "D00_HARD"),)

    assert revised.entry_for("D01") == state.entry_for("D01")
    assert revised.entry_for("D02") == state.entry_for("D02")


def test_counterfactual_initial_state_immutable():
    state = vehicle_fixtures.make_state()

    fingerprint = state.fingerprint()

    make_strategies()[1].apply(state)

    assert state.fingerprint() == fingerprint


def test_counterfactual_final_lap_stop_rejected():
    strategy = CounterfactualStrategy(
        "invalid",
        "D00",
        (PlannedPitStop(10, "D00_HARD"),),
    )

    with pytest.raises(RaceSimulationError):
        strategy.apply(vehicle_fixtures.make_state())


def test_counterfactual_complete_trials():
    result = make_counterfactual()

    assert len(result.strategies) == 3

    assert all(item.simulation.trial_count == 3 for item in result.strategies)


def test_counterfactual_common_random_events():
    result = make_counterfactual(
        generator=SimulationEventGenerator(),
    )

    baseline = result.strategy_for("baseline").simulation

    for alternative in result.strategies[1:]:
        for first, second in zip(
            baseline.trials,
            alternative.simulation.trials,
            strict=True,
        ):
            assert first.seed == second.seed
            assert first.schedule == second.schedule


def test_counterfactual_stop_execution():
    result = make_counterfactual()

    for item in result.strategies:
        for trial in item.simulation.trials:
            entry = trial.result.final_state.entry_for("D00")

            assert entry.executed_stops == item.strategy.stops


def test_counterfactual_identical_strategies():
    baseline = make_strategies()[0]

    alternative = replace(
        baseline,
        strategy_id="identical",
    )

    result = make_counterfactual(
        strategies=(baseline, alternative),
    )

    comparison = result.compare(
        "baseline",
        "identical",
    )

    assert comparison.expected_position_gain == 0.0
    assert comparison.improvement_probability == 0.0
    assert comparison.deterioration_probability == 0.0
    assert comparison.unchanged_position_probability == 1.0
    assert comparison.finish_probability_gain == 0.0

    times = comparison.time_gain_statistics

    assert times is not None
    assert times.mean == 0.0


def test_counterfactual_probability_conservation():
    comparison = make_counterfactual().compare(
        "baseline",
        "early",
    )

    assert (
        comparison.improvement_probability
        + comparison.deterioration_probability
        + comparison.unchanged_position_probability
    ) == pytest.approx(1.0)


def test_counterfactual_time_gain_accounting():
    result = make_counterfactual()

    comparison = result.compare(
        "baseline",
        "early",
    )

    baseline = driver_outcome_distribution(
        result.strategy_for("baseline").simulation,
        "D00",
    )

    alternative = driver_outcome_distribution(
        result.strategy_for("early").simulation,
        "D00",
    )

    for difference, first, second in zip(
        comparison.differences,
        baseline.outcomes,
        alternative.outcomes,
        strict=True,
    ):
        assert difference.position_gain == (first.position - second.position)

        assert difference.time_gain_seconds == pytest.approx(
            first.elapsed_time_seconds - second.elapsed_time_seconds
        )


def test_retirement_time_comparison_excluded():
    result = make_counterfactual(
        generator=make_generator(
            mechanical_retirement_probability=1.0,
        ),
    )

    comparison = result.compare(
        "baseline",
        "early",
    )

    assert comparison.time_gain_statistics is None

    assert all(difference.time_gain_seconds is None for difference in comparison.differences)


def test_invalid_retirement_time_gain_rejected():
    with pytest.raises(RaceSimulationError):
        CounterfactualTrialDifference(
            trial_index=0,
            position_gain=0,
            time_gain_seconds=10.0,
            baseline_finished=False,
            alternative_finished=True,
        )


def test_counterfactual_reproducibility():
    first = make_counterfactual()
    second = make_counterfactual()

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_counterfactual_duplicate_identity_rejected():
    strategy = make_strategies()[0]

    with pytest.raises(RaceSimulationError):
        make_counterfactual(
            strategies=(strategy, strategy),
        )


def test_counterfactual_mixed_drivers_rejected():
    baseline = make_strategies()[0]

    alternative = CounterfactualStrategy(
        "opponent",
        "D01",
        (),
    )

    with pytest.raises(RaceSimulationError):
        make_counterfactual(
            strategies=(baseline, alternative),
        )


def test_counterfactual_total_workload_budget():
    simulator = CounterfactualSimulator(
        fixtures.make_engine().run,
        make_generator(),
        MonteCarloConfig(
            trials=3,
            maximum_driver_laps=269,
        ),
    )

    with pytest.raises(MonteCarloBudgetError):
        simulator.run(
            vehicle_fixtures.make_state(),
            make_strategies(),
        )


def test_counterfactual_alternative_budget():
    simulator = CounterfactualSimulator(
        fixtures.make_engine().run,
        make_generator(),
        MonteCarloConfig(trials=1),
        maximum_alternatives=2,
    )

    with pytest.raises(RaceSimulationError):
        simulator.run(
            vehicle_fixtures.make_state(),
            make_strategies(),
        )


def test_counterfactual_self_comparison_rejected():
    result = make_counterfactual()

    with pytest.raises(RaceSimulationError):
        result.compare("baseline", "baseline")


def test_counterfactual_unknown_strategy_rejected():
    result = make_counterfactual()

    with pytest.raises(RaceSimulationError):
        result.strategy_for("unknown")


def test_counterfactual_ranking():
    result = make_counterfactual()

    expected_positions = tuple(
        driver_outcome_distribution(
            item.simulation,
            item.strategy.driver_id,
        ).expected_position
        for item in result.expected_position_ranking
    )

    assert expected_positions == tuple(sorted(expected_positions))


def test_unpaired_counterfactual_rejected():
    result = make_counterfactual()

    baseline = result.strategy_for("baseline")
    alternative = result.strategy_for("early")

    configuration = MonteCarloConfig(
        trials=3,
        seed=999,
    )

    other = MonteCarloSimulator(
        fixtures.make_engine().run,
        make_generator(),
        configuration,
    ).run(alternative.simulation.initial_state)

    with pytest.raises(RaceSimulationError):
        CounterfactualComparison(
            baseline,
            replace(
                alternative,
                simulation=other,
            ),
        )


def test_deployment_boundary():
    monte_carlo = make_result()
    analysis = RaceOutcomeAnalysis(monte_carlo)

    counterfactual = make_counterfactual()

    comparison = counterfactual.compare(
        "baseline",
        "early",
    )

    assert not monte_carlo.deployment_authorized
    assert not analysis.deployment_authorized
    assert not counterfactual.deployment_authorized
    assert not comparison.deployment_authorized
