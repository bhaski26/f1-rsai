"""Verify robustness mathematics and probability sensitivity."""

from dataclasses import replace

import pytest

from f1_rsai.modeling.pit_probability_sensitivity import (
    PitProbabilitySensitivityAnalyzer,
    PitProbabilityStress,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustnessAnalyzer,
    PitRobustnessError,
    PitRobustnessMatrix,
    PitRobustScenario,
    PitRobustStrategy,
    PitScenarioRegret,
    PitScenarioTime,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)

AGGRESSIVE = "a" * 64
CONSERVATIVE = "b" * 64
DOMINATED = "c" * 64


def make_strategy(identifier, normal, adverse):
    return PitRobustStrategy(
        identifier,
        (
            PitScenarioTime("normal", normal),
            PitScenarioTime("adverse", adverse),
        ),
    )


def make_matrix():
    return PitRobustnessMatrix(
        scenarios=(
            PitRobustScenario("normal", 0.8),
            PitRobustScenario("adverse", 0.2),
        ),
        strategies=(
            make_strategy(AGGRESSIVE, 90.0, 150.0),
            make_strategy(CONSERVATIVE, 110.0, 110.0),
            make_strategy(DOMINATED, 120.0, 160.0),
        ),
    )


@pytest.fixture
def matrix():
    return make_matrix()


@pytest.fixture
def result(matrix):
    return PitRobustnessAnalyzer().evaluate(matrix)


def assessment_for(result, identifier):
    return next(item for item in result.assessments if item.strategy_fingerprint == identifier)


@pytest.mark.parametrize(
    "probability",
    [-0.1, 0.0, 1.1, float("inf"), float("nan"), True],
)
def test_invalid_probability(probability):
    with pytest.raises(TyreDegradationError):
        PitRobustScenario("normal", probability)


@pytest.mark.parametrize(
    "value",
    [-1.0, float("inf"), float("nan"), True],
)
def test_invalid_scenario_time(value):
    with pytest.raises(TyreDegradationError):
        PitScenarioTime("normal", value)


def test_invalid_regret():
    with pytest.raises(PitRobustnessError):
        PitScenarioRegret(
            "normal",
            0.5,
            90.0,
            100.0,
        )


def test_scenario_best_times(matrix):
    assert matrix.best_time_for("normal") == 90.0
    assert matrix.best_time_for("adverse") == 110.0


def test_expected_times(result):
    aggressive = assessment_for(result, AGGRESSIVE)
    conservative = assessment_for(result, CONSERVATIVE)

    assert aggressive.expected_time_seconds == pytest.approx(102.0)
    assert conservative.expected_time_seconds == pytest.approx(110.0)


def test_expected_winner(result):
    assert result.expected_best.strategy_fingerprint == AGGRESSIVE


def test_minimax_winner(result):
    assert result.minimax_best.strategy_fingerprint == CONSERVATIVE


def test_minimax_regret_winner(result):
    assert result.minimax_regret_best.strategy_fingerprint == CONSERVATIVE


def test_expected_regret(result):
    aggressive = assessment_for(result, AGGRESSIVE)
    conservative = assessment_for(result, CONSERVATIVE)

    assert aggressive.expected_regret_seconds == pytest.approx(8.0)
    assert conservative.expected_regret_seconds == pytest.approx(16.0)


def test_maximum_regret(result):
    aggressive = assessment_for(result, AGGRESSIVE)
    conservative = assessment_for(result, CONSERVATIVE)

    assert aggressive.maximum_regret_seconds == 40.0
    assert conservative.maximum_regret_seconds == 20.0


def test_worst_case(result):
    aggressive = assessment_for(result, AGGRESSIVE)

    assert aggressive.worst_case_seconds == 150.0
    assert aggressive.best_case_seconds == 90.0
    assert aggressive.performance_range_seconds == 60.0


def test_optimal_probability(result):
    aggressive = assessment_for(result, AGGRESSIVE)
    conservative = assessment_for(result, CONSERVATIVE)

    assert aggressive.optimal_probability == pytest.approx(0.8)
    assert conservative.optimal_probability == pytest.approx(0.2)


def test_competitive_probability(matrix):
    result = PitRobustnessAnalyzer(optimality_tolerance_seconds=20.0).evaluate(matrix)

    conservative = assessment_for(result, CONSERVATIVE)

    assert conservative.competitive_probability == pytest.approx(1.0)


def test_dominance(result):
    assert not assessment_for(result, AGGRESSIVE).dominated
    assert not assessment_for(result, CONSERVATIVE).dominated
    assert assessment_for(result, DOMINATED).dominated


def test_nondominated_strategies(result):
    identifiers = {item.strategy_fingerprint for item in result.nondominated_strategies}

    assert identifiers == {
        AGGRESSIVE,
        CONSERVATIVE,
    }


def test_perfect_information(result):
    assert result.perfect_information_time_seconds == pytest.approx(94.0)

    assert result.expected_value_of_perfect_information_seconds == pytest.approx(8.0)


def test_expected_regret_identity(result):
    for item in result.assessments:
        assert item.expected_regret_seconds == pytest.approx(
            item.expected_time_seconds - result.perfect_information_time_seconds
        )


def test_single_strategy(matrix):
    result = PitRobustnessAnalyzer().evaluate(
        replace(
            matrix,
            strategies=(matrix.strategies[0],),
        )
    )

    assert result.expected_best.maximum_regret_seconds == 0.0
    assert result.expected_value_of_perfect_information_seconds == 0.0


def test_identical_strategies_not_dominated(matrix):
    identical = make_strategy(
        "d" * 64,
        90.0,
        150.0,
    )

    result = PitRobustnessAnalyzer().evaluate(
        replace(
            matrix,
            strategies=(
                matrix.strategies[0],
                identical,
            ),
        )
    )

    assert len(result.nondominated_strategies) == 2


def test_invalid_probability_sum(matrix):
    with pytest.raises(PitRobustnessError):
        replace(
            matrix,
            scenarios=(
                PitRobustScenario("normal", 0.4),
                PitRobustScenario("adverse", 0.4),
            ),
        )


def test_duplicate_scenario(matrix):
    with pytest.raises(PitRobustnessError):
        replace(
            matrix,
            scenarios=(
                PitRobustScenario("normal", 0.5),
                PitRobustScenario("normal", 0.5),
            ),
        )


def test_duplicate_strategy(matrix):
    with pytest.raises(PitRobustnessError):
        replace(
            matrix,
            strategies=(
                matrix.strategies[0],
                matrix.strategies[0],
            ),
        )


def test_incomplete_scenario_coverage(matrix):
    incomplete = PitRobustStrategy(
        "d" * 64,
        (PitScenarioTime("normal", 100.0),),
    )

    with pytest.raises(PitRobustnessError):
        replace(
            matrix,
            strategies=(incomplete,),
        )


def test_empty_matrix(matrix):
    with pytest.raises(PitRobustnessError):
        replace(matrix, strategies=())


def test_unknown_strategy(matrix):
    with pytest.raises(PitRobustnessError):
        matrix.strategy_for("f" * 64)


def test_unknown_scenario(matrix):
    with pytest.raises(PitRobustnessError):
        matrix.best_time_for("unknown")


def test_order_independent_fingerprint(matrix):
    reordered = replace(
        matrix,
        scenarios=tuple(reversed(matrix.scenarios)),
        strategies=tuple(reversed(matrix.strategies)),
    )

    assert reordered.fingerprint() == matrix.fingerprint()


def test_probability_stress(matrix):
    stressed = PitProbabilityStress(
        "adverse",
        0.5,
    ).apply(matrix)

    probabilities = {item.scenario_id: item.probability for item in stressed.scenarios}

    assert probabilities["adverse"] == 0.5
    assert probabilities["normal"] == pytest.approx(0.5)

    assert stressed.strategies == matrix.strategies


def test_probability_stress_changes_winner(matrix):
    stressed = PitProbabilityStress(
        "adverse",
        0.5,
    ).apply(matrix)

    result = PitRobustnessAnalyzer().evaluate(stressed)

    assert result.expected_best.strategy_fingerprint == CONSERVATIVE


@pytest.mark.parametrize(
    "probability",
    [0.0, 1.0, -0.1, 1.1, float("nan")],
)
def test_invalid_stress_probability(probability):
    with pytest.raises(TyreDegradationError):
        PitProbabilityStress("adverse", probability)


def test_unknown_stress_scenario(matrix):
    with pytest.raises(PitRobustnessError):
        PitProbabilityStress(
            "unknown",
            0.5,
        ).apply(matrix)


def test_sensitivity_transition(matrix):
    result = PitProbabilitySensitivityAnalyzer().evaluate(
        matrix,
        scenario_id="adverse",
        probabilities=(0.1, 0.2, 0.3, 0.4, 0.5),
    )

    assert result.transition_intervals == ((0.3, 0.4),)

    assert result.preference_change_count == 2
    assert not result.robust_across_grid

    assert result.maximum_reference_regret_seconds == pytest.approx(10.0)


def test_stable_sensitivity_grid(matrix):
    result = PitProbabilitySensitivityAnalyzer().evaluate(
        matrix,
        scenario_id="adverse",
        probabilities=(0.1, 0.2, 0.3),
    )

    assert result.robust_across_grid
    assert result.transition_intervals == ()
    assert result.maximum_reference_regret_seconds == 0.0


def test_sensitivity_order_independence(matrix):
    analyzer = PitProbabilitySensitivityAnalyzer()

    first = analyzer.evaluate(
        matrix,
        scenario_id="adverse",
        probabilities=(0.1, 0.2, 0.5),
    )

    second = analyzer.evaluate(
        matrix,
        scenario_id="adverse",
        probabilities=(0.5, 0.1, 0.2),
    )

    assert first.fingerprint() == second.fingerprint()


def test_sensitivity_budget(matrix):
    analyzer = PitProbabilitySensitivityAnalyzer(maximum_points=2)

    with pytest.raises(PitRobustnessError):
        analyzer.evaluate(
            matrix,
            scenario_id="adverse",
            probabilities=(0.1, 0.2, 0.3),
        )


def test_duplicate_grid_value(matrix):
    with pytest.raises(PitRobustnessError):
        PitProbabilitySensitivityAnalyzer().evaluate(
            matrix,
            scenario_id="adverse",
            probabilities=(0.2, 0.2),
        )


def test_empty_grid(matrix):
    with pytest.raises(PitRobustnessError):
        PitProbabilitySensitivityAnalyzer().evaluate(
            matrix,
            scenario_id="adverse",
            probabilities=(),
        )


def test_evidence_boundary(result):
    assert not result.deployment_authorized
    assert result.payload()["probabilities_calibrated"] is False
