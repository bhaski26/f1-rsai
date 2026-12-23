"""Verify Phase 6.10 robustness and probability sensitivity."""

from math import isclose

from f1_rsai.modeling.pit_probability_sensitivity import (
    PitProbabilitySensitivityAnalyzer,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustnessAnalyzer,
    PitRobustnessMatrix,
    PitRobustScenario,
    PitRobustStrategy,
    PitScenarioTime,
)

AGGRESSIVE = "a" * 64
CONSERVATIVE = "b" * 64
DOMINATED = "c" * 64


def make_strategy(
    identifier: str,
    normal: float,
    adverse: float,
) -> PitRobustStrategy:
    return PitRobustStrategy(
        identifier,
        (
            PitScenarioTime("normal", normal),
            PitScenarioTime("adverse", adverse),
        ),
    )


def main() -> None:
    matrix = PitRobustnessMatrix(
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

    result = PitRobustnessAnalyzer().evaluate(matrix)

    sensitivity = PitProbabilitySensitivityAnalyzer().evaluate(
        matrix,
        scenario_id="adverse",
        probabilities=(
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
        ),
    )

    assessments = {item.strategy_fingerprint: item for item in result.assessments}

    aggressive = assessments[AGGRESSIVE]
    conservative = assessments[CONSERVATIVE]

    checks = (
        (
            "Aggressive expected time",
            isclose(
                aggressive.expected_time_seconds,
                102.0,
            ),
        ),
        (
            "Conservative expected time",
            isclose(
                conservative.expected_time_seconds,
                110.0,
            ),
        ),
        (
            "Aggressive expected regret",
            isclose(
                aggressive.expected_regret_seconds,
                8.0,
            ),
        ),
        (
            "Conservative expected regret",
            isclose(
                conservative.expected_regret_seconds,
                16.0,
            ),
        ),
        (
            "Aggressive maximum regret",
            isclose(
                aggressive.maximum_regret_seconds,
                40.0,
            ),
        ),
        (
            "Conservative maximum regret",
            isclose(
                conservative.maximum_regret_seconds,
                20.0,
            ),
        ),
        (
            "Expected-time winner",
            result.expected_best.strategy_fingerprint == AGGRESSIVE,
        ),
        (
            "Minimax winner",
            result.minimax_best.strategy_fingerprint == CONSERVATIVE,
        ),
        (
            "Minimax-regret winner",
            result.minimax_regret_best.strategy_fingerprint == CONSERVATIVE,
        ),
        (
            "Dominated strategy detection",
            assessments[DOMINATED].dominated,
        ),
        (
            "Nondominated strategy count",
            len(result.nondominated_strategies) == 2,
        ),
        (
            "Perfect-information time",
            isclose(
                result.perfect_information_time_seconds,
                94.0,
            ),
        ),
        (
            "Expected value of perfect information",
            isclose(
                result.expected_value_of_perfect_information_seconds,
                8.0,
            ),
        ),
        (
            "Probability sensitivity reversal",
            sensitivity.transition_intervals == ((0.3, 0.4),),
        ),
        (
            "Maximum stressed reference regret",
            isclose(
                sensitivity.maximum_reference_regret_seconds,
                10.0,
            ),
        ),
        (
            "Deployment evidence boundary",
            not result.deployment_authorized,
        ),
    )

    print("=" * 76)
    print("F1-RSAI | PHASE 6.10D-E | ROBUSTNESS AND SENSITIVITY")
    print("=" * 76)

    for name, item in (
        ("Aggressive", aggressive),
        ("Conservative", conservative),
        ("Dominated", assessments[DOMINATED]),
    ):
        print(
            f"{name:14s} | "
            f"Expected: {item.expected_time_seconds:7.3f} s | "
            f"Worst: {item.worst_case_seconds:7.3f} s | "
            f"Max regret: {item.maximum_regret_seconds:7.3f} s"
        )

    print("-" * 76)

    print("Perfect-information time: " f"{result.perfect_information_time_seconds:.3f} s")

    print(
        "Expected value of perfect information: "
        f"{result.expected_value_of_perfect_information_seconds:.3f} s"
    )

    print("-" * 76)
    print("PROBABILITY SENSITIVITY")

    for point in sensitivity.points:
        winner = "Aggressive" if point.winner_fingerprint == AGGRESSIVE else "Conservative"

        print(
            f"Adverse probability: "
            f"{point.stress.target_probability:6.1%} | "
            f"Winner: {winner:12s} | "
            f"Reference regret: "
            f"{point.reference_regret_seconds:6.3f} s"
        )

    print("-" * 76)

    for name, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    passed_count = sum(passed for _, passed in checks)

    print("=" * 76)

    print(f"Verification: {passed_count}/{len(checks)} passed")

    print("Evidence: SYNTHETIC")
    print("Historical probability calibration: NOT ESTABLISHED")
    print("Deployment authorized: NO")

    if passed_count != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
