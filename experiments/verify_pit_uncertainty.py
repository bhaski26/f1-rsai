"""Demonstrate and verify deterministic strategy risk calculations."""

from math import isclose, sqrt

from f1_rsai.modeling.pit_risk_comparison import (
    PitPairedRiskComparison,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitProbabilityEvidence,
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioDistribution,
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_model import (
    PitScenarioTime,
    PitStrategyRiskModel,
    PitStrategyTimeDistribution,
)


def main() -> None:
    distribution = PitScenarioDistribution(
        scenarios=(
            PitScenarioProbability("green", 0.5),
            PitScenarioProbability("vsc", 0.3),
            PitScenarioProbability("sc", 0.2),
        ),
        evidence=PitProbabilityEvidence.SYNTHETIC,
    )

    def make_strategy(
        identifier: str,
        times: tuple[float, float, float],
    ) -> PitStrategyTimeDistribution:
        return PitStrategyTimeDistribution(
            strategy_fingerprint=identifier * 64,
            distribution=distribution,
            outcomes=tuple(
                PitScenarioTime(
                    scenario_id,
                    time,
                    str(index + 1) * 64,
                )
                for index, (scenario_id, time) in enumerate(
                    zip(
                        ("green", "vsc", "sc"),
                        times,
                        strict=True,
                    )
                )
            ),
        )

    baseline = make_strategy(
        "a",
        (100.0, 110.0, 140.0),
    )

    alternative = make_strategy(
        "b",
        (95.0, 110.0, 150.0),
    )

    aggressive = make_strategy(
        "c",
        (90.0, 100.0, 160.0),
    )

    conservative = make_strategy(
        "d",
        (110.0, 110.0, 110.0),
    )

    expected_model = PitStrategyRiskModel()

    cvar_model = PitStrategyRiskModel(
        PitRiskConfig(
            objective=(PitRiskObjective.CONDITIONAL_VALUE_AT_RISK),
            confidence_level=0.9,
        )
    )

    comparison = PitPairedRiskComparison(
        baseline=expected_model.evaluate(baseline),
        alternative=expected_model.evaluate(alternative),
    )

    checks = (
        (
            "Probability conservation",
            isclose(
                distribution.total_probability,
                1.0,
            ),
        ),
        (
            "Expected time",
            isclose(
                baseline.expected_time_seconds,
                111.0,
            ),
        ),
        (
            "Variance",
            isclose(
                baseline.variance_seconds_squared,
                229.0,
            ),
        ),
        (
            "Standard deviation",
            isclose(
                baseline.standard_deviation_seconds,
                sqrt(229.0),
            ),
        ),
        (
            "Weighted quantile",
            baseline.quantile(0.7) == 110.0,
        ),
        (
            "Fractional-tail CVaR",
            isclose(
                baseline.conditional_value_at_risk(0.75),
                134.0,
            ),
        ),
        (
            "Target exceedance",
            isclose(
                baseline.probability_exceeding(110.0),
                0.2,
            ),
        ),
        (
            "Paired expected advantage",
            isclose(
                comparison.expected_advantage_seconds,
                0.5,
            ),
        ),
        (
            "Paired probability conservation",
            isclose(
                comparison.alternative_win_probability
                + comparison.baseline_win_probability
                + comparison.tie_probability,
                1.0,
            ),
        ),
        (
            "Expected-time strategy preference",
            expected_model.evaluate(aggressive).risk_score_seconds
            < expected_model.evaluate(conservative).risk_score_seconds,
        ),
        (
            "Risk-adjusted preference reversal",
            cvar_model.evaluate(aggressive).risk_score_seconds
            > cvar_model.evaluate(conservative).risk_score_seconds,
        ),
        (
            "Deployment evidence boundary",
            not expected_model.evaluate(baseline).deployment_authorized,
        ),
    )

    print("=" * 68)
    print("F1-RSAI | PHASE 6.10A | STRATEGY UNCERTAINTY")
    print("=" * 68)

    print(f"Expected time: " f"{baseline.expected_time_seconds:.3f} s")

    print(f"Standard deviation: " f"{baseline.standard_deviation_seconds:.3f} s")

    print(f"VaR (70%): " f"{baseline.quantile(0.7):.3f} s")

    print(f"CVaR (75%): " f"{baseline.conditional_value_at_risk(0.75):.3f} s")

    print(f"Alternative win probability: " f"{comparison.alternative_win_probability:.1%}")

    print(f"Baseline win probability: " f"{comparison.baseline_win_probability:.1%}")

    print(f"Tie probability: " f"{comparison.tie_probability:.1%}")

    print("-" * 68)

    for name, strategy in (
        ("Aggressive", aggressive),
        ("Conservative", conservative),
    ):
        expected = expected_model.evaluate(strategy).risk_score_seconds

        cvar = cvar_model.evaluate(strategy).risk_score_seconds

        print(f"{name:15s} | " f"Expected: {expected:8.3f} s | " f"CVaR: {cvar:8.3f} s")

    print("-" * 68)

    for name, passed in checks:
        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    passed_count = sum(passed for _, passed in checks)

    print("=" * 68)

    print(f"Verification: {passed_count}/{len(checks)} passed")

    print("Historical probability calibration: NOT ESTABLISHED")
    print("Deployment authorized: NO")

    if passed_count != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
