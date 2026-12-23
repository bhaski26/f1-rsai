"""Verify conditional scenario probability conservation."""

from math import fsum, isclose

from f1_rsai.modeling.pit_integrated_scenario_optimizer import (
    PitScenarioEnvironment,
)
from f1_rsai.modeling.pit_joint_uncertainty import (
    PitConditionalEnvironment,
    PitJointEnvironmentSet,
)
from f1_rsai.modeling.pit_strategy_contract import PitStrategyPlan
from f1_rsai.modeling.pit_strategy_robustness import PitRobustScenario
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioFactors,
    PitScenarioSet,
)


def unavailable_baseline(
    plan: PitStrategyPlan,
) -> PitUncertaintyBaseline:
    raise RuntimeError("Probability-only verification does not evaluate forecasts.")


def make_parent(
    identifier: str,
    probability: float,
    adverse_probability: float,
    fingerprint: str,
) -> PitConditionalEnvironment:
    return PitConditionalEnvironment(
        environment=PitScenarioEnvironment(
            PitRobustScenario(
                identifier,
                probability,
            ),
            fingerprint,
        ),
        scenario_set=PitScenarioSet(
            scenarios=(
                PitJointScenario(
                    PitScenarioProbability(
                        "nominal",
                        1.0 - adverse_probability,
                    ),
                    PitScenarioFactors(),
                ),
                PitJointScenario(
                    PitScenarioProbability(
                        "adverse",
                        adverse_probability,
                    ),
                    PitScenarioFactors(additional_lap_seconds=5.0),
                ),
            )
        ),
        baseline=unavailable_baseline,
    )


def main() -> None:
    joint = PitJointEnvironmentSet(
        (
            make_parent(
                "green",
                0.8,
                0.1,
                "a" * 64,
            ),
            make_parent(
                "neutralized",
                0.2,
                0.5,
                "b" * 64,
            ),
        )
    )

    probabilities = {
        (
            item.parent.environment.scenario.scenario_id,
            item.scenario.scenario_id,
        ): item.probability
        for item in joint.joint_environments
    }

    total = fsum(probabilities.values())

    checks = (
        (
            "Joint scenario count",
            joint.scenario_count == 4,
        ),
        (
            "Green nominal probability",
            isclose(
                probabilities[("green", "nominal")],
                0.72,
            ),
        ),
        (
            "Green adverse probability",
            isclose(
                probabilities[("green", "adverse")],
                0.08,
            ),
        ),
        (
            "Neutralized nominal probability",
            isclose(
                probabilities[("neutralized", "nominal")],
                0.10,
            ),
        ),
        (
            "Neutralized adverse probability",
            isclose(
                probabilities[("neutralized", "adverse")],
                0.10,
            ),
        ),
        (
            "Joint probability conservation",
            isclose(total, 1.0),
        ),
        (
            "Unique environment identities",
            len({item.scenario_id for item in joint.joint_environments}) == 4,
        ),
        (
            "Complete forecast bindings",
            len(joint.bindings) == 4,
        ),
        (
            "Deterministic ordering",
            PitJointEnvironmentSet(tuple(reversed(joint.parents))).fingerprint()
            == joint.fingerprint(),
        ),
        (
            "Deployment evidence boundary",
            not joint.deployment_authorized,
        ),
    )

    print("=" * 76)
    print("F1-RSAI | PHASE 6.10 | JOINT CONDITIONAL UNCERTAINTY")
    print("=" * 76)

    for (environment, scenario), probability in sorted(probabilities.items()):
        print(f"{environment:14s} | " f"{scenario:10s} | " f"Probability: {probability:7.2%}")

    print("-" * 76)
    print(f"Total probability: {total:.6f}")
    print("-" * 76)

    for name, passed in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    passed_count = sum(passed for _, passed in checks)

    print("=" * 76)
    print(f"Verification: {passed_count}/{len(checks)} passed")
    print("Historical probability calibration: NOT ESTABLISHED")
    print("Deployment authorized: NO")

    if passed_count != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
