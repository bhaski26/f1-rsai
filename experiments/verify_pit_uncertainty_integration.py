"""Verify joint scenario generation and forecast risk propagation."""

from math import isclose

from f1_rsai.modeling.pit_uncertainty_contract import (
    PitProbabilityEvidence,
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertainLap,
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_integration import (
    PitUncertaintyEvaluator,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioAxis,
    PitScenarioFactors,
    PitScenarioGenerator,
    PitScenarioSet,
)


def main() -> None:
    baseline = PitUncertaintyBaseline(
        strategy_fingerprint="a" * 64,
        forecast_fingerprint="b" * 64,
        source_kind="explicit_components",
        laps=tuple(
            PitUncertainLap(
                race_lap=race_lap,
                driving_time_seconds=90.0,
                degradation_change_seconds=2.0,
                compound_change_seconds=-1.0,
                fuel_change_seconds=-0.5,
                track_change_seconds=-0.2,
                pit_loss_seconds=(20.0 if race_lap == 21 else 0.0),
                lower_pit_loss_seconds=(18.0 if race_lap == 21 else 0.0),
                upper_pit_loss_seconds=(24.0 if race_lap == 21 else 0.0),
                traffic_loss_seconds=0.5,
            )
            for race_lap in (21, 22)
        ),
    )

    nominal = PitJointScenario(
        PitScenarioProbability(
            "nominal",
            0.5,
        ),
        PitScenarioFactors(),
    )

    favourable = PitJointScenario(
        PitScenarioProbability(
            "favourable",
            0.25,
        ),
        PitScenarioFactors(
            degradation_multiplier=0.5,
            pit_loss_position=-1.0,
            traffic_multiplier=0.0,
        ),
    )

    adverse = PitJointScenario(
        PitScenarioProbability(
            "adverse",
            0.25,
        ),
        PitScenarioFactors(
            degradation_multiplier=1.5,
            pit_loss_position=1.0,
            traffic_multiplier=2.0,
        ),
    )

    scenario_set = PitScenarioSet(
        scenarios=(
            nominal,
            favourable,
            adverse,
        ),
        evidence=PitProbabilityEvidence.SYNTHETIC,
    )

    result = PitUncertaintyEvaluator(
        PitRiskConfig(
            objective=PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
            confidence_level=0.9,
        )
    ).evaluate(
        baseline,
        scenario_set,
    )

    axes = (
        PitScenarioAxis(
            "pace",
            (
                PitJointScenario(
                    PitScenarioProbability("fast", 0.4),
                    PitScenarioFactors(degradation_multiplier=0.8),
                ),
                PitJointScenario(
                    PitScenarioProbability("slow", 0.6),
                    PitScenarioFactors(degradation_multiplier=1.2),
                ),
            ),
        ),
        PitScenarioAxis(
            "pit",
            (
                PitJointScenario(
                    PitScenarioProbability("short", 0.25),
                    PitScenarioFactors(pit_loss_position=-1.0),
                ),
                PitJointScenario(
                    PitScenarioProbability("normal", 0.5),
                    PitScenarioFactors(),
                ),
                PitJointScenario(
                    PitScenarioProbability("long", 0.25),
                    PitScenarioFactors(pit_loss_position=1.0),
                ),
            ),
        ),
    )

    generated = PitScenarioGenerator().generate(axes)

    checks = (
        (
            "Nominal baseline accounting",
            isclose(
                baseline.nominal_time_seconds,
                201.0,
            ),
        ),
        (
            "Nominal scenario identity",
            isclose(
                result.forecast_for("nominal").remaining_time_seconds,
                201.0,
            ),
        ),
        (
            "Favourable scenario propagation",
            isclose(
                result.forecast_for("favourable").remaining_time_seconds,
                196.0,
            ),
        ),
        (
            "Adverse scenario propagation",
            isclose(
                result.forecast_for("adverse").remaining_time_seconds,
                208.0,
            ),
        ),
        (
            "Expected remaining time",
            isclose(
                result.risk.expected_time_seconds,
                201.5,
            ),
        ),
        (
            "Tail-risk objective",
            isclose(
                result.risk.risk_score_seconds,
                208.0,
            ),
        ),
        (
            "Expected uncertainty adjustment",
            isclose(
                result.expected_adjustment_seconds,
                0.5,
            ),
        ),
        (
            "Cartesian scenario count",
            len(generated.scenarios) == 6,
        ),
        (
            "Generated probability conservation",
            isclose(
                generated.distribution.total_probability,
                1.0,
            ),
        ),
        (
            "Joint scenario probability",
            isclose(
                generated.distribution.probability_for("pace=fast|pit=short"),
                0.1,
            ),
        ),
        (
            "Deterministic scenario generation",
            generated.fingerprint()
            == PitScenarioGenerator().generate(tuple(reversed(axes))).fingerprint(),
        ),
        (
            "Deployment evidence boundary",
            not result.deployment_authorized,
        ),
    )

    print("=" * 72)
    print("F1-RSAI | PHASE 6.10B | UNCERTAINTY PROPAGATION")
    print("=" * 72)

    print(f"Nominal remaining time: " f"{baseline.nominal_time_seconds:.3f} s")

    print("-" * 72)

    for forecast in result.ordered_forecasts:
        print(
            f"{forecast.scenario.scenario_id:12s} | "
            f"Probability: "
            f"{forecast.scenario.probability.probability:6.1%} | "
            f"Time: {forecast.remaining_time_seconds:8.3f} s | "
            f"Adjustment: {forecast.adjustment_seconds:+7.3f} s"
        )

    print("-" * 72)

    print(f"Expected remaining time: " f"{result.risk.expected_time_seconds:.3f} s")

    print(f"Standard deviation: " f"{result.risk.standard_deviation_seconds:.3f} s")

    print(f"CVaR (90%): " f"{result.risk.conditional_value_at_risk_seconds:.3f} s")

    print(f"Generated independent-axis scenarios: " f"{len(generated.scenarios)}")

    print("-" * 72)

    for name, passed in checks:
        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    passed_count = sum(passed for _, passed in checks)

    print("=" * 72)
    print(f"Verification: {passed_count}/{len(checks)} passed")
    print("Joint probability calibration: NOT ESTABLISHED")
    print("Dynamic traffic recomputation: NO")
    print("Deployment authorized: NO")

    if passed_count != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
