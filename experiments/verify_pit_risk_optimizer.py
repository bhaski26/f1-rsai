"""Verify exhaustive risk optimization using synthetic race forecasts."""

from dataclasses import replace
from math import isclose

from f1_rsai.modeling.pit_risk_optimizer import (
    PitRiskCandidate,
    expected_ranking_key,
    nominal_ranking_key,
    risk_ranking_key,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    PlannedPitStop,
    StrategyTyreInventory,
    StrategyTyreSet,
)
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
    PitScenarioFactors,
    PitScenarioSet,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)


def main() -> None:
    hard = TyreDegradationCompound.HARD

    state = PitRaceState(
        driver_id="D00",
        circuit_id="circuit_a",
        completed_laps=20,
        scheduled_laps=22,
        current_tyre=StrategyTyreSet(
            "H01",
            hard,
            10,
            False,
        ),
        used_compounds=(hard,),
    )

    inventory = StrategyTyreInventory(
        (
            StrategyTyreSet(
                "H02",
                hard,
                0,
            ),
        )
    )

    aggressive = PitStrategyPlan(
        race_state=state,
        inventory=inventory,
        stops=(
            PlannedPitStop(
                21,
                "H02",
            ),
        ),
    )

    conservative = replace(
        aggressive,
        stops=(),
    )

    aggressive_baseline = PitUncertaintyBaseline(
        strategy_fingerprint=aggressive.fingerprint(),
        forecast_fingerprint="a" * 64,
        source_kind="explicit_components",
        laps=(
            PitUncertainLap(
                race_lap=21,
                driving_time_seconds=45.0,
                degradation_change_seconds=0.0,
                compound_change_seconds=0.0,
                fuel_change_seconds=0.0,
                track_change_seconds=0.0,
                pit_loss_seconds=10.0,
                lower_pit_loss_seconds=0.0,
                upper_pit_loss_seconds=60.0,
            ),
            PitUncertainLap(
                race_lap=22,
                driving_time_seconds=45.0,
                degradation_change_seconds=0.0,
                compound_change_seconds=0.0,
                fuel_change_seconds=0.0,
                track_change_seconds=0.0,
            ),
        ),
    )

    conservative_baseline = PitUncertaintyBaseline(
        strategy_fingerprint=conservative.fingerprint(),
        forecast_fingerprint="b" * 64,
        source_kind="explicit_components",
        laps=tuple(
            PitUncertainLap(
                race_lap=race_lap,
                driving_time_seconds=55.0,
                degradation_change_seconds=0.0,
                compound_change_seconds=0.0,
                fuel_change_seconds=0.0,
                track_change_seconds=0.0,
            )
            for race_lap in (21, 22)
        ),
    )

    scenario_set = PitScenarioSet(
        scenarios=(
            PitJointScenario(
                PitScenarioProbability(
                    "favourable",
                    0.2,
                ),
                PitScenarioFactors(pit_loss_position=-1.0),
            ),
            PitJointScenario(
                PitScenarioProbability(
                    "nominal",
                    0.7,
                ),
                PitScenarioFactors(),
            ),
            PitJointScenario(
                PitScenarioProbability(
                    "adverse",
                    0.1,
                ),
                PitScenarioFactors(pit_loss_position=1.0),
            ),
        ),
        evidence=PitProbabilityEvidence.SYNTHETIC,
    )

    configuration = PitRiskConfig(
        objective=PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
        confidence_level=0.9,
    )

    evaluator = PitUncertaintyEvaluator(configuration)

    aggressive_candidate = PitRiskCandidate(
        aggressive,
        evaluator.evaluate(
            aggressive_baseline,
            scenario_set,
        ),
    )

    conservative_candidate = PitRiskCandidate(
        conservative,
        evaluator.evaluate(
            conservative_baseline,
            scenario_set,
        ),
    )

    candidates = (
        aggressive_candidate,
        conservative_candidate,
    )

    nominal_best = min(
        candidates,
        key=nominal_ranking_key,
    )

    expected_best = min(
        candidates,
        key=expected_ranking_key,
    )

    risk_best = min(
        candidates,
        key=risk_ranking_key,
    )

    premium = risk_best.expected_time_seconds - expected_best.expected_time_seconds

    improvement = expected_best.risk_score_seconds - risk_best.risk_score_seconds

    checks = (
        (
            "Aggressive nominal time",
            isclose(
                aggressive_candidate.nominal_time_seconds,
                100.0,
            ),
        ),
        (
            "Aggressive expected time",
            isclose(
                aggressive_candidate.expected_time_seconds,
                103.0,
            ),
        ),
        (
            "Aggressive tail risk",
            isclose(
                aggressive_candidate.risk_score_seconds,
                150.0,
            ),
        ),
        (
            "Conservative expected time",
            isclose(
                conservative_candidate.expected_time_seconds,
                110.0,
            ),
        ),
        (
            "Conservative tail risk",
            isclose(
                conservative_candidate.risk_score_seconds,
                110.0,
            ),
        ),
        (
            "Nominal winner",
            nominal_best.plan == aggressive,
        ),
        (
            "Expected-time winner",
            expected_best.plan == aggressive,
        ),
        (
            "Risk-adjusted preference reversal",
            risk_best.plan == conservative,
        ),
        (
            "Expected-time premium",
            isclose(premium, 7.0),
        ),
        (
            "Tail-risk improvement",
            isclose(improvement, 40.0),
        ),
        (
            "Common scenario provenance",
            aggressive_candidate.uncertainty.scenario_set
            == conservative_candidate.uncertainty.scenario_set,
        ),
        (
            "Deployment evidence boundary",
            all(not candidate.deployment_authorized for candidate in candidates),
        ),
    )

    print("=" * 72)
    print("F1-RSAI | PHASE 6.10C | RISK-ADJUSTED OPTIMIZATION")
    print("=" * 72)

    for name, candidate in (
        ("Aggressive", aggressive_candidate),
        ("Conservative", conservative_candidate),
    ):
        print(
            f"{name:14s} | "
            f"Nominal: {candidate.nominal_time_seconds:7.3f} s | "
            f"Expected: {candidate.expected_time_seconds:7.3f} s | "
            f"Risk: {candidate.risk_score_seconds:7.3f} s"
        )

    print("-" * 72)
    print("Nominal winner: Aggressive")
    print("Expected-time winner: Aggressive")
    print("Risk-adjusted winner: Conservative")
    print(f"Expected-time premium: {premium:.3f} s")
    print(f"Tail-risk improvement: {improvement:.3f} s")
    print("-" * 72)

    for name, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    passed_count = sum(passed for _, passed in checks)

    print("=" * 72)

    print(f"Verification: {passed_count}/{len(checks)} passed")

    print("Evidence: SYNTHETIC")
    print("Historical probability calibration: NOT ESTABLISHED")
    print("Deployment authorized: NO")

    if passed_count != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
