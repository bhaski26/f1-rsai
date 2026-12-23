"""Offline verification of exhaustive pit strategy optimization."""

import sys
from dataclasses import replace
from pathlib import Path

from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationBudgetError,
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_candidates import (
    PitStrategyCandidateGenerator,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
    strategy_ranking_key,
)
from f1_rsai.modeling.pit_window_analysis import (
    PitWindowAnalyzer,
)


def main() -> int:
    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[1] / "tests" / "modeling"),
    )

    from test_pit_race_time import make_evaluator
    from test_pit_strategy_optimizer import make_search_inputs
    from tyre_calibration_fixtures import make_inference_engine

    fitted = make_inference_engine()

    hierarchy = type(fitted)(
        replace(
            fitted.artifact,
            allow_extrapolation=True,
        )
    )

    state, inventory = make_search_inputs()

    optimizer = PitStrategyOptimizer(
        make_evaluator(hierarchy),
        PitOptimizationConfig(top_k=5),
    )

    result = optimizer.optimize(state, inventory)

    print("=" * 72)
    print("F1-RSAI PHASE 6.5 - PIT-WINDOW OPTIMIZATION")
    print("=" * 72)
    print("Evidence: synthetic tyre model and assumed pit loss")
    print("Search scope: same-compound non-remounting strategies")
    print()

    print(f"Generated candidates: " f"{result.generated_candidates}")

    print(f"Evaluated candidates: " f"{result.evaluated_candidates}")

    print(f"Infeasible candidates: " f"{result.infeasible_candidates}")

    print(f"Model-domain rejections: " f"{result.model_domain_candidates}")

    passed = 0

    assert result.generated_candidates == 91
    passed += 1

    assert result.generated_candidates == (
        result.evaluated_candidates + result.infeasible_candidates + result.model_domain_candidates
    )
    passed += 1

    assert result.search_complete
    passed += 1

    assert len(result.ranked_results) == 5
    passed += 1

    assert result.best_strategy is not None
    passed += 1

    assert result.best_strategy.future_pit_stops == 0
    passed += 1

    assert result.ranked_results == tuple(
        sorted(
            result.ranked_results,
            key=strategy_ranking_key,
        )
    )
    passed += 1

    print()
    print("TOP FIVE STRATEGIES")
    print("-" * 72)

    best_time = result.best_strategy.remaining_race_time_seconds

    for position, candidate in enumerate(
        result.ranked_results,
        start=1,
    ):
        print(
            f"{position}. "
            f"Time={candidate.remaining_race_time_seconds:.3f}s, "
            f"gap="
            f"{candidate.remaining_race_time_seconds - best_time:.3f}s, "
            f"stops={candidate.future_pit_stops}"
        )

        for stop in candidate.plan.stops:
            print(f"   {stop}")

    window = PitWindowAnalyzer(
        optimizer,
        tolerance_seconds=1.0,
    ).analyze(state, inventory)

    print()
    print("FIRST-STOP PIT-WINDOW ANALYSIS")
    print("-" * 72)

    assert window.best_point is not None
    passed += 1

    for point in window.points:
        print(
            f"Lap {point.pit_lap}: "
            f"{point.best_remaining_time_seconds:.3f}s "
            f"({point.evaluated_candidates} candidates)"
        )

    print(f"Best evaluated stopping lap: " f"{window.best_point.pit_lap}")

    print(f"Competitive laps: " f"{window.competitive_laps}")

    print(f"Contiguous windows: " f"{window.contiguous_windows}")

    assert window.best_point.pit_lap in window.competitive_laps
    passed += 1

    assert window.fingerprint() == (
        PitWindowAnalyzer(optimizer)
        .analyze(
            state,
            inventory,
        )
        .fingerprint()
    )
    passed += 1

    assert result.fingerprint() == (optimizer.optimize(state, inventory).fingerprint())
    passed += 1

    assert not result.deployment_authorized
    passed += 1

    generator = PitStrategyCandidateGenerator(
        PitOptimizationConfig(
            maximum_candidates=2,
            top_k=2,
        )
    )

    try:
        tuple(generator.generate(state, inventory))
    except PitOptimizationBudgetError:
        passed += 1
    else:
        raise AssertionError("Candidate budget was not enforced.")

    print()
    print("=" * 72)
    print(f"VERIFICATION: {passed}/13 CHECKS PASSED")
    print("Historical strategy acceptance: NOT ESTABLISHED")
    print("Global physical optimum: NOT ESTABLISHED")
    print("Deployment authorization: NOT GRANTED")
    print("=" * 72)

    assert passed == 13

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
