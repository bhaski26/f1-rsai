"""Concrete conditional forecast providers for joint uncertainty."""

from collections.abc import Callable
from dataclasses import replace

from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionScenario,
)
from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecaster,
)
from f1_rsai.modeling.pit_neutralized_uncertainty import (
    neutralized_uncertainty_baseline,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PitTrackCondition,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_traffic_contract import (
    PitTrafficContext,
)
from f1_rsai.modeling.pit_traffic_integration import (
    PitTrafficForecaster,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertaintyBaseline,
)

PitConditionalBaselineProvider = Callable[
    [PitStrategyPlan],
    PitUncertaintyBaseline,
]


def validate_baseline(
    plan: PitStrategyPlan,
    baseline: PitUncertaintyBaseline,
) -> PitUncertaintyBaseline:
    """Require exact strategy identity and remaining-race coverage."""

    if baseline.strategy_fingerprint != plan.fingerprint():
        raise PitUncertaintyError("Conditional baseline strategy identity mismatch.")

    expected_laps = tuple(
        range(
            plan.race_state.completed_laps + 1,
            plan.race_state.scheduled_laps + 1,
        )
    )

    actual_laps = tuple(lap.race_lap for lap in baseline.laps)

    if actual_laps != expected_laps:
        raise PitUncertaintyError("Conditional baseline race horizon mismatch.")

    return baseline


def green_baseline_provider(
    optimizer: PitStrategyOptimizer,
) -> PitConditionalBaselineProvider:
    """Construct a green-flag conditional baseline provider."""

    def evaluate(
        plan: PitStrategyPlan,
    ) -> PitUncertaintyBaseline:
        green_plan = replace(
            plan,
            race_state=replace(
                plan.race_state,
                track_condition=PitTrackCondition.GREEN,
            ),
        )

        outcome = optimizer.evaluate_candidate(green_plan)

        if outcome.status != PitCandidateStatus.EVALUATED or outcome.result is None:
            raise PitUncertaintyError("Green conditional forecast is unavailable.")

        baseline = PitUncertaintyBaseline.from_race_time(outcome.result)

        baseline = replace(
            baseline,
            strategy_fingerprint=plan.fingerprint(),
        )

        return validate_baseline(
            plan,
            baseline,
        )

    return evaluate


def traffic_baseline_provider(
    optimizer: PitStrategyOptimizer,
    forecaster: PitTrafficForecaster,
    context: PitTrafficContext,
) -> PitConditionalBaselineProvider:
    """Construct a traffic-aware conditional baseline provider."""

    def evaluate(
        plan: PitStrategyPlan,
    ) -> PitUncertaintyBaseline:
        green_plan = replace(
            plan,
            race_state=replace(
                plan.race_state,
                track_condition=PitTrackCondition.GREEN,
            ),
        )

        outcome = optimizer.evaluate_candidate(green_plan)

        if outcome.status != PitCandidateStatus.EVALUATED or outcome.result is None:
            raise PitUncertaintyError("Traffic conditional forecast is unavailable.")

        forecast = forecaster.evaluate(
            outcome.result,
            context,
        )

        baseline = PitUncertaintyBaseline.from_traffic(forecast)

        baseline = replace(
            baseline,
            strategy_fingerprint=plan.fingerprint(),
        )

        return validate_baseline(
            plan,
            baseline,
        )

    return evaluate


def neutralization_baseline_provider(
    forecaster: PitNeutralizationForecaster,
    scenario: PitConditionScenario,
) -> PitConditionalBaselineProvider:
    """Construct a condition-aware conditional baseline provider."""

    def evaluate(
        plan: PitStrategyPlan,
    ) -> PitUncertaintyBaseline:
        if plan.race_state != scenario.race_state:
            raise PitUncertaintyError("Neutralization scenario belongs to a stale race state.")

        forecast = forecaster.evaluate(
            plan,
            scenario,
        )

        baseline = neutralized_uncertainty_baseline(forecast)

        return validate_baseline(
            plan,
            baseline,
        )

    return evaluate
