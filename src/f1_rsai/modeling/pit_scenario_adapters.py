"""Concrete race forecast adapters for shared scenario optimization."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_integrated_scenario_optimizer import (
    PitIntegratedScenarioError,
    PitScenarioEnvironment,
    PitScenarioOutcome,
    PitScenarioOutcomeStatus,
)
from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionScenario,
)
from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecaster,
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
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)


@dataclass(frozen=True, slots=True)
class PitScenarioForecast:
    """Normalized time forecast with source identity."""

    remaining_time_seconds: float
    forecast_fingerprint: str


PitForecastFunction = Callable[
    [PitStrategyPlan],
    PitScenarioForecast,
]


@dataclass(frozen=True, slots=True)
class PitForecastBinding:
    """Bind a declared environment to a concrete forecast function."""

    environment: PitScenarioEnvironment
    forecast: PitForecastFunction
    prohibited_pit_laps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not callable(self.forecast):
            raise PitIntegratedScenarioError("Forecast binding must be callable.")

        if not isinstance(self.prohibited_pit_laps, tuple):
            raise PitIntegratedScenarioError("Prohibited pit laps must be a tuple.")

        if any(
            isinstance(lap, bool) or not isinstance(lap, int) or lap < 1
            for lap in self.prohibited_pit_laps
        ):
            raise PitIntegratedScenarioError("Invalid prohibited pit lap.")

        if self.prohibited_pit_laps != tuple(sorted(set(self.prohibited_pit_laps))):
            raise PitIntegratedScenarioError("Prohibited pit laps must be unique and ordered.")


class PitScenarioForecastRouter:
    """Dispatch candidates to their bound scenario forecasting engines."""

    def __init__(
        self,
        optimizer: PitStrategyOptimizer,
        bindings: tuple[PitForecastBinding, ...],
    ) -> None:
        if not isinstance(bindings, tuple) or not bindings:
            raise PitIntegratedScenarioError("Forecast bindings must be a nonempty tuple.")

        self.optimizer = optimizer

        self.bindings = {binding.environment.scenario.scenario_id: binding for binding in bindings}

        if len(self.bindings) != len(bindings):
            raise PitIntegratedScenarioError("Duplicate scenario forecast binding.")

    def __call__(
        self,
        plan: PitStrategyPlan,
        environment: PitScenarioEnvironment,
    ) -> PitScenarioOutcome:
        scenario_id = environment.scenario.scenario_id
        strategy_id = plan.fingerprint()

        binding = self.bindings.get(scenario_id)

        if binding is None:
            raise PitIntegratedScenarioError("No forecast binding for scenario.")

        if binding.environment != environment:
            raise PitIntegratedScenarioError("Forecast environment identity mismatch.")

        if any(stop.pit_lap in binding.prohibited_pit_laps for stop in plan.stops):
            return PitScenarioOutcome(
                scenario_id,
                strategy_id,
                PitScenarioOutcomeStatus.INFEASIBLE,
                reason="Pit lane unavailable on a planned stop lap.",
            )

        green_plan = replace(
            plan,
            race_state=replace(
                plan.race_state,
                track_condition=PitTrackCondition.GREEN,
            ),
        )

        outcome = self.optimizer.evaluate_candidate(green_plan)

        if outcome.status == PitCandidateStatus.INFEASIBLE:
            return PitScenarioOutcome(
                scenario_id,
                strategy_id,
                PitScenarioOutcomeStatus.INFEASIBLE,
                reason=outcome.reason or "Strategy infeasible.",
            )

        if outcome.status == PitCandidateStatus.MODEL_DOMAIN:
            return PitScenarioOutcome(
                scenario_id,
                strategy_id,
                PitScenarioOutcomeStatus.MODEL_DOMAIN,
                reason=outcome.reason or "Model domain unavailable.",
            )

        if outcome.status != PitCandidateStatus.EVALUATED or outcome.result is None:
            raise PitIntegratedScenarioError("Unexpected underlying candidate outcome.")

        forecast = binding.forecast(plan)

        return PitScenarioOutcome(
            scenario_id,
            strategy_id,
            PitScenarioOutcomeStatus.EVALUATED,
            remaining_time_seconds=forecast.remaining_time_seconds,
            forecast_fingerprint=forecast.forecast_fingerprint,
        )


def green_forecast(
    optimizer: PitStrategyOptimizer,
) -> PitForecastFunction:
    """Adapt the deterministic green-flag race-time evaluator."""

    def evaluate(
        plan: PitStrategyPlan,
    ) -> PitScenarioForecast:
        green_plan = replace(
            plan,
            race_state=replace(
                plan.race_state,
                track_condition=PitTrackCondition.GREEN,
            ),
        )

        result = optimizer.evaluator.evaluate(green_plan)

        return PitScenarioForecast(
            result.remaining_race_time_seconds,
            result.fingerprint(),
        )

    return evaluate


def traffic_forecast(
    optimizer: PitStrategyOptimizer,
    forecaster: PitTrafficForecaster,
    context: PitTrafficContext,
) -> PitForecastFunction:
    """Adapt traffic-aware race-time forecasts."""

    def evaluate(
        plan: PitStrategyPlan,
    ) -> PitScenarioForecast:
        green_plan = replace(
            plan,
            race_state=replace(
                plan.race_state,
                track_condition=PitTrackCondition.GREEN,
            ),
        )

        baseline = optimizer.evaluator.evaluate(green_plan)

        result = forecaster.evaluate(
            baseline,
            context,
        )

        return PitScenarioForecast(
            result.remaining_race_time_seconds,
            result.fingerprint(),
        )

    return evaluate


def neutralization_forecast(
    forecaster: PitNeutralizationForecaster,
    scenario: PitConditionScenario,
) -> PitForecastFunction:
    """Adapt SC/VSC-aware remaining race-time forecasts."""

    def evaluate(
        plan: PitStrategyPlan,
    ) -> PitScenarioForecast:
        result = forecaster.evaluate(
            plan,
            scenario,
        )

        return PitScenarioForecast(
            result.remaining_race_time_seconds,
            result.fingerprint(),
        )

    return evaluate


def environment_fingerprint(
    *,
    forecast_kind: str,
    source_fingerprints: tuple[str, ...],
    prohibited_pit_laps: tuple[int, ...] = (),
) -> str:
    """Construct a deterministic environment provenance identity."""

    return degradation_fingerprint(
        {
            "forecast_kind": forecast_kind,
            "source_fingerprints": list(source_fingerprints),
            "prohibited_pit_laps": list(prohibited_pit_laps),
        }
    )
