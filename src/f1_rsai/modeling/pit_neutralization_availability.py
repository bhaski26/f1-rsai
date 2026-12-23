"""Pit-lane availability-aware neutralization forecasting and search."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_lane_availability import (
    PitLaneAvailability,
)
from f1_rsai.modeling.pit_neutralization_contract import (
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecast,
    PitNeutralizationForecaster,
)
from f1_rsai.modeling.pit_neutralization_optimizer import (
    PitNeutralizationOptimizationResult,
    PitNeutralizationOptimizer,
)
from f1_rsai.modeling.pit_race_time import (
    PitRaceTimeEvaluator,
)
from f1_rsai.modeling.pit_strategy_constraints import (
    PitStrategyConstraints,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)


@dataclass(frozen=True, slots=True)
class PitAvailabilityOptimizationResult:
    availability: PitLaneAvailability
    original_constraints: PitStrategyConstraints
    effective_constraints: PitStrategyConstraints
    optimization: PitNeutralizationOptimizationResult

    def __post_init__(self) -> None:
        expected = self.availability.apply_constraints(self.original_constraints)

        if self.effective_constraints != expected:
            raise PitNeutralizationError("Effective constraints do not match availability.")

        if self.optimization.scenario != self.availability.scenario:
            raise PitNeutralizationError("Optimization scenario does not match availability.")

        for result in self.optimization.ranked_results:
            self.availability.require_permitted(result.plan)

            if result.baseline.feasibility.constraints != self.effective_constraints:
                raise PitNeutralizationError("Ranked strategy uses incorrect constraints.")

    @property
    def best_strategy(self) -> PitNeutralizationForecast | None:
        return self.optimization.best_strategy

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "availability_fingerprint": (self.availability.fingerprint()),
            "original_constraints_fingerprint": (self.original_constraints.fingerprint()),
            "effective_constraints_fingerprint": (self.effective_constraints.fingerprint()),
            "optimization_fingerprint": (self.optimization.fingerprint()),
            "closed_laps": list(self.availability.closed_laps),
            "generated_candidates": (self.optimization.generated_candidates),
            "evaluated_candidates": (self.optimization.evaluated_candidates),
            "infeasible_candidates": (self.optimization.infeasible_candidates),
            "model_domain_candidates": (self.optimization.model_domain_candidates),
            "official_race_control_verified": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitAvailabilityForecaster:
    """Reject prohibited stops before condition-dependent forecasting."""

    def __init__(
        self,
        forecaster: PitNeutralizationForecaster,
    ) -> None:
        self.forecaster = forecaster

    def evaluate(
        self,
        plan: PitStrategyPlan,
        availability: PitLaneAvailability,
    ) -> PitNeutralizationForecast:
        availability.require_permitted(plan)

        return self.forecaster.evaluate(
            plan,
            availability.scenario,
        )


class PitAvailabilityOptimizer:
    """Apply pit-lane closures before exhaustive strategy evaluation."""

    def __init__(
        self,
        optimizer: PitNeutralizationOptimizer,
    ) -> None:
        self.optimizer = optimizer

    def optimize(
        self,
        availability: PitLaneAvailability,
        inventory: StrategyTyreInventory,
    ) -> PitAvailabilityOptimizationResult:
        original_optimizer = self.optimizer.optimizer
        original_evaluator = original_optimizer.evaluator

        original_constraints = original_evaluator.feasibility.constraints

        effective_constraints = availability.apply_constraints(original_constraints)

        evaluator = PitRaceTimeEvaluator(
            original_evaluator.pace,
            self.optimizer.forecaster.pit_loss,
            constraints=effective_constraints,
        )

        strategy_optimizer = PitStrategyOptimizer(
            evaluator,
            original_optimizer.configuration,
        )

        neutralization_optimizer = PitNeutralizationOptimizer(
            strategy_optimizer,
            self.optimizer.forecaster.pit_loss,
            self.optimizer.forecaster.configuration,
        )

        optimization = neutralization_optimizer.optimize(
            availability.scenario,
            inventory,
        )

        return PitAvailabilityOptimizationResult(
            availability=availability,
            original_constraints=original_constraints,
            effective_constraints=effective_constraints,
            optimization=optimization,
        )
