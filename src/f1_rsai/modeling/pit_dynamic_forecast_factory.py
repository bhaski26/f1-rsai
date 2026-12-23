"""Construct fresh deterministic and risk-aware forecasting engines."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_dynamic_forecast_context import (
    PitDynamicForecastContext,
)
from f1_rsai.modeling.pit_dynamic_replanning import (
    PitDeterministicReplanningAdapter,
    PitDynamicReplanner,
    PitReplanningCandidate,
    PitReplanningConfig,
)
from f1_rsai.modeling.pit_dynamic_risk import (
    PitDynamicRiskAdapter,
    PitDynamicRiskConfig,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateError,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_early_age_bridge import (
    PitEarlyAgePolicy,
)
from f1_rsai.modeling.pit_lap_pace import (
    PitLapPaceEngine,
)
from f1_rsai.modeling.pit_loss_model import (
    PitLossModel,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_race_time import (
    PitRaceTimeEvaluator,
)
from f1_rsai.modeling.pit_race_time_contract import (
    PitRaceTimeConfig,
)
from f1_rsai.modeling.pit_strategy_constraints import (
    PitStrategyConstraints,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PitTrackCondition,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitScenarioSet,
)
from f1_rsai.modeling.tyre_compound_offset_contract import TyreCompoundOffsetResult
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
)


@dataclass(frozen=True, slots=True)
class PitDynamicForecastFactory:
    """Build forecasting engines from current validated pace evidence."""

    inference: TyreHierarchyInferenceEngine
    pit_loss: PitLossModel
    pace_configuration: PitRaceTimeConfig
    constraints: PitStrategyConstraints
    optimization_configuration: PitOptimizationConfig
    early_age_policy: PitEarlyAgePolicy | None = None
    offsets: TyreCompoundOffsetResult | None = None

    def optimizer(
        self,
        context: PitDynamicForecastContext,
    ) -> PitStrategyOptimizer:
        state = context.snapshot.race_state

        if state.track_condition != PitTrackCondition.GREEN:
            raise PitDynamicStateError(
                "Green-flag forecasting requires a green race state. "
                "Use a condition-aware scenario evaluator otherwise."
            )

        pace = PitLapPaceEngine(
            self.inference,
            context.anchor,
            state.current_tyre.compound,
            offsets=self.offsets,
            configuration=self.pace_configuration,
            early_age_policy=self.early_age_policy,
        )

        evaluator = PitRaceTimeEvaluator(
            pace,
            self.pit_loss,
            constraints=self.constraints,
        )

        return PitStrategyOptimizer(
            evaluator,
            self.optimization_configuration,
        )

    def context_fingerprint(
        self,
        context: PitDynamicForecastContext,
    ) -> str:
        return degradation_fingerprint(
            {
                "context": context.fingerprint(),
                "offsets": (self.offsets.fingerprint() if self.offsets is not None else None),
                "pace": self.pace_configuration.payload(),
                "constraints": self.constraints.payload(),
                "optimization": (self.optimization_configuration.payload()),
                "early_age_policy": (
                    self.early_age_policy.payload() if self.early_age_policy is not None else None
                ),
            }
        )

    def deterministic(
        self,
        context: PitDynamicForecastContext,
        configuration: PitReplanningConfig | None = None,
    ) -> PitDynamicReplanner:
        adapter = PitDeterministicReplanningAdapter(
            self.optimizer(context),
            self.context_fingerprint(context),
        )

        def best(
            snapshot: PitRaceSnapshot,
        ) -> PitReplanningCandidate | None:
            if snapshot != context.snapshot:
                raise PitDynamicStateError("Deterministic factory cannot reuse a stale snapshot.")

            return adapter.best(snapshot)

        def evaluate(
            plan: PitStrategyPlan,
        ) -> PitReplanningCandidate | None:
            if (
                plan.race_state != context.snapshot.race_state
                or plan.inventory != context.snapshot.inventory
            ):
                raise PitDynamicStateError("Deterministic candidate belongs to a stale snapshot.")

            return adapter.evaluate(plan)

        return PitDynamicReplanner(
            best,
            evaluate,
            self.context_fingerprint(context),
            configuration,
        )

    def risk_aware(
        self,
        context: PitDynamicForecastContext,
        scenarios: PitScenarioSet,
        *,
        risk_configuration: PitRiskConfig | None = None,
        budget: PitDynamicRiskConfig | None = None,
        configuration: PitReplanningConfig | None = None,
    ) -> PitDynamicReplanner:
        adapter = PitDynamicRiskAdapter(
            self.optimizer(context),
            context.snapshot,
            scenarios,
            self.context_fingerprint(context),
            risk_configuration=risk_configuration,
            configuration=budget,
        )

        return adapter.replanner(configuration)
