"""Scenario-aware dynamic strategy replanning."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_dynamic_replanning import (
    PitDynamicReplanner,
    PitReplanningCandidate,
    PitReplanningConfig,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateError,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_integrated_scenario_optimizer import (
    PitEnvironmentEvaluator,
    PitIntegratedScenarioOptimizer,
    PitScenarioEnvironment,
    PitScenarioOutcomeStatus,
    validate_environments,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
    PitScenarioDistribution,
    PitScenarioProbability,
)
from f1_rsai.modeling.pit_uncertainty_model import (
    PitScenarioTime,
    PitStrategyRiskModel,
    PitStrategyTimeDistribution,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_integer,
)

PIT_DYNAMIC_SCENARIO_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class PitDynamicScenarioConfig:
    """Maximum scenario evaluations per optimization search."""

    maximum_scenario_evaluations: int = 100_000

    def __post_init__(self) -> None:
        validate_integer(
            "maximum_scenario_evaluations",
            self.maximum_scenario_evaluations,
            minimum=1,
        )

    def payload(self) -> dict[str, object]:
        return {
            "maximum_scenario_evaluations": (self.maximum_scenario_evaluations),
        }


class PitDynamicScenarioAdapter:
    """Select robustly feasible strategies using a common risk objective."""

    def __init__(
        self,
        snapshot: PitRaceSnapshot,
        optimization_configuration: PitOptimizationConfig,
        environments: tuple[PitScenarioEnvironment, ...],
        evaluator: PitEnvironmentEvaluator,
        forecast_context_fingerprint: str,
        *,
        risk_configuration: PitRiskConfig | None = None,
        configuration: PitDynamicScenarioConfig | None = None,
    ) -> None:
        validate_digest(
            "forecast_context_fingerprint",
            forecast_context_fingerprint,
        )

        validate_environments(environments)

        if not callable(evaluator):
            raise PitDynamicStateError("Scenario evaluator must be callable.")

        self.snapshot = snapshot
        self.optimization_configuration = optimization_configuration

        self.environments = tuple(
            sorted(
                environments,
                key=lambda environment: (environment.scenario.scenario_id),
            )
        )

        self.evaluator = evaluator

        self.risk_configuration = (
            PitRiskConfig() if risk_configuration is None else risk_configuration
        )

        self.configuration = PitDynamicScenarioConfig() if configuration is None else configuration

        self.distribution = PitScenarioDistribution(
            tuple(
                PitScenarioProbability(
                    environment.scenario.scenario_id,
                    environment.scenario.probability,
                )
                for environment in self.environments
            )
        )

        self.risk_model = PitStrategyRiskModel(self.risk_configuration)

        self.evaluation_context_fingerprint = degradation_fingerprint(
            {
                "version": PIT_DYNAMIC_SCENARIO_VERSION,
                "snapshot": snapshot.fingerprint(),
                "forecast_context": (forecast_context_fingerprint),
                "optimization": (optimization_configuration.payload()),
                "risk": self.risk_configuration.payload(),
                "configuration": self.configuration.payload(),
                "environments": [
                    {
                        "scenario_id": (environment.scenario.scenario_id),
                        "probability": (environment.scenario.probability),
                        "environment_fingerprint": (environment.environment_fingerprint),
                    }
                    for environment in self.environments
                ],
            }
        )

    def validate_plan(
        self,
        plan: PitStrategyPlan,
    ) -> None:
        if plan.race_state != self.snapshot.race_state or plan.inventory != self.snapshot.inventory:
            raise PitDynamicStateError("Scenario strategy belongs to a stale snapshot.")

    def evaluate(
        self,
        plan: PitStrategyPlan,
    ) -> PitReplanningCandidate | None:
        self.validate_plan(plan)

        if self.snapshot.race_finished:
            return None

        if len(self.environments) > self.configuration.maximum_scenario_evaluations:
            raise PitDynamicStateError("Scenario evaluation budget exceeded.")

        outcomes: list[PitScenarioTime] = []

        rejected = False

        for environment in self.environments:
            outcome = self.evaluator(
                plan,
                environment,
            )

            if outcome.scenario_id != environment.scenario.scenario_id:
                raise PitDynamicStateError("Scenario outcome identity mismatch.")

            if outcome.strategy_fingerprint != plan.fingerprint():
                raise PitDynamicStateError("Scenario outcome strategy mismatch.")

            if outcome.status != PitScenarioOutcomeStatus.EVALUATED:
                rejected = True
                continue

            if outcome.remaining_time_seconds is None or outcome.forecast_fingerprint is None:
                raise PitDynamicStateError("Evaluated scenario has incomplete forecast evidence.")

            outcomes.append(
                PitScenarioTime(
                    scenario_id=outcome.scenario_id,
                    remaining_time_seconds=(outcome.remaining_time_seconds),
                    forecast_fingerprint=(outcome.forecast_fingerprint),
                )
            )

        if rejected:
            return None

        return self.score(
            plan,
            tuple(outcomes),
        )

    def score(
        self,
        plan: PitStrategyPlan,
        outcomes: tuple[PitScenarioTime, ...],
    ) -> PitReplanningCandidate:
        self.validate_plan(plan)

        distribution = PitStrategyTimeDistribution(
            strategy_fingerprint=plan.fingerprint(),
            distribution=self.distribution,
            outcomes=outcomes,
        )

        risk = self.risk_model.evaluate(distribution)

        return PitReplanningCandidate(
            plan=plan,
            score_seconds=risk.risk_score_seconds,
            forecast_fingerprint=risk.fingerprint(),
            evaluation_context_fingerprint=(self.evaluation_context_fingerprint),
        )

    @staticmethod
    def ranking_key(
        candidate: PitReplanningCandidate,
    ) -> tuple[float, int, str]:
        return (
            candidate.score_seconds,
            candidate.plan.future_pit_stops,
            candidate.plan.fingerprint(),
        )

    def best(
        self,
        snapshot: PitRaceSnapshot,
    ) -> PitReplanningCandidate | None:
        if snapshot != self.snapshot:
            raise PitDynamicStateError("Scenario adapter cannot reuse a stale snapshot.")

        if snapshot.race_finished:
            return None

        optimizer = PitIntegratedScenarioOptimizer(
            self.optimization_configuration,
            self.evaluator,
            maximum_scenario_evaluations=(self.configuration.maximum_scenario_evaluations),
        )

        result = optimizer.optimize(
            snapshot.race_state,
            snapshot.inventory,
            self.environments,
        )

        best: PitReplanningCandidate | None = None

        for candidate in result.candidates:
            if not candidate.robustly_feasible:
                continue

            outcomes: list[PitScenarioTime] = []

            for outcome in candidate.outcomes:
                if outcome.remaining_time_seconds is None or outcome.forecast_fingerprint is None:
                    raise PitDynamicStateError("Robust candidate has incomplete scenario evidence.")

                outcomes.append(
                    PitScenarioTime(
                        scenario_id=outcome.scenario_id,
                        remaining_time_seconds=(outcome.remaining_time_seconds),
                        forecast_fingerprint=(outcome.forecast_fingerprint),
                    )
                )

            scored = self.score(
                candidate.plan,
                tuple(outcomes),
            )

            if best is None or self.ranking_key(scored) < self.ranking_key(best):
                best = scored

        return best

    def replanner(
        self,
        configuration: PitReplanningConfig | None = None,
    ) -> PitDynamicReplanner:
        return PitDynamicReplanner(
            self.best,
            self.evaluate,
            self.evaluation_context_fingerprint,
            configuration,
        )
