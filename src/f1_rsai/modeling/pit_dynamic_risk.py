"""Uncertainty-aware dynamic pit-strategy replanning."""

from collections.abc import Callable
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
from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_integration import (
    PitUncertaintyEvaluator,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitScenarioSet,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_integer,
)

PIT_DYNAMIC_RISK_VERSION = "1.0.0"

PitDynamicBaselineProvider = Callable[
    [PitStrategyPlan],
    PitUncertaintyBaseline | None,
]


@dataclass(frozen=True, slots=True)
class PitDynamicRiskConfig:
    """Resource limits for uncertainty-aware replanning."""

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


class PitDynamicRiskAdapter:
    """Evaluate all candidate strategies under common uncertainty."""

    def __init__(
        self,
        optimizer: PitStrategyOptimizer,
        snapshot: PitRaceSnapshot,
        scenarios: PitScenarioSet,
        forecast_context_fingerprint: str,
        *,
        risk_configuration: PitRiskConfig | None = None,
        configuration: PitDynamicRiskConfig | None = None,
        baseline_provider: PitDynamicBaselineProvider | None = None,
    ) -> None:
        validate_digest(
            "forecast_context_fingerprint",
            forecast_context_fingerprint,
        )

        self.optimizer = optimizer
        self.snapshot = snapshot
        self.scenarios = scenarios

        self.risk_configuration = (
            PitRiskConfig() if risk_configuration is None else risk_configuration
        )

        self.configuration = PitDynamicRiskConfig() if configuration is None else configuration

        self.baseline_provider = (
            self.default_baseline if baseline_provider is None else baseline_provider
        )

        self.evaluation_context_fingerprint = degradation_fingerprint(
            {
                "version": PIT_DYNAMIC_RISK_VERSION,
                "snapshot": snapshot.fingerprint(),
                "forecast_context": (forecast_context_fingerprint),
                "optimization": (optimizer.configuration.payload()),
                "scenarios": scenarios.fingerprint(),
                "risk": self.risk_configuration.payload(),
                "configuration": self.configuration.payload(),
            }
        )

        self.evaluator = PitUncertaintyEvaluator(self.risk_configuration)

    def default_baseline(
        self,
        plan: PitStrategyPlan,
    ) -> PitUncertaintyBaseline | None:
        outcome = self.optimizer.evaluate_candidate(plan)

        if outcome.status != PitCandidateStatus.EVALUATED:
            return None

        if outcome.result is None:
            raise PitDynamicStateError("Evaluated candidate has no forecast.")

        return PitUncertaintyBaseline.from_race_time(outcome.result)

    def validate_plan(
        self,
        plan: PitStrategyPlan,
    ) -> None:
        if plan.race_state != self.snapshot.race_state or plan.inventory != self.snapshot.inventory:
            raise PitDynamicStateError("Risk candidate belongs to a stale snapshot.")

    def evaluate(
        self,
        plan: PitStrategyPlan,
    ) -> PitReplanningCandidate | None:
        self.validate_plan(plan)

        if self.snapshot.race_finished:
            return None

        if len(self.scenarios.scenarios) > self.configuration.maximum_scenario_evaluations:
            raise PitDynamicStateError("Risk evaluation budget exceeded.")

        baseline = self.baseline_provider(plan)

        if baseline is None:
            return None

        if baseline.strategy_fingerprint != plan.fingerprint():
            raise PitDynamicStateError("Risk baseline strategy identity mismatch.")

        expected_laps = tuple(
            range(
                self.snapshot.race_state.completed_laps + 1,
                self.snapshot.race_state.scheduled_laps + 1,
            )
        )

        actual_laps = tuple(lap.race_lap for lap in baseline.laps)

        if actual_laps != expected_laps:
            raise PitDynamicStateError("Risk baseline does not cover the remaining race.")

        result = self.evaluator.evaluate(
            baseline,
            self.scenarios,
        )

        return PitReplanningCandidate(
            plan=plan,
            score_seconds=result.risk.risk_score_seconds,
            forecast_fingerprint=result.fingerprint(),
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
            raise PitDynamicStateError("Risk adapter cannot be reused at a stale boundary.")

        if snapshot.race_finished:
            return None

        best: PitReplanningCandidate | None = None

        scenario_count = len(self.scenarios.scenarios)

        attempted_evaluations = 0

        for plan in self.optimizer.generator.generate(
            snapshot.race_state,
            snapshot.inventory,
        ):
            attempted_evaluations += scenario_count

            if attempted_evaluations > self.configuration.maximum_scenario_evaluations:
                raise PitDynamicStateError("Risk search budget exceeded.")

            candidate = self.evaluate(plan)

            if candidate is None:
                continue

            if best is None or self.ranking_key(candidate) < self.ranking_key(best):
                best = candidate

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
