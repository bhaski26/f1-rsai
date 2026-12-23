"""Feasibility-aware exhaustive pit strategy optimization."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_offset_reference import PitOffsetDomainError
from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
    PitOptimizationConfig,
    PitOptimizationError,
)
from f1_rsai.modeling.pit_race_time import (
    PitRaceTimeEvaluator,
    PitRaceTimeResult,
)
from f1_rsai.modeling.pit_strategy_candidates import (
    PitStrategyCandidateGenerator,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    StrategyTyreInventory,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyDomainError,
)


def strategy_ranking_key(
    result: PitRaceTimeResult,
) -> tuple[float, int, str]:
    """Stable ordering with fewer stops preferred for exact ties."""

    return (
        result.remaining_race_time_seconds,
        result.future_pit_stops,
        result.plan.fingerprint(),
    )


@dataclass(frozen=True, slots=True)
class PitCandidateOutcome:
    """Evaluation status of an individual candidate."""

    plan: PitStrategyPlan
    status: PitCandidateStatus
    result: PitRaceTimeResult | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, PitCandidateStatus):
            raise PitOptimizationError("Invalid candidate status.")

        if self.status is PitCandidateStatus.EVALUATED:
            if self.result is None:
                raise PitOptimizationError("Evaluated candidate requires a result.")

            if self.result.plan != self.plan:
                raise PitOptimizationError("Candidate result plan mismatch.")

            if self.reason is not None:
                raise PitOptimizationError("Successful candidate cannot have a rejection reason.")
        else:
            if self.result is not None:
                raise PitOptimizationError("Rejected candidate cannot have a race-time result.")

            if not isinstance(self.reason, str):
                raise PitOptimizationError("Rejected candidate requires a reason.")

            if not self.reason.strip():
                raise PitOptimizationError("Empty candidate rejection reason.")

    def payload(self) -> dict[str, object]:
        return {
            "plan_fingerprint": self.plan.fingerprint(),
            "status": self.status.value,
            "result_fingerprint": (None if self.result is None else self.result.fingerprint()),
            "reason": self.reason,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitOptimizationResult:
    """Complete search accounting and ranked evaluated strategies."""

    configuration: PitOptimizationConfig
    race_state: PitRaceState
    inventory: StrategyTyreInventory

    generated_candidates: int
    evaluated_candidates: int
    infeasible_candidates: int
    model_domain_candidates: int

    ranked_results: tuple[PitRaceTimeResult, ...]

    def __post_init__(self) -> None:
        for name, value in (
            ("generated_candidates", self.generated_candidates),
            ("evaluated_candidates", self.evaluated_candidates),
            ("infeasible_candidates", self.infeasible_candidates),
            ("model_domain_candidates", self.model_domain_candidates),
        ):
            validate_integer(name, value, minimum=0)

        if self.generated_candidates != (
            self.evaluated_candidates + self.infeasible_candidates + self.model_domain_candidates
        ):
            raise PitOptimizationError("Candidate accounting mismatch.")

        if self.generated_candidates > self.configuration.maximum_candidates:
            raise PitOptimizationError("Candidate budget exceeded.")

        expected_count = min(
            self.evaluated_candidates,
            self.configuration.top_k,
        )

        if len(self.ranked_results) != expected_count:
            raise PitOptimizationError("Incorrect retained ranking size.")

        if self.ranked_results != tuple(
            sorted(
                self.ranked_results,
                key=strategy_ranking_key,
            )
        ):
            raise PitOptimizationError("Strategy ranking is not ordered.")

        fingerprints: set[str] = set()

        for result in self.ranked_results:
            if result.plan.race_state != self.race_state:
                raise PitOptimizationError("Ranked strategy race-state mismatch.")

            if result.plan.inventory != self.inventory:
                raise PitOptimizationError("Ranked strategy inventory mismatch.")

            fingerprint = result.plan.fingerprint()

            if fingerprint in fingerprints:
                raise PitOptimizationError("Duplicate ranked strategy.")

            fingerprints.add(fingerprint)

    @property
    def best_strategy(self) -> PitRaceTimeResult | None:
        if not self.ranked_results:
            return None

        return self.ranked_results[0]

    @property
    def search_complete(self) -> bool:
        return True

    @property
    def all_feasible_candidates_scored(self) -> bool:
        return self.model_domain_candidates == 0

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "race_state": self.race_state.payload(),
            "inventory": self.inventory.payload(),
            "generated_candidates": self.generated_candidates,
            "evaluated_candidates": self.evaluated_candidates,
            "infeasible_candidates": self.infeasible_candidates,
            "model_domain_candidates": self.model_domain_candidates,
            "ranked_result_fingerprints": [result.fingerprint() for result in self.ranked_results],
            "search_complete": self.search_complete,
            "all_feasible_candidates_scored": (self.all_feasible_candidates_scored),
            "global_physical_optimum_established": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitStrategyOptimizer:
    """Rank feasible candidates by predicted remaining race time."""

    def __init__(
        self,
        evaluator: PitRaceTimeEvaluator,
        configuration: PitOptimizationConfig | None = None,
    ) -> None:
        self.evaluator = evaluator

        self.configuration = configuration if configuration is not None else PitOptimizationConfig()

        self.generator = PitStrategyCandidateGenerator(self.configuration)

    def evaluate_candidate(
        self,
        plan: PitStrategyPlan,
    ) -> PitCandidateOutcome:
        feasibility = self.evaluator.feasibility.evaluate(plan)

        if not feasibility.feasible:
            return PitCandidateOutcome(
                plan=plan,
                status=PitCandidateStatus.INFEASIBLE,
                reason="Strategy constraints violated.",
            )

        try:
            result = self.evaluator.evaluate(plan)

        except (TyreHierarchyDomainError, PitOffsetDomainError) as error:
            return PitCandidateOutcome(
                plan=plan,
                status=PitCandidateStatus.MODEL_DOMAIN,
                reason=str(error),
            )

        return PitCandidateOutcome(
            plan=plan,
            status=PitCandidateStatus.EVALUATED,
            result=result,
        )

    def optimize(
        self,
        race_state: PitRaceState,
        inventory: StrategyTyreInventory,
    ) -> PitOptimizationResult:
        generated = 0
        evaluated = 0
        infeasible = 0
        model_domain = 0

        ranked: list[PitRaceTimeResult] = []

        for plan in self.generator.generate(
            race_state,
            inventory,
        ):
            generated += 1

            outcome = self.evaluate_candidate(plan)

            if outcome.status is PitCandidateStatus.INFEASIBLE:
                infeasible += 1
                continue

            if outcome.status is PitCandidateStatus.MODEL_DOMAIN:
                model_domain += 1
                continue

            if outcome.result is None:
                raise PitOptimizationError("Missing successful candidate result.")

            evaluated += 1

            ranked.append(outcome.result)
            ranked.sort(key=strategy_ranking_key)

            if len(ranked) > self.configuration.top_k:
                ranked.pop()

        return PitOptimizationResult(
            configuration=self.configuration,
            race_state=race_state,
            inventory=inventory,
            generated_candidates=generated,
            evaluated_candidates=evaluated,
            infeasible_candidates=infeasible,
            model_domain_candidates=model_domain,
            ranked_results=tuple(ranked),
        )
