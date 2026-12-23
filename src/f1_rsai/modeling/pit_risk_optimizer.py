"""Exhaustive probability-weighted pit strategy optimization."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_strategy_optimizer import PitStrategyOptimizer
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_integration import (
    PitUncertaintyEvaluator,
    PitUncertaintyResult,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import PitScenarioSet
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


class PitRiskOptimizationError(PitUncertaintyError):
    """Invalid risk-adjusted optimization operation."""


class PitRiskOptimizationBudgetError(PitRiskOptimizationError):
    """Risk evaluation exceeded its configured computational budget."""


@dataclass(frozen=True, slots=True)
class PitRiskSearchConfig:
    """Computational limits for exhaustive scenario evaluation."""

    maximum_scenario_evaluations: int = 1_000_000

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

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitRiskCandidate:
    """A feasible strategy evaluated under every shared scenario."""

    plan: PitStrategyPlan
    uncertainty: PitUncertaintyResult

    def __post_init__(self) -> None:
        if not isinstance(self.plan, PitStrategyPlan):
            raise PitRiskOptimizationError("Invalid candidate strategy plan.")

        if not isinstance(
            self.uncertainty,
            PitUncertaintyResult,
        ):
            raise PitRiskOptimizationError("Invalid candidate uncertainty result.")

        if self.plan.fingerprint() != self.uncertainty.baseline.strategy_fingerprint:
            raise PitRiskOptimizationError("Candidate strategy fingerprint mismatch.")

        expected_laps = tuple(
            range(
                self.plan.race_state.completed_laps + 1,
                self.plan.race_state.scheduled_laps + 1,
            )
        )

        actual_laps = tuple(lap.race_lap for lap in self.uncertainty.baseline.laps)

        if actual_laps != expected_laps:
            raise PitRiskOptimizationError("Candidate forecast horizon mismatch.")

    @property
    def nominal_time_seconds(self) -> float:
        return self.uncertainty.baseline.nominal_time_seconds

    @property
    def expected_time_seconds(self) -> float:
        return self.uncertainty.risk.expected_time_seconds

    @property
    def risk_score_seconds(self) -> float:
        return self.uncertainty.risk.risk_score_seconds

    @property
    def standard_deviation_seconds(self) -> float:
        return self.uncertainty.risk.standard_deviation_seconds

    @property
    def conditional_value_at_risk_seconds(self) -> float:
        return self.uncertainty.risk.conditional_value_at_risk_seconds

    @property
    def worst_case_seconds(self) -> float:
        return self.uncertainty.time_distribution.worst_case_seconds

    @property
    def best_case_seconds(self) -> float:
        return self.uncertainty.time_distribution.best_case_seconds

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "plan": self.plan.payload(),
            "plan_fingerprint": self.plan.fingerprint(),
            "uncertainty_fingerprint": (self.uncertainty.fingerprint()),
            "nominal_time_seconds": self.nominal_time_seconds,
            "expected_time_seconds": self.expected_time_seconds,
            "risk_score_seconds": self.risk_score_seconds,
            "standard_deviation_seconds": (self.standard_deviation_seconds),
            "conditional_value_at_risk_seconds": (self.conditional_value_at_risk_seconds),
            "worst_case_seconds": self.worst_case_seconds,
            "best_case_seconds": self.best_case_seconds,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def risk_ranking_key(
    candidate: PitRiskCandidate,
) -> tuple[float, float, int, str]:
    """Rank by risk, expected time, stop count and stable identity."""

    return (
        candidate.risk_score_seconds,
        candidate.expected_time_seconds,
        candidate.plan.future_pit_stops,
        candidate.plan.fingerprint(),
    )


def nominal_ranking_key(
    candidate: PitRiskCandidate,
) -> tuple[float, int, str]:
    return (
        candidate.nominal_time_seconds,
        candidate.plan.future_pit_stops,
        candidate.plan.fingerprint(),
    )


def expected_ranking_key(
    candidate: PitRiskCandidate,
) -> tuple[float, int, str]:
    return (
        candidate.expected_time_seconds,
        candidate.plan.future_pit_stops,
        candidate.plan.fingerprint(),
    )


@dataclass(frozen=True, slots=True)
class PitRiskOptimizationResult:
    """Validated exhaustive risk-adjusted search results."""

    configuration: PitOptimizationConfig
    risk_configuration: PitRiskConfig
    search_configuration: PitRiskSearchConfig
    race_state: PitRaceState
    inventory: StrategyTyreInventory
    scenario_set: PitScenarioSet
    generated_candidates: int
    evaluated_candidates: int
    infeasible_candidates: int
    model_domain_candidates: int
    scenario_evaluations: int
    ranked_results: tuple[PitRiskCandidate, ...]
    nominal_best: PitRiskCandidate | None
    expected_best: PitRiskCandidate | None

    def __post_init__(self) -> None:
        for name, value in (
            ("generated_candidates", self.generated_candidates),
            ("evaluated_candidates", self.evaluated_candidates),
            ("infeasible_candidates", self.infeasible_candidates),
            (
                "model_domain_candidates",
                self.model_domain_candidates,
            ),
            ("scenario_evaluations", self.scenario_evaluations),
        ):
            validate_integer(name, value, minimum=0)

        if self.generated_candidates != (
            self.evaluated_candidates + self.infeasible_candidates + self.model_domain_candidates
        ):
            raise PitRiskOptimizationError("Candidate accounting mismatch.")

        if self.generated_candidates > self.configuration.maximum_candidates:
            raise PitRiskOptimizationError("Candidate generation budget exceeded.")

        expected_evaluations = self.evaluated_candidates * len(self.scenario_set.scenarios)

        if self.scenario_evaluations != expected_evaluations:
            raise PitRiskOptimizationError("Scenario evaluation accounting mismatch.")

        if self.scenario_evaluations > self.search_configuration.maximum_scenario_evaluations:
            raise PitRiskOptimizationError("Scenario evaluation budget exceeded.")

        if not isinstance(self.ranked_results, tuple):
            raise PitRiskOptimizationError("Ranked results must be a tuple.")

        expected_retained = min(
            self.evaluated_candidates,
            self.configuration.top_k,
        )

        if len(self.ranked_results) != expected_retained:
            raise PitRiskOptimizationError("Incorrect retained candidate count.")

        identifiers: set[str] = set()

        for candidate in self.ranked_results:
            self._validate_candidate(candidate)

            identifier = candidate.plan.fingerprint()

            if identifier in identifiers:
                raise PitRiskOptimizationError("Duplicate ranked strategy.")

            identifiers.add(identifier)

        if self.ranked_results != tuple(
            sorted(
                self.ranked_results,
                key=risk_ranking_key,
            )
        ):
            raise PitRiskOptimizationError("Incorrect risk ranking.")

        if self.evaluated_candidates == 0:
            if self.nominal_best is not None or self.expected_best is not None:
                raise PitRiskOptimizationError("Empty search cannot contain winners.")

            return

        if self.nominal_best is None or self.expected_best is None:
            raise PitRiskOptimizationError("Missing optimization reference winners.")

        self._validate_candidate(self.nominal_best)
        self._validate_candidate(self.expected_best)

        for candidate in (
            *self.ranked_results,
            self.nominal_best,
            self.expected_best,
        ):
            if nominal_ranking_key(self.nominal_best) > nominal_ranking_key(candidate):
                raise PitRiskOptimizationError("Incorrect nominal winner.")

            if expected_ranking_key(self.expected_best) > expected_ranking_key(candidate):
                raise PitRiskOptimizationError("Incorrect expected-time winner.")

            best = self.best_strategy

            if best is not None and risk_ranking_key(best) > risk_ranking_key(candidate):
                raise PitRiskOptimizationError("Incorrect risk-adjusted winner.")

    def _validate_candidate(
        self,
        candidate: PitRiskCandidate,
    ) -> None:
        if not isinstance(candidate, PitRiskCandidate):
            raise PitRiskOptimizationError("Invalid retained candidate.")

        if candidate.plan.race_state != self.race_state:
            raise PitRiskOptimizationError("Candidate race state mismatch.")

        if candidate.plan.inventory != self.inventory:
            raise PitRiskOptimizationError("Candidate inventory mismatch.")

        if candidate.plan.allow_remounting != self.configuration.allow_remounting:
            raise PitRiskOptimizationError("Candidate remounting policy mismatch.")

        if candidate.plan.maximum_remount_age_laps != self.configuration.maximum_remount_age_laps:
            raise PitRiskOptimizationError("Candidate remount age policy mismatch.")

        if candidate.uncertainty.scenario_set.fingerprint() != self.scenario_set.fingerprint():
            raise PitRiskOptimizationError("Candidate scenario set mismatch.")

        if candidate.uncertainty.configuration != self.risk_configuration:
            raise PitRiskOptimizationError("Candidate risk configuration mismatch.")

    @property
    def best_strategy(self) -> PitRiskCandidate | None:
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
    def risk_changes_nominal_preference(self) -> bool:
        best = self.best_strategy

        return (
            best is not None
            and self.nominal_best is not None
            and best.plan.fingerprint() != self.nominal_best.plan.fingerprint()
        )

    @property
    def risk_changes_expected_preference(self) -> bool:
        best = self.best_strategy

        return (
            best is not None
            and self.expected_best is not None
            and best.plan.fingerprint() != self.expected_best.plan.fingerprint()
        )

    @property
    def expected_time_premium_seconds(self) -> float | None:
        best = self.best_strategy

        if best is None or self.expected_best is None:
            return None

        return best.expected_time_seconds - self.expected_best.expected_time_seconds

    @property
    def risk_improvement_seconds(self) -> float | None:
        best = self.best_strategy

        if best is None or self.expected_best is None:
            return None

        return self.expected_best.risk_score_seconds - best.risk_score_seconds

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "configuration": self.configuration.payload(),
            "risk_configuration": (self.risk_configuration.payload()),
            "search_configuration": (self.search_configuration.payload()),
            "race_state": self.race_state.payload(),
            "inventory": self.inventory.payload(),
            "scenario_set_fingerprint": (self.scenario_set.fingerprint()),
            "generated_candidates": self.generated_candidates,
            "evaluated_candidates": self.evaluated_candidates,
            "infeasible_candidates": self.infeasible_candidates,
            "model_domain_candidates": (self.model_domain_candidates),
            "scenario_evaluations": self.scenario_evaluations,
            "ranked_results": [candidate.payload() for candidate in self.ranked_results],
            "nominal_best": (
                self.nominal_best.payload() if self.nominal_best is not None else None
            ),
            "expected_best": (
                self.expected_best.payload() if self.expected_best is not None else None
            ),
            "search_complete": self.search_complete,
            "all_feasible_candidates_scored": (self.all_feasible_candidates_scored),
            "risk_changes_nominal_preference": (self.risk_changes_nominal_preference),
            "risk_changes_expected_preference": (self.risk_changes_expected_preference),
            "expected_time_premium_seconds": (self.expected_time_premium_seconds),
            "risk_improvement_seconds": (self.risk_improvement_seconds),
            "probabilities_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitRiskOptimizer:
    """Score every feasible candidate before retaining the top results."""

    def __init__(
        self,
        optimizer: PitStrategyOptimizer,
        risk_configuration: PitRiskConfig | None = None,
        search_configuration: PitRiskSearchConfig | None = None,
    ) -> None:
        if not isinstance(optimizer, PitStrategyOptimizer):
            raise PitRiskOptimizationError("Invalid underlying strategy optimizer.")

        self.optimizer = optimizer

        self.risk_configuration = (
            risk_configuration if risk_configuration is not None else PitRiskConfig()
        )

        self.search_configuration = (
            search_configuration if search_configuration is not None else PitRiskSearchConfig()
        )

        self.evaluator = PitUncertaintyEvaluator(self.risk_configuration)

    def optimize(
        self,
        race_state: PitRaceState,
        inventory: StrategyTyreInventory,
        scenario_set: PitScenarioSet,
    ) -> PitRiskOptimizationResult:
        if not isinstance(scenario_set, PitScenarioSet):
            raise PitRiskOptimizationError("Invalid shared scenario set.")

        generated = 0
        evaluated = 0
        infeasible = 0
        model_domain = 0
        scenario_evaluations = 0

        ranked: list[PitRiskCandidate] = []

        nominal_best: PitRiskCandidate | None = None
        expected_best: PitRiskCandidate | None = None

        scenario_count = len(scenario_set.scenarios)

        configuration = self.optimizer.configuration

        for plan in self.optimizer.generator.generate(
            race_state,
            inventory,
        ):
            generated += 1

            outcome = self.optimizer.evaluate_candidate(plan)

            if outcome.status == PitCandidateStatus.INFEASIBLE:
                infeasible += 1
                continue

            if outcome.status == PitCandidateStatus.MODEL_DOMAIN:
                model_domain += 1
                continue

            if outcome.status != PitCandidateStatus.EVALUATED or outcome.result is None:
                raise PitRiskOptimizationError("Unexpected candidate evaluation outcome.")

            if (
                scenario_evaluations + scenario_count
                > self.search_configuration.maximum_scenario_evaluations
            ):
                raise PitRiskOptimizationBudgetError("Risk scenario evaluation budget exceeded.")

            baseline = PitUncertaintyBaseline.from_race_time(outcome.result)

            uncertainty = self.evaluator.evaluate(
                baseline,
                scenario_set,
            )

            candidate = PitRiskCandidate(
                plan=plan,
                uncertainty=uncertainty,
            )

            evaluated += 1
            scenario_evaluations += scenario_count

            if nominal_best is None or nominal_ranking_key(candidate) < nominal_ranking_key(
                nominal_best
            ):
                nominal_best = candidate

            if expected_best is None or expected_ranking_key(candidate) < expected_ranking_key(
                expected_best
            ):
                expected_best = candidate

            ranked.append(candidate)
            ranked.sort(key=risk_ranking_key)

            if len(ranked) > configuration.top_k:
                ranked.pop()

        return PitRiskOptimizationResult(
            configuration=configuration,
            risk_configuration=self.risk_configuration,
            search_configuration=self.search_configuration,
            race_state=race_state,
            inventory=inventory,
            scenario_set=scenario_set,
            generated_candidates=generated,
            evaluated_candidates=evaluated,
            infeasible_candidates=infeasible,
            model_domain_candidates=model_domain,
            scenario_evaluations=scenario_evaluations,
            ranked_results=tuple(ranked),
            nominal_best=nominal_best,
            expected_best=expected_best,
        )
