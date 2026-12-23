"""Exhaustive optimization across shared discrete race environments."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from math import fsum, isclose

from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_candidates import (
    PitStrategyCandidateGenerator,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustnessError,
    PitRobustnessMatrix,
    PitRobustnessResult,
    PitRobustScenario,
    PitRobustStrategy,
    PitScenarioTime,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

PIT_INTEGRATED_SCENARIO_VERSION = "1.0.0"


class PitIntegratedScenarioError(PitRobustnessError):
    """Invalid integrated scenario optimization operation."""


class PitIntegratedScenarioBudgetError(PitIntegratedScenarioError):
    """Integrated scenario evaluation budget exceeded."""


class PitScenarioOutcomeStatus(str, Enum):
    """Outcome of evaluating a strategy in one environment."""

    EVALUATED = "evaluated"
    INFEASIBLE = "infeasible"
    MODEL_DOMAIN = "model_domain"


@dataclass(frozen=True, slots=True)
class PitScenarioOutcome:
    """One environment-specific evaluation with provenance."""

    scenario_id: str
    strategy_fingerprint: str
    status: PitScenarioOutcomeStatus
    remaining_time_seconds: float | None = None
    forecast_fingerprint: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        PitRobustScenario(
            self.scenario_id,
            1.0,
        )

        validate_digest(
            "strategy_fingerprint",
            self.strategy_fingerprint,
        )

        if not isinstance(
            self.status,
            PitScenarioOutcomeStatus,
        ):
            raise PitIntegratedScenarioError("Invalid scenario outcome status.")

        if self.status == PitScenarioOutcomeStatus.EVALUATED:
            if (
                self.remaining_time_seconds is None
                or self.forecast_fingerprint is None
                or self.reason is not None
            ):
                raise PitIntegratedScenarioError(
                    "Evaluated scenario requires time and forecast provenance."
                )

            validate_finite_number(
                "remaining_time_seconds",
                self.remaining_time_seconds,
                minimum=0.0,
            )

            validate_digest(
                "forecast_fingerprint",
                self.forecast_fingerprint,
            )

        else:
            if (
                self.remaining_time_seconds is not None
                or self.forecast_fingerprint is not None
                or not isinstance(self.reason, str)
                or not self.reason.strip()
            ):
                raise PitIntegratedScenarioError(
                    "Rejected scenario requires a reason and no forecast."
                )

    def payload(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "strategy_fingerprint": self.strategy_fingerprint,
            "status": self.status.value,
            "remaining_time_seconds": self.remaining_time_seconds,
            "forecast_fingerprint": self.forecast_fingerprint,
            "reason": self.reason,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitScenarioEnvironment:
    """Scenario probability and immutable environment identity."""

    scenario: PitRobustScenario
    environment_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(
            self.scenario,
            PitRobustScenario,
        ):
            raise PitIntegratedScenarioError("Invalid environment scenario.")

        validate_digest(
            "environment_fingerprint",
            self.environment_fingerprint,
        )

    def payload(self) -> dict[str, object]:
        return {
            "scenario": self.scenario.payload(),
            "environment_fingerprint": (self.environment_fingerprint),
        }


PitEnvironmentEvaluator = Callable[
    [PitStrategyPlan, PitScenarioEnvironment],
    PitScenarioOutcome,
]


@dataclass(frozen=True, slots=True)
class PitIntegratedCandidate:
    """All scenario outcomes for one generated strategy."""

    plan: PitStrategyPlan
    outcomes: tuple[PitScenarioOutcome, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.outcomes, tuple):
            raise PitIntegratedScenarioError("Candidate outcomes must be a tuple.")

        if not self.outcomes:
            raise PitIntegratedScenarioError("Candidate requires scenario outcomes.")

        identifiers = tuple(outcome.scenario_id for outcome in self.outcomes)

        if len(set(identifiers)) != len(identifiers):
            raise PitIntegratedScenarioError("Duplicate candidate scenario outcome.")

        for outcome in self.outcomes:
            if outcome.strategy_fingerprint != self.plan.fingerprint():
                raise PitIntegratedScenarioError("Scenario outcome strategy mismatch.")

    @property
    def robustly_feasible(self) -> bool:
        return all(
            outcome.status == PitScenarioOutcomeStatus.EVALUATED for outcome in self.outcomes
        )

    @property
    def has_infeasible_scenario(self) -> bool:
        return any(
            outcome.status == PitScenarioOutcomeStatus.INFEASIBLE for outcome in self.outcomes
        )

    @property
    def has_model_domain_failure(self) -> bool:
        return any(
            outcome.status == PitScenarioOutcomeStatus.MODEL_DOMAIN for outcome in self.outcomes
        )

    def as_robust_strategy(self) -> PitRobustStrategy:
        if not self.robustly_feasible:
            raise PitIntegratedScenarioError("Cannot score a partially evaluated strategy.")

        times: list[PitScenarioTime] = []

        for outcome in self.outcomes:
            if outcome.remaining_time_seconds is None:
                raise PitIntegratedScenarioError("Missing scenario time.")

            times.append(
                PitScenarioTime(
                    outcome.scenario_id,
                    outcome.remaining_time_seconds,
                )
            )

        return PitRobustStrategy(
            self.plan.fingerprint(),
            tuple(times),
        )

    def payload(self) -> dict[str, object]:
        return {
            "plan": self.plan.payload(),
            "outcomes": [
                outcome.payload()
                for outcome in sorted(
                    self.outcomes,
                    key=lambda item: item.scenario_id,
                )
            ],
            "robustly_feasible": self.robustly_feasible,
            "has_infeasible_scenario": self.has_infeasible_scenario,
            "has_model_domain_failure": (self.has_model_domain_failure),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def validate_environments(
    environments: tuple[PitScenarioEnvironment, ...],
) -> None:
    if not isinstance(environments, tuple) or not environments:
        raise PitIntegratedScenarioError("Environments must be a nonempty tuple.")

    if any(not isinstance(item, PitScenarioEnvironment) for item in environments):
        raise PitIntegratedScenarioError("Invalid scenario environment.")

    identifiers = {item.scenario.scenario_id for item in environments}

    if len(identifiers) != len(environments):
        raise PitIntegratedScenarioError("Duplicate scenario environment.")

    if not isclose(
        fsum(item.scenario.probability for item in environments),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-10,
    ):
        raise PitIntegratedScenarioError("Environment probabilities must sum to one.")


@dataclass(frozen=True, slots=True)
class PitIntegratedScenarioResult:
    """Complete candidate ledger and robust optimization results."""

    configuration: PitOptimizationConfig
    race_state: PitRaceState
    inventory: StrategyTyreInventory
    environments: tuple[PitScenarioEnvironment, ...]
    candidates: tuple[PitIntegratedCandidate, ...]
    maximum_scenario_evaluations: int

    def __post_init__(self) -> None:
        validate_environments(self.environments)

        validate_integer(
            "maximum_scenario_evaluations",
            self.maximum_scenario_evaluations,
            minimum=1,
        )

        if not isinstance(self.candidates, tuple):
            raise PitIntegratedScenarioError("Candidates must be a tuple.")

        if self.generated_candidates > self.configuration.maximum_candidates:
            raise PitIntegratedScenarioError("Candidate budget exceeded.")

        if self.scenario_evaluations > self.maximum_scenario_evaluations:
            raise PitIntegratedScenarioError("Scenario evaluation budget exceeded.")

        scenario_ids = {item.scenario.scenario_id for item in self.environments}

        strategy_ids: set[str] = set()

        for candidate in self.candidates:
            plan = candidate.plan

            if plan.race_state != self.race_state or plan.inventory != self.inventory:
                raise PitIntegratedScenarioError("Candidate race context mismatch.")

            if (
                plan.allow_remounting != self.configuration.allow_remounting
                or plan.maximum_remount_age_laps != self.configuration.maximum_remount_age_laps
            ):
                raise PitIntegratedScenarioError("Candidate remount policy mismatch.")

            identifier = plan.fingerprint()

            if identifier in strategy_ids:
                raise PitIntegratedScenarioError("Duplicate integrated candidate.")

            strategy_ids.add(identifier)

            if {item.scenario_id for item in candidate.outcomes} != scenario_ids:
                raise PitIntegratedScenarioError("Incomplete candidate scenario coverage.")

    @property
    def generated_candidates(self) -> int:
        return len(self.candidates)

    @property
    def scenario_evaluations(self) -> int:
        return sum(len(candidate.outcomes) for candidate in self.candidates)

    @property
    def robustly_feasible_candidates(self) -> int:
        return sum(candidate.robustly_feasible for candidate in self.candidates)

    @property
    def infeasible_candidates(self) -> int:
        return sum(candidate.has_infeasible_scenario for candidate in self.candidates)

    @property
    def model_domain_candidates(self) -> int:
        return sum(candidate.has_model_domain_failure for candidate in self.candidates)

    @property
    def rejected_candidates(self) -> int:
        return self.generated_candidates - self.robustly_feasible_candidates

    @property
    def matrix(self) -> PitRobustnessMatrix | None:
        strategies = tuple(
            candidate.as_robust_strategy()
            for candidate in self.candidates
            if candidate.robustly_feasible
        )

        if not strategies:
            return None

        return PitRobustnessMatrix(
            scenarios=tuple(item.scenario for item in self.environments),
            strategies=strategies,
        )

    @property
    def robustness(self) -> PitRobustnessResult | None:
        matrix = self.matrix

        if matrix is None:
            return None

        return PitRobustnessResult(matrix)

    def plan_for(
        self,
        strategy_fingerprint: str,
    ) -> PitStrategyPlan:
        for candidate in self.candidates:
            if candidate.plan.fingerprint() == strategy_fingerprint:
                return candidate.plan

        raise PitIntegratedScenarioError("Unknown candidate strategy.")

    @property
    def expected_best_plan(self) -> PitStrategyPlan | None:
        robustness = self.robustness

        if robustness is None:
            return None

        return self.plan_for(robustness.expected_best.strategy_fingerprint)

    @property
    def minimax_best_plan(self) -> PitStrategyPlan | None:
        robustness = self.robustness

        if robustness is None:
            return None

        return self.plan_for(robustness.minimax_best.strategy_fingerprint)

    @property
    def minimax_regret_best_plan(self) -> PitStrategyPlan | None:
        robustness = self.robustness

        if robustness is None:
            return None

        return self.plan_for(robustness.minimax_regret_best.strategy_fingerprint)

    @property
    def all_candidates_have_known_domain(self) -> bool:
        return self.model_domain_candidates == 0

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        robustness = self.robustness

        return {
            "version": PIT_INTEGRATED_SCENARIO_VERSION,
            "configuration": self.configuration.payload(),
            "race_state": self.race_state.payload(),
            "inventory": self.inventory.payload(),
            "environments": [
                item.payload()
                for item in sorted(
                    self.environments,
                    key=lambda item: item.scenario.scenario_id,
                )
            ],
            "candidates": [
                candidate.payload()
                for candidate in sorted(
                    self.candidates,
                    key=lambda item: item.plan.fingerprint(),
                )
            ],
            "maximum_scenario_evaluations": (self.maximum_scenario_evaluations),
            "generated_candidates": self.generated_candidates,
            "scenario_evaluations": self.scenario_evaluations,
            "robustly_feasible_candidates": (self.robustly_feasible_candidates),
            "rejected_candidates": self.rejected_candidates,
            "infeasible_candidates": self.infeasible_candidates,
            "model_domain_candidates": self.model_domain_candidates,
            "failure_categories_may_overlap": True,
            "robustness": (robustness.payload() if robustness is not None else None),
            "all_candidates_have_known_domain": (self.all_candidates_have_known_domain),
            "probabilities_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitIntegratedScenarioOptimizer:
    """Evaluate every generated plan in every shared environment."""

    def __init__(
        self,
        configuration: PitOptimizationConfig,
        evaluator: PitEnvironmentEvaluator,
        *,
        maximum_scenario_evaluations: int = 100_000,
    ) -> None:
        validate_integer(
            "maximum_scenario_evaluations",
            maximum_scenario_evaluations,
            minimum=1,
        )

        if not callable(evaluator):
            raise PitIntegratedScenarioError("Environment evaluator must be callable.")

        self.configuration = configuration
        self.generator = PitStrategyCandidateGenerator(configuration)
        self.evaluator = evaluator
        self.maximum_scenario_evaluations = maximum_scenario_evaluations

    def optimize(
        self,
        race_state: PitRaceState,
        inventory: StrategyTyreInventory,
        environments: tuple[PitScenarioEnvironment, ...],
    ) -> PitIntegratedScenarioResult:
        validate_environments(environments)

        ordered_environments = tuple(
            sorted(
                environments,
                key=lambda item: item.scenario.scenario_id,
            )
        )

        candidates: list[PitIntegratedCandidate] = []
        evaluations = 0

        for plan in self.generator.generate(
            race_state,
            inventory,
        ):
            if evaluations + len(ordered_environments) > self.maximum_scenario_evaluations:
                raise PitIntegratedScenarioBudgetError(
                    "Integrated scenario evaluation budget exceeded."
                )

            outcomes: list[PitScenarioOutcome] = []

            for environment in ordered_environments:
                outcome = self.evaluator(
                    plan,
                    environment,
                )

                if not isinstance(
                    outcome,
                    PitScenarioOutcome,
                ):
                    raise PitIntegratedScenarioError("Evaluator returned an invalid outcome.")

                if outcome.scenario_id != environment.scenario.scenario_id:
                    raise PitIntegratedScenarioError("Evaluator returned the wrong scenario.")

                if outcome.strategy_fingerprint != plan.fingerprint():
                    raise PitIntegratedScenarioError("Evaluator returned the wrong strategy.")

                outcomes.append(outcome)
                evaluations += 1

            candidates.append(
                PitIntegratedCandidate(
                    plan,
                    tuple(outcomes),
                )
            )

        return PitIntegratedScenarioResult(
            configuration=self.configuration,
            race_state=race_state,
            inventory=inventory,
            environments=ordered_environments,
            candidates=tuple(candidates),
            maximum_scenario_evaluations=(self.maximum_scenario_evaluations),
        )
