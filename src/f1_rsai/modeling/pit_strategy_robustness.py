"""Scenario-aligned robustness and regret analysis for pit strategies."""

from dataclasses import dataclass
from math import fsum, isclose

from f1_rsai.modeling.pit_strategy_contract import validate_identifier
from f1_rsai.modeling.pit_uncertainty_contract import PitUncertaintyError
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)

PIT_ROBUSTNESS_VERSION = "1.0.0"


class PitRobustnessError(PitUncertaintyError):
    """Invalid robustness analysis operation."""


@dataclass(frozen=True, slots=True)
class PitRobustScenario:
    """One shared scenario and its probability."""

    scenario_id: str
    probability: float

    def __post_init__(self) -> None:
        validate_identifier("scenario_id", self.scenario_id)
        validate_finite_number(
            "probability",
            self.probability,
            minimum=0.0,
            maximum=1.0,
        )

        if self.probability == 0.0:
            raise PitRobustnessError("Scenario probability must be positive.")

    def payload(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "probability": self.probability,
        }


@dataclass(frozen=True, slots=True)
class PitScenarioTime:
    """Remaining race time for one strategy under one scenario."""

    scenario_id: str
    remaining_time_seconds: float

    def __post_init__(self) -> None:
        validate_identifier("scenario_id", self.scenario_id)
        validate_finite_number(
            "remaining_time_seconds",
            self.remaining_time_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "remaining_time_seconds": self.remaining_time_seconds,
        }


@dataclass(frozen=True, slots=True)
class PitRobustStrategy:
    """A strategy evaluated under a common set of scenarios."""

    strategy_fingerprint: str
    scenario_times: tuple[PitScenarioTime, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "strategy_fingerprint",
            self.strategy_fingerprint,
        )

        if not isinstance(self.scenario_times, tuple):
            raise PitRobustnessError("Scenario times must be a tuple.")

        if not self.scenario_times:
            raise PitRobustnessError("Strategy requires at least one scenario.")

        if any(not isinstance(item, PitScenarioTime) for item in self.scenario_times):
            raise PitRobustnessError("Invalid scenario time.")

        identifiers = tuple(item.scenario_id for item in self.scenario_times)

        if len(set(identifiers)) != len(identifiers):
            raise PitRobustnessError("Duplicate strategy scenario.")

    def time_for(self, scenario_id: str) -> float:
        for item in self.scenario_times:
            if item.scenario_id == scenario_id:
                return item.remaining_time_seconds

        raise PitRobustnessError(f"Unknown scenario: {scenario_id}")

    def payload(self) -> dict[str, object]:
        return {
            "strategy_fingerprint": self.strategy_fingerprint,
            "scenario_times": [
                item.payload()
                for item in sorted(
                    self.scenario_times,
                    key=lambda item: item.scenario_id,
                )
            ],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitRobustnessMatrix:
    """Complete strategy-by-scenario performance matrix."""

    scenarios: tuple[PitRobustScenario, ...]
    strategies: tuple[PitRobustStrategy, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.scenarios, tuple):
            raise PitRobustnessError("Scenarios must be a tuple.")

        if not isinstance(self.strategies, tuple):
            raise PitRobustnessError("Strategies must be a tuple.")

        if not self.scenarios or not self.strategies:
            raise PitRobustnessError("Robustness matrix cannot be empty.")

        if any(not isinstance(item, PitRobustScenario) for item in self.scenarios):
            raise PitRobustnessError("Invalid matrix scenario.")

        if any(not isinstance(item, PitRobustStrategy) for item in self.strategies):
            raise PitRobustnessError("Invalid matrix strategy.")

        scenario_ids = {item.scenario_id for item in self.scenarios}

        if len(scenario_ids) != len(self.scenarios):
            raise PitRobustnessError("Duplicate matrix scenario.")

        if not isclose(
            fsum(item.probability for item in self.scenarios),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-10,
        ):
            raise PitRobustnessError("Scenario probabilities must sum to one.")

        strategy_ids = {item.strategy_fingerprint for item in self.strategies}

        if len(strategy_ids) != len(self.strategies):
            raise PitRobustnessError("Duplicate matrix strategy.")

        for strategy in self.strategies:
            actual = {item.scenario_id for item in strategy.scenario_times}

            if actual != scenario_ids:
                raise PitRobustnessError("Strategy scenario coverage mismatch.")

    def best_time_for(self, scenario_id: str) -> float:
        return min(strategy.time_for(scenario_id) for strategy in self.strategies)

    def strategy_for(
        self,
        strategy_fingerprint: str,
    ) -> PitRobustStrategy:
        for strategy in self.strategies:
            if strategy.strategy_fingerprint == strategy_fingerprint:
                return strategy

        raise PitRobustnessError("Unknown strategy fingerprint.")

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_ROBUSTNESS_VERSION,
            "scenarios": [
                item.payload()
                for item in sorted(
                    self.scenarios,
                    key=lambda item: item.scenario_id,
                )
            ],
            "strategies": [
                item.payload()
                for item in sorted(
                    self.strategies,
                    key=lambda item: item.strategy_fingerprint,
                )
            ],
            "probabilities_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitScenarioRegret:
    """Opportunity loss relative to the best strategy in a scenario."""

    scenario_id: str
    probability: float
    strategy_time_seconds: float
    optimal_time_seconds: float

    def __post_init__(self) -> None:
        PitRobustScenario(
            self.scenario_id,
            self.probability,
        )

        validate_finite_number(
            "strategy_time_seconds",
            self.strategy_time_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "optimal_time_seconds",
            self.optimal_time_seconds,
            minimum=0.0,
        )

        if self.strategy_time_seconds < self.optimal_time_seconds:
            raise PitRobustnessError("Scenario regret cannot be negative.")

    @property
    def regret_seconds(self) -> float:
        return self.strategy_time_seconds - self.optimal_time_seconds

    def payload(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "probability": self.probability,
            "strategy_time_seconds": self.strategy_time_seconds,
            "optimal_time_seconds": self.optimal_time_seconds,
            "regret_seconds": self.regret_seconds,
        }


@dataclass(frozen=True, slots=True)
class PitRobustnessAssessment:
    """Derived robustness statistics for one strategy."""

    matrix: PitRobustnessMatrix
    strategy_fingerprint: str
    optimality_tolerance_seconds: float = 0.1

    def __post_init__(self) -> None:
        validate_digest(
            "strategy_fingerprint",
            self.strategy_fingerprint,
        )

        validate_finite_number(
            "optimality_tolerance_seconds",
            self.optimality_tolerance_seconds,
            minimum=0.0,
        )

        _ = self.matrix.strategy_for(self.strategy_fingerprint)

    @property
    def strategy(self) -> PitRobustStrategy:
        return self.matrix.strategy_for(self.strategy_fingerprint)

    @property
    def regrets(self) -> tuple[PitScenarioRegret, ...]:
        return tuple(
            PitScenarioRegret(
                scenario_id=scenario.scenario_id,
                probability=scenario.probability,
                strategy_time_seconds=self.strategy.time_for(scenario.scenario_id),
                optimal_time_seconds=self.matrix.best_time_for(scenario.scenario_id),
            )
            for scenario in sorted(
                self.matrix.scenarios,
                key=lambda item: item.scenario_id,
            )
        )

    @property
    def expected_time_seconds(self) -> float:
        return fsum(
            item.probability * self.strategy.time_for(item.scenario_id)
            for item in self.matrix.scenarios
        )

    @property
    def expected_regret_seconds(self) -> float:
        return fsum(item.probability * item.regret_seconds for item in self.regrets)

    @property
    def maximum_regret_seconds(self) -> float:
        return max(item.regret_seconds for item in self.regrets)

    @property
    def best_case_seconds(self) -> float:
        return min(item.remaining_time_seconds for item in self.strategy.scenario_times)

    @property
    def worst_case_seconds(self) -> float:
        return max(item.remaining_time_seconds for item in self.strategy.scenario_times)

    @property
    def performance_range_seconds(self) -> float:
        return self.worst_case_seconds - self.best_case_seconds

    @property
    def competitive_probability(self) -> float:
        return min(
            1.0,
            fsum(
                item.probability
                for item in self.regrets
                if item.regret_seconds <= self.optimality_tolerance_seconds + 1e-12
            ),
        )

    @property
    def optimal_probability(self) -> float:
        return min(
            1.0,
            fsum(item.probability for item in self.regrets if item.regret_seconds == 0.0),
        )

    @property
    def dominated(self) -> bool:
        for alternative in self.matrix.strategies:
            if alternative.strategy_fingerprint == self.strategy_fingerprint:
                continue

            differences = tuple(
                alternative.time_for(scenario.scenario_id)
                - self.strategy.time_for(scenario.scenario_id)
                for scenario in self.matrix.scenarios
            )

            if all(value <= 0.0 for value in differences) and any(
                value < 0.0 for value in differences
            ):
                return True

        return False

    def payload(self) -> dict[str, object]:
        return {
            "matrix_fingerprint": self.matrix.fingerprint(),
            "strategy_fingerprint": self.strategy_fingerprint,
            "optimality_tolerance_seconds": (self.optimality_tolerance_seconds),
            "expected_time_seconds": self.expected_time_seconds,
            "expected_regret_seconds": self.expected_regret_seconds,
            "maximum_regret_seconds": self.maximum_regret_seconds,
            "best_case_seconds": self.best_case_seconds,
            "worst_case_seconds": self.worst_case_seconds,
            "performance_range_seconds": self.performance_range_seconds,
            "competitive_probability": self.competitive_probability,
            "optimal_probability": self.optimal_probability,
            "dominated": self.dominated,
            "regrets": [item.payload() for item in self.regrets],
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitRobustnessResult:
    """Compare expected performance, minimax and minimax regret."""

    matrix: PitRobustnessMatrix
    optimality_tolerance_seconds: float = 0.1

    def __post_init__(self) -> None:
        validate_finite_number(
            "optimality_tolerance_seconds",
            self.optimality_tolerance_seconds,
            minimum=0.0,
        )

    @property
    def assessments(self) -> tuple[PitRobustnessAssessment, ...]:
        return tuple(
            PitRobustnessAssessment(
                self.matrix,
                strategy.strategy_fingerprint,
                self.optimality_tolerance_seconds,
            )
            for strategy in sorted(
                self.matrix.strategies,
                key=lambda item: item.strategy_fingerprint,
            )
        )

    @property
    def expected_best(self) -> PitRobustnessAssessment:
        return min(
            self.assessments,
            key=lambda item: (
                item.expected_time_seconds,
                item.strategy_fingerprint,
            ),
        )

    @property
    def minimax_best(self) -> PitRobustnessAssessment:
        return min(
            self.assessments,
            key=lambda item: (
                item.worst_case_seconds,
                item.expected_time_seconds,
                item.strategy_fingerprint,
            ),
        )

    @property
    def minimax_regret_best(self) -> PitRobustnessAssessment:
        return min(
            self.assessments,
            key=lambda item: (
                item.maximum_regret_seconds,
                item.expected_time_seconds,
                item.strategy_fingerprint,
            ),
        )

    @property
    def nondominated_strategies(
        self,
    ) -> tuple[PitRobustnessAssessment, ...]:
        return tuple(item for item in self.assessments if not item.dominated)

    @property
    def perfect_information_time_seconds(self) -> float:
        return fsum(
            scenario.probability * self.matrix.best_time_for(scenario.scenario_id)
            for scenario in self.matrix.scenarios
        )

    @property
    def expected_value_of_perfect_information_seconds(self) -> float:
        return max(
            0.0,
            self.expected_best.expected_time_seconds - self.perfect_information_time_seconds,
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_ROBUSTNESS_VERSION,
            "matrix_fingerprint": self.matrix.fingerprint(),
            "optimality_tolerance_seconds": (self.optimality_tolerance_seconds),
            "assessments": [item.payload() for item in self.assessments],
            "expected_best": (self.expected_best.strategy_fingerprint),
            "minimax_best": (self.minimax_best.strategy_fingerprint),
            "minimax_regret_best": (self.minimax_regret_best.strategy_fingerprint),
            "nondominated_strategies": [
                item.strategy_fingerprint for item in self.nondominated_strategies
            ],
            "perfect_information_time_seconds": (self.perfect_information_time_seconds),
            "expected_value_of_perfect_information_seconds": (
                self.expected_value_of_perfect_information_seconds
            ),
            "probabilities_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitRobustnessAnalyzer:
    """Analyze robustness across all supplied candidate strategies."""

    def __init__(
        self,
        *,
        optimality_tolerance_seconds: float = 0.1,
    ) -> None:
        validate_finite_number(
            "optimality_tolerance_seconds",
            optimality_tolerance_seconds,
            minimum=0.0,
        )

        self.optimality_tolerance_seconds = optimality_tolerance_seconds

    def evaluate(
        self,
        matrix: PitRobustnessMatrix,
    ) -> PitRobustnessResult:
        if not isinstance(matrix, PitRobustnessMatrix):
            raise PitRobustnessError("Invalid robustness matrix.")

        return PitRobustnessResult(
            matrix,
            self.optimality_tolerance_seconds,
        )
