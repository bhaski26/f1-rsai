"""Combine discrete race environments with continuous pace uncertainty."""

from collections.abc import Callable
from dataclasses import dataclass
from math import fsum, isclose

from f1_rsai.modeling.pit_integrated_scenario_optimizer import (
    PitIntegratedScenarioError,
    PitScenarioEnvironment,
)
from f1_rsai.modeling.pit_scenario_adapters import (
    PitForecastBinding,
    PitScenarioForecast,
)
from f1_rsai.modeling.pit_strategy_contract import PitStrategyPlan
from f1_rsai.modeling.pit_strategy_robustness import PitRobustScenario
from f1_rsai.modeling.pit_uncertainty_contract import PitUncertaintyError
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitScenarioForecaster,
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioSet,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)

PIT_JOINT_UNCERTAINTY_VERSION = "1.0.0"

PitBaselineFunction = Callable[
    [PitStrategyPlan],
    PitUncertaintyBaseline,
]


@dataclass(frozen=True, slots=True)
class PitConditionalEnvironment:
    """Discrete environment with conditional uncertainty scenarios."""

    environment: PitScenarioEnvironment
    scenario_set: PitScenarioSet
    baseline: PitBaselineFunction
    prohibited_pit_laps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(
            self.environment,
            PitScenarioEnvironment,
        ):
            raise PitIntegratedScenarioError("Invalid conditional environment.")

        if not isinstance(
            self.scenario_set,
            PitScenarioSet,
        ):
            raise PitIntegratedScenarioError("Invalid conditional scenario set.")

        if not callable(self.baseline):
            raise PitIntegratedScenarioError("Baseline provider must be callable.")

        if not isinstance(self.prohibited_pit_laps, tuple):
            raise PitIntegratedScenarioError("Prohibited pit laps must be a tuple.")

        for lap in self.prohibited_pit_laps:
            validate_integer(
                "prohibited_pit_lap",
                lap,
                minimum=1,
            )

        if self.prohibited_pit_laps != tuple(sorted(set(self.prohibited_pit_laps))):
            raise PitIntegratedScenarioError("Prohibited pit laps must be unique and ordered.")

    def payload(self) -> dict[str, object]:
        return {
            "environment": self.environment.payload(),
            "scenario_set_fingerprint": (self.scenario_set.fingerprint()),
            "prohibited_pit_laps": list(self.prohibited_pit_laps),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitJointEnvironment:
    """One discrete environment and conditional uncertainty realization."""

    parent: PitConditionalEnvironment
    scenario: PitJointScenario

    def __post_init__(self) -> None:
        expected = self.parent.scenario_set.scenario_for(self.scenario.scenario_id)

        if expected.fingerprint() != self.scenario.fingerprint():
            raise PitIntegratedScenarioError("Conditional scenario identity mismatch.")

    @property
    def probability(self) -> float:
        return (
            self.parent.environment.scenario.probability
            * self.parent.scenario_set.distribution.probability_for(self.scenario.scenario_id)
        )

    @property
    def scenario_id(self) -> str:
        parent_id = self.parent.environment.scenario.scenario_id
        child_id = self.scenario.scenario_id

        return f"{len(parent_id)}:{parent_id}" f"{len(child_id)}:{child_id}"

    @property
    def environment(self) -> PitScenarioEnvironment:
        return PitScenarioEnvironment(
            scenario=PitRobustScenario(
                self.scenario_id,
                self.probability,
            ),
            environment_fingerprint=self.fingerprint(),
        )

    def forecast(
        self,
        plan: PitStrategyPlan,
    ) -> PitScenarioForecast:
        baseline = self.parent.baseline(plan)

        if not isinstance(
            baseline,
            PitUncertaintyBaseline,
        ):
            raise PitIntegratedScenarioError("Invalid uncertainty baseline.")

        if baseline.strategy_fingerprint != plan.fingerprint():
            raise PitIntegratedScenarioError("Baseline strategy identity mismatch.")

        expected_laps = tuple(
            range(
                plan.race_state.completed_laps + 1,
                plan.race_state.scheduled_laps + 1,
            )
        )

        actual_laps = tuple(lap.race_lap for lap in baseline.laps)

        if actual_laps != expected_laps:
            raise PitUncertaintyError("Joint baseline does not cover the remaining race.")

        result = PitScenarioForecaster().evaluate(
            baseline,
            self.scenario,
        )

        return PitScenarioForecast(
            remaining_time_seconds=(result.remaining_time_seconds),
            forecast_fingerprint=result.fingerprint(),
        )

    def binding(self) -> PitForecastBinding:
        return PitForecastBinding(
            environment=self.environment,
            forecast=self.forecast,
            prohibited_pit_laps=(self.parent.prohibited_pit_laps),
        )

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_JOINT_UNCERTAINTY_VERSION,
            "parent_fingerprint": self.parent.fingerprint(),
            "conditional_scenario_fingerprint": (self.scenario.fingerprint()),
            "scenario_id": self.scenario_id,
            "probability": self.probability,
            "probabilities_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitJointEnvironmentSet:
    """Complete conditional scenario expansion."""

    parents: tuple[PitConditionalEnvironment, ...]
    maximum_joint_scenarios: int = 10_000

    def __post_init__(self) -> None:
        validate_integer(
            "maximum_joint_scenarios",
            self.maximum_joint_scenarios,
            minimum=1,
        )

        if not isinstance(self.parents, tuple) or not self.parents:
            raise PitIntegratedScenarioError("Conditional environments must be a nonempty tuple.")

        if any(not isinstance(item, PitConditionalEnvironment) for item in self.parents):
            raise PitIntegratedScenarioError("Invalid conditional environment.")

        identifiers = {item.environment.scenario.scenario_id for item in self.parents}

        if len(identifiers) != len(self.parents):
            raise PitIntegratedScenarioError("Duplicate conditional environment.")

        if not isclose(
            fsum(item.environment.scenario.probability for item in self.parents),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise PitIntegratedScenarioError("Environment probabilities must sum to one.")

        if self.scenario_count > self.maximum_joint_scenarios:
            raise PitIntegratedScenarioError("Joint scenario budget exceeded.")

        expanded = self.joint_environments

        if any(item.probability <= 0.0 for item in expanded):
            raise PitIntegratedScenarioError("Joint probability underflow.")

        if not isclose(
            fsum(item.probability for item in expanded),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-10,
        ):
            raise PitIntegratedScenarioError("Joint probability conservation failed.")

    @property
    def scenario_count(self) -> int:
        return sum(len(parent.scenario_set.scenarios) for parent in self.parents)

    @property
    def joint_environments(self) -> tuple[PitJointEnvironment, ...]:
        return tuple(
            PitJointEnvironment(parent, scenario)
            for parent in sorted(
                self.parents,
                key=lambda item: (item.environment.scenario.scenario_id),
            )
            for scenario in parent.scenario_set.ordered_scenarios
        )

    @property
    def environments(self) -> tuple[PitScenarioEnvironment, ...]:
        return tuple(item.environment for item in self.joint_environments)

    @property
    def bindings(self) -> tuple[PitForecastBinding, ...]:
        return tuple(item.binding() for item in self.joint_environments)

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_JOINT_UNCERTAINTY_VERSION,
            "maximum_joint_scenarios": (self.maximum_joint_scenarios),
            "scenario_count": self.scenario_count,
            "joint_environments": [item.payload() for item in self.joint_environments],
            "conditional_probabilities_supported": True,
            "independence_assumed_between_environments_and_factors": False,
            "probabilities_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
