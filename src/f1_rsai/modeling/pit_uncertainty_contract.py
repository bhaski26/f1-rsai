"""Probability-weighted uncertainty contracts for pit strategy evaluation."""

from dataclasses import dataclass
from enum import Enum
from math import fsum, isclose

from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
    validate_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)

PIT_UNCERTAINTY_VERSION = "1.0.0"


class PitUncertaintyError(PitStrategyError):
    """Invalid strategy uncertainty inputs or results."""


class PitRiskObjective(str, Enum):
    EXPECTED_TIME = "expected_time"
    WORST_CASE = "worst_case"
    MEAN_STANDARD_DEVIATION = "mean_standard_deviation"
    VALUE_AT_RISK = "value_at_risk"
    CONDITIONAL_VALUE_AT_RISK = "conditional_value_at_risk"
    MEAN_CVAR = "mean_cvar"


class PitProbabilityEvidence(str, Enum):
    ASSUMED = "assumed"
    SYNTHETIC = "synthetic"


@dataclass(frozen=True, slots=True)
class PitScenarioProbability:
    """Explicit probability assigned to a named race scenario."""

    scenario_id: str
    probability: float

    def __post_init__(self) -> None:
        validate_identifier(
            "scenario_id",
            self.scenario_id,
        )

        validate_finite_number(
            "probability",
            self.probability,
            minimum=0.0,
            maximum=1.0,
        )

        if self.probability <= 0:
            raise PitUncertaintyError("Scenario probability must be positive.")

    def payload(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "probability": self.probability,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitScenarioDistribution:
    """Finite mutually exclusive scenario probability distribution."""

    scenarios: tuple[PitScenarioProbability, ...]
    evidence: PitProbabilityEvidence = PitProbabilityEvidence.ASSUMED

    def __post_init__(self) -> None:
        if not isinstance(self.scenarios, tuple):
            raise PitUncertaintyError("Scenarios must be a tuple.")

        if not self.scenarios:
            raise PitUncertaintyError("Scenario distribution cannot be empty.")

        if not isinstance(
            self.evidence,
            PitProbabilityEvidence,
        ):
            raise PitUncertaintyError("Invalid probability evidence.")

        seen: set[str] = set()

        for scenario in self.scenarios:
            if not isinstance(
                scenario,
                PitScenarioProbability,
            ):
                raise PitUncertaintyError("Invalid scenario probability.")

            if scenario.scenario_id in seen:
                raise PitUncertaintyError("Duplicate scenario identifier.")

            seen.add(scenario.scenario_id)

        if not isclose(
            self.total_probability,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise PitUncertaintyError("Scenario probabilities must sum to one.")

    @property
    def total_probability(self) -> float:
        return fsum(scenario.probability for scenario in self.scenarios)

    @property
    def scenario_ids(self) -> tuple[str, ...]:
        return tuple(sorted(scenario.scenario_id for scenario in self.scenarios))

    def probability_for(
        self,
        scenario_id: str,
    ) -> float:
        for scenario in self.scenarios:
            if scenario.scenario_id == scenario_id:
                return scenario.probability / self.total_probability

        raise PitUncertaintyError(f"Unknown scenario: {scenario_id}")

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_UNCERTAINTY_VERSION,
            "scenarios": [
                scenario.payload()
                for scenario in sorted(
                    self.scenarios,
                    key=lambda item: item.scenario_id,
                )
            ],
            "evidence": self.evidence.value,
            "total_probability": self.total_probability,
            "probabilities_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitRiskConfig:
    """Explicit risk preferences for remaining race-time minimization."""

    objective: PitRiskObjective = PitRiskObjective.EXPECTED_TIME
    confidence_level: float = 0.95
    risk_aversion: float = 1.0
    target_time_seconds: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(
            self.objective,
            PitRiskObjective,
        ):
            raise PitUncertaintyError("Invalid risk objective.")

        validate_finite_number(
            "confidence_level",
            self.confidence_level,
            minimum=0.0,
            maximum=1.0,
        )

        if not 0 < self.confidence_level < 1:
            raise PitUncertaintyError("Confidence level must be strictly between zero and one.")

        validate_finite_number(
            "risk_aversion",
            self.risk_aversion,
            minimum=0.0,
        )

        if self.objective == PitRiskObjective.MEAN_CVAR and self.risk_aversion > 1:
            raise PitUncertaintyError("Mean-CVaR risk aversion must be between zero and one.")

        if self.target_time_seconds is not None:
            validate_finite_number(
                "target_time_seconds",
                self.target_time_seconds,
                minimum=0.0,
            )

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_UNCERTAINTY_VERSION,
            "objective": self.objective.value,
            "confidence_level": self.confidence_level,
            "risk_aversion": self.risk_aversion,
            "target_time_seconds": self.target_time_seconds,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
