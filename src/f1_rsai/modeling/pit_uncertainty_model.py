"""Exact discrete probability-weighted race-time risk calculations."""

from dataclasses import dataclass
from math import fsum, sqrt

from f1_rsai.modeling.pit_strategy_contract import (
    validate_identifier,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioDistribution,
    PitUncertaintyError,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class PitScenarioTime:
    """Remaining race time evaluated under one declared scenario."""

    scenario_id: str
    remaining_time_seconds: float
    forecast_fingerprint: str

    def __post_init__(self) -> None:
        validate_identifier(
            "scenario_id",
            self.scenario_id,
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

    def payload(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "remaining_time_seconds": (self.remaining_time_seconds),
            "forecast_fingerprint": (self.forecast_fingerprint),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitStrategyTimeDistribution:
    """Complete scenario outcomes for one candidate strategy."""

    strategy_fingerprint: str
    distribution: PitScenarioDistribution
    outcomes: tuple[PitScenarioTime, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "strategy_fingerprint",
            self.strategy_fingerprint,
        )

        if not isinstance(
            self.distribution,
            PitScenarioDistribution,
        ):
            raise PitUncertaintyError("Invalid scenario distribution.")

        if not isinstance(self.outcomes, tuple):
            raise PitUncertaintyError("Scenario outcomes must be a tuple.")

        seen: set[str] = set()

        for outcome in self.outcomes:
            if not isinstance(
                outcome,
                PitScenarioTime,
            ):
                raise PitUncertaintyError("Invalid scenario time outcome.")

            if outcome.scenario_id in seen:
                raise PitUncertaintyError("Duplicate scenario time outcome.")

            seen.add(outcome.scenario_id)

        if seen != set(self.distribution.scenario_ids):
            raise PitUncertaintyError("Outcomes must cover every declared scenario exactly once.")

    @property
    def ordered_outcomes(
        self,
    ) -> tuple[PitScenarioTime, ...]:
        return tuple(
            sorted(
                self.outcomes,
                key=lambda item: (
                    item.remaining_time_seconds,
                    item.scenario_id,
                ),
            )
        )

    def weighted_outcomes(
        self,
    ) -> tuple[tuple[float, float], ...]:
        return tuple(
            (
                outcome.remaining_time_seconds,
                self.distribution.probability_for(outcome.scenario_id),
            )
            for outcome in self.ordered_outcomes
        )

    @property
    def expected_time_seconds(self) -> float:
        return fsum(time * probability for time, probability in self.weighted_outcomes())

    @property
    def variance_seconds_squared(self) -> float:
        mean = self.expected_time_seconds

        return fsum(
            probability * (time - mean) ** 2 for time, probability in self.weighted_outcomes()
        )

    @property
    def standard_deviation_seconds(self) -> float:
        return sqrt(self.variance_seconds_squared)

    @property
    def best_case_seconds(self) -> float:
        return self.ordered_outcomes[0].remaining_time_seconds

    @property
    def worst_case_seconds(self) -> float:
        return self.ordered_outcomes[-1].remaining_time_seconds

    @property
    def range_seconds(self) -> float:
        return self.worst_case_seconds - self.best_case_seconds

    def quantile(
        self,
        probability: float,
    ) -> float:
        """Return the lower inverse of the discrete CDF."""

        validate_finite_number(
            "quantile_probability",
            probability,
            minimum=0.0,
            maximum=1.0,
        )

        if probability == 0:
            return self.best_case_seconds

        if probability == 1:
            return self.worst_case_seconds

        cumulative = 0.0

        for time, weight in self.weighted_outcomes():
            cumulative = fsum((cumulative, weight))

            if cumulative >= probability:
                return time

        return self.worst_case_seconds

    def conditional_value_at_risk(
        self,
        confidence_level: float,
    ) -> float:
        """Average the worst probability mass, splitting boundary atoms."""

        validate_finite_number(
            "confidence_level",
            confidence_level,
            minimum=0.0,
            maximum=1.0,
        )

        if not 0 < confidence_level < 1:
            raise PitUncertaintyError("CVaR confidence must be strictly between zero and one.")

        tail_probability = 1.0 - confidence_level
        remaining = tail_probability

        contributions: list[float] = []

        for time, probability in reversed(self.weighted_outcomes()):
            included = min(
                remaining,
                probability,
            )

            contributions.append(time * included)

            remaining = max(
                0.0,
                remaining - included,
            )

            if remaining == 0:
                break

        if remaining > 1e-12:
            raise PitUncertaintyError("Insufficient probability mass for CVaR.")

        return fsum(contributions) / tail_probability

    def probability_exceeding(
        self,
        target_seconds: float,
    ) -> float:
        validate_finite_number(
            "target_seconds",
            target_seconds,
            minimum=0.0,
        )

        return min(
            1.0,
            fsum(
                probability
                for time, probability in self.weighted_outcomes()
                if time > target_seconds
            ),
        )

    def probability_at_or_below(
        self,
        target_seconds: float,
    ) -> float:
        return max(
            0.0,
            1.0 - self.probability_exceeding(target_seconds),
        )

    def expected_excess_seconds(
        self,
        target_seconds: float,
    ) -> float:
        validate_finite_number(
            "target_seconds",
            target_seconds,
            minimum=0.0,
        )

        return fsum(
            probability
            * max(
                0.0,
                time - target_seconds,
            )
            for time, probability in self.weighted_outcomes()
        )

    @property
    def downside_deviation_seconds(self) -> float:
        mean = self.expected_time_seconds

        return sqrt(
            fsum(
                probability * max(0.0, time - mean) ** 2
                for time, probability in self.weighted_outcomes()
            )
        )

    def payload(self) -> dict[str, object]:
        return {
            "strategy_fingerprint": (self.strategy_fingerprint),
            "distribution_fingerprint": (self.distribution.fingerprint()),
            "outcomes": [
                outcome.payload()
                for outcome in sorted(
                    self.outcomes,
                    key=lambda item: item.scenario_id,
                )
            ],
            "expected_time_seconds": (self.expected_time_seconds),
            "variance_seconds_squared": (self.variance_seconds_squared),
            "standard_deviation_seconds": (self.standard_deviation_seconds),
            "best_case_seconds": self.best_case_seconds,
            "worst_case_seconds": self.worst_case_seconds,
            "range_seconds": self.range_seconds,
            "downside_deviation_seconds": (self.downside_deviation_seconds),
            "joint_uncertainty_calibrated": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitStrategyRiskResult:
    """Risk statistics and objective score derived from scenario outcomes."""

    time_distribution: PitStrategyTimeDistribution
    configuration: PitRiskConfig

    def __post_init__(self) -> None:
        if not isinstance(
            self.time_distribution,
            PitStrategyTimeDistribution,
        ):
            raise PitUncertaintyError("Invalid strategy time distribution.")

        if not isinstance(
            self.configuration,
            PitRiskConfig,
        ):
            raise PitUncertaintyError("Invalid risk configuration.")

        for name, value in (
            (
                "expected_time_seconds",
                self.expected_time_seconds,
            ),
            (
                "variance_seconds_squared",
                self.time_distribution.variance_seconds_squared,
            ),
            (
                "standard_deviation_seconds",
                self.standard_deviation_seconds,
            ),
            (
                "value_at_risk_seconds",
                self.value_at_risk_seconds,
            ),
            (
                "conditional_value_at_risk_seconds",
                self.conditional_value_at_risk_seconds,
            ),
            (
                "risk_score_seconds",
                self.risk_score_seconds,
            ),
        ):
            validate_finite_number(
                name,
                value,
                minimum=0.0,
            )

    @property
    def expected_time_seconds(self) -> float:
        return self.time_distribution.expected_time_seconds

    @property
    def standard_deviation_seconds(self) -> float:
        return self.time_distribution.standard_deviation_seconds

    @property
    def value_at_risk_seconds(self) -> float:
        return self.time_distribution.quantile(self.configuration.confidence_level)

    @property
    def conditional_value_at_risk_seconds(self) -> float:
        return self.time_distribution.conditional_value_at_risk(self.configuration.confidence_level)

    @property
    def risk_score_seconds(self) -> float:
        objective = self.configuration.objective
        mean = self.expected_time_seconds
        aversion = self.configuration.risk_aversion

        if objective == PitRiskObjective.EXPECTED_TIME:
            return mean

        if objective == PitRiskObjective.WORST_CASE:
            return self.time_distribution.worst_case_seconds

        if objective == PitRiskObjective.MEAN_STANDARD_DEVIATION:
            return mean + aversion * self.standard_deviation_seconds

        if objective == PitRiskObjective.VALUE_AT_RISK:
            return self.value_at_risk_seconds

        if objective == PitRiskObjective.CONDITIONAL_VALUE_AT_RISK:
            return self.conditional_value_at_risk_seconds

        if objective == PitRiskObjective.MEAN_CVAR:
            return fsum(
                (
                    (1.0 - aversion) * mean,
                    aversion * self.conditional_value_at_risk_seconds,
                )
            )

        raise PitUncertaintyError("Unsupported risk objective.")

    @property
    def target_exceedance_probability(
        self,
    ) -> float | None:
        target = self.configuration.target_time_seconds

        if target is None:
            return None

        return self.time_distribution.probability_exceeding(target)

    @property
    def target_expected_excess_seconds(
        self,
    ) -> float | None:
        target = self.configuration.target_time_seconds

        if target is None:
            return None

        return self.time_distribution.expected_excess_seconds(target)

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "time_distribution_fingerprint": (self.time_distribution.fingerprint()),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "expected_time_seconds": (self.expected_time_seconds),
            "standard_deviation_seconds": (self.standard_deviation_seconds),
            "value_at_risk_seconds": (self.value_at_risk_seconds),
            "conditional_value_at_risk_seconds": (self.conditional_value_at_risk_seconds),
            "risk_score_seconds": self.risk_score_seconds,
            "target_exceedance_probability": (self.target_exceedance_probability),
            "target_expected_excess_seconds": (self.target_expected_excess_seconds),
            "probabilities_calibrated": False,
            "predictive_coverage_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitStrategyRiskModel:
    """Evaluate an explicitly supplied strategy scenario distribution."""

    def __init__(
        self,
        configuration: PitRiskConfig | None = None,
    ) -> None:
        self.configuration = configuration if configuration is not None else PitRiskConfig()

    def evaluate(
        self,
        distribution: PitStrategyTimeDistribution,
    ) -> PitStrategyRiskResult:
        return PitStrategyRiskResult(
            time_distribution=distribution,
            configuration=self.configuration,
        )
