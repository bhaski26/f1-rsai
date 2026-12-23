"""Paired scenario comparisons for uncertain pit strategy outcomes."""

from dataclasses import dataclass
from math import fsum

from f1_rsai.modeling.pit_uncertainty_contract import (
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_model import (
    PitStrategyRiskResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class PitPairedRiskComparison:
    """Compare two strategies against identical scenario probabilities."""

    baseline: PitStrategyRiskResult
    alternative: PitStrategyRiskResult
    tolerance_seconds: float = 0.1

    def __post_init__(self) -> None:
        validate_finite_number(
            "tolerance_seconds",
            self.tolerance_seconds,
            minimum=0.0,
        )

        if self.baseline.configuration != self.alternative.configuration:
            raise PitUncertaintyError("Risk configurations must match.")

        baseline_distribution = self.baseline.time_distribution

        alternative_distribution = self.alternative.time_distribution

        if (
            baseline_distribution.distribution.fingerprint()
            != alternative_distribution.distribution.fingerprint()
        ):
            raise PitUncertaintyError(
                "Paired comparisons require identical scenario probabilities."
            )

        if (
            baseline_distribution.strategy_fingerprint
            == alternative_distribution.strategy_fingerprint
        ):
            raise PitUncertaintyError("Paired comparisons require distinct strategies.")

    def paired_advantages(
        self,
    ) -> tuple[tuple[str, float, float], ...]:
        """Positive advantage means the alternative is faster."""

        baseline = self.baseline.time_distribution
        alternative = self.alternative.time_distribution

        baseline_times = {
            outcome.scenario_id: (outcome.remaining_time_seconds) for outcome in baseline.outcomes
        }

        alternative_times = {
            outcome.scenario_id: (outcome.remaining_time_seconds)
            for outcome in alternative.outcomes
        }

        return tuple(
            (
                scenario_id,
                baseline_times[scenario_id] - alternative_times[scenario_id],
                baseline.distribution.probability_for(scenario_id),
            )
            for scenario_id in baseline.distribution.scenario_ids
        )

    @property
    def expected_advantage_seconds(self) -> float:
        return fsum(
            advantage * probability for _, advantage, probability in self.paired_advantages()
        )

    @property
    def alternative_win_probability(self) -> float:
        return min(
            1.0,
            fsum(
                probability
                for _, advantage, probability in self.paired_advantages()
                if advantage > self.tolerance_seconds
            ),
        )

    @property
    def baseline_win_probability(self) -> float:
        return min(
            1.0,
            fsum(
                probability
                for _, advantage, probability in self.paired_advantages()
                if advantage < -self.tolerance_seconds
            ),
        )

    @property
    def tie_probability(self) -> float:
        return min(
            1.0,
            fsum(
                probability
                for _, advantage, probability in self.paired_advantages()
                if abs(advantage) <= self.tolerance_seconds
            ),
        )

    @property
    def worst_alternative_advantage_seconds(self) -> float:
        return min(advantage for _, advantage, _ in self.paired_advantages())

    @property
    def best_alternative_advantage_seconds(self) -> float:
        return max(advantage for _, advantage, _ in self.paired_advantages())

    @property
    def expected_alternative_regret_seconds(self) -> float:
        return fsum(
            probability * max(0.0, -advantage)
            for _, advantage, probability in self.paired_advantages()
        )

    @property
    def expected_baseline_regret_seconds(self) -> float:
        return fsum(
            probability * max(0.0, advantage)
            for _, advantage, probability in self.paired_advantages()
        )

    @property
    def risk_score_advantage_seconds(self) -> float:
        return self.baseline.risk_score_seconds - self.alternative.risk_score_seconds

    @property
    def alternative_weakly_dominates(self) -> bool:
        advantages = self.paired_advantages()

        return all(advantage >= 0 for _, advantage, _ in advantages) and any(
            advantage > 0 for _, advantage, _ in advantages
        )

    @property
    def baseline_weakly_dominates(self) -> bool:
        advantages = self.paired_advantages()

        return all(advantage <= 0 for _, advantage, _ in advantages) and any(
            advantage < 0 for _, advantage, _ in advantages
        )

    def payload(self) -> dict[str, object]:
        return {
            "baseline_fingerprint": (self.baseline.fingerprint()),
            "alternative_fingerprint": (self.alternative.fingerprint()),
            "tolerance_seconds": self.tolerance_seconds,
            "paired_advantages": [
                {
                    "scenario_id": scenario_id,
                    "alternative_advantage_seconds": advantage,
                    "probability": probability,
                }
                for scenario_id, advantage, probability in self.paired_advantages()
            ],
            "expected_advantage_seconds": (self.expected_advantage_seconds),
            "alternative_win_probability": (self.alternative_win_probability),
            "baseline_win_probability": (self.baseline_win_probability),
            "tie_probability": self.tie_probability,
            "worst_alternative_advantage_seconds": (self.worst_alternative_advantage_seconds),
            "best_alternative_advantage_seconds": (self.best_alternative_advantage_seconds),
            "expected_alternative_regret_seconds": (self.expected_alternative_regret_seconds),
            "expected_baseline_regret_seconds": (self.expected_baseline_regret_seconds),
            "risk_score_advantage_seconds": (self.risk_score_advantage_seconds),
            "alternative_weakly_dominates": (self.alternative_weakly_dominates),
            "baseline_weakly_dominates": (self.baseline_weakly_dominates),
            "causal_effect_established": False,
            "probabilities_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
