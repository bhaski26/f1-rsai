"""Exhaustive pit strategy search under explicit race conditions."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionScenario,
    PitNeutralizationConfig,
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecast,
    PitNeutralizationForecaster,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


def neutralization_ranking_key(
    forecast: PitNeutralizationForecast,
) -> tuple[float, int, str]:
    return (
        forecast.remaining_race_time_seconds,
        forecast.plan.future_pit_stops,
        forecast.plan.fingerprint(),
    )


@dataclass(frozen=True, slots=True)
class PitNeutralizationOptimizationResult:
    configuration: PitOptimizationConfig
    neutralization_configuration: PitNeutralizationConfig
    scenario: PitConditionScenario
    inventory: StrategyTyreInventory
    generated_candidates: int
    evaluated_candidates: int
    infeasible_candidates: int
    model_domain_candidates: int
    ranked_results: tuple[PitNeutralizationForecast, ...]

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
            raise PitNeutralizationError("Candidate accounting is inconsistent.")

        if self.generated_candidates > self.configuration.maximum_candidates:
            raise PitNeutralizationError("Candidate budget exceeded.")

        if not isinstance(self.ranked_results, tuple):
            raise PitNeutralizationError("Ranked results must be a tuple.")

        if len(self.ranked_results) != min(
            self.evaluated_candidates,
            self.configuration.top_k,
        ):
            raise PitNeutralizationError("Incorrect retained strategy count.")

        if self.ranked_results != tuple(
            sorted(
                self.ranked_results,
                key=neutralization_ranking_key,
            )
        ):
            raise PitNeutralizationError("Strategies are incorrectly ranked.")

        seen: set[str] = set()

        for result in self.ranked_results:
            if (
                result.scenario != self.scenario
                or result.configuration != self.neutralization_configuration
                or result.plan.inventory != self.inventory
                or result.plan.race_state != self.scenario.race_state
            ):
                raise PitNeutralizationError("Strategy provenance is inconsistent.")

            if (
                result.plan.allow_remounting != self.configuration.allow_remounting
                or result.plan.maximum_remount_age_laps
                != self.configuration.maximum_remount_age_laps
            ):
                raise PitNeutralizationError("Strategy remounting policy is inconsistent.")

            fingerprint = result.plan.fingerprint()

            if fingerprint in seen:
                raise PitNeutralizationError("Duplicate ranked strategy.")

            seen.add(fingerprint)

    @property
    def best_strategy(self) -> PitNeutralizationForecast | None:
        return self.ranked_results[0] if self.ranked_results else None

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
            "neutralization_configuration_fingerprint": (
                self.neutralization_configuration.fingerprint()
            ),
            "scenario_fingerprint": self.scenario.fingerprint(),
            "inventory_fingerprint": self.inventory.fingerprint(),
            "generated_candidates": self.generated_candidates,
            "evaluated_candidates": self.evaluated_candidates,
            "infeasible_candidates": self.infeasible_candidates,
            "model_domain_candidates": self.model_domain_candidates,
            "ranked_results": [result.fingerprint() for result in self.ranked_results],
            "search_complete": self.search_complete,
            "all_feasible_candidates_scored": (self.all_feasible_candidates_scored),
            "future_conditions_known": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitNeutralizationOptimizer:
    """Evaluate all bounded candidates under a common condition scenario."""

    def __init__(
        self,
        optimizer: PitStrategyOptimizer,
        pit_loss: PitLossModel,
        configuration: PitNeutralizationConfig | None = None,
    ) -> None:
        self.optimizer = optimizer

        self.forecaster = PitNeutralizationForecaster(
            optimizer.evaluator,
            pit_loss,
            configuration,
        )

    def optimize(
        self,
        scenario: PitConditionScenario,
        inventory: StrategyTyreInventory,
    ) -> PitNeutralizationOptimizationResult:
        configuration = self.optimizer.configuration

        generated = 0
        evaluated = 0
        infeasible = 0
        model_domain = 0

        ranked: list[PitNeutralizationForecast] = []

        for plan in self.optimizer.generator.generate(
            scenario.race_state,
            inventory,
        ):
            generated += 1

            green_plan = replace(
                plan,
                race_state=replace(
                    plan.race_state,
                    track_condition=PitTrackCondition.GREEN,
                ),
            )

            outcome = self.optimizer.evaluate_candidate(green_plan)

            if outcome.status == PitCandidateStatus.INFEASIBLE:
                infeasible += 1
                continue

            if outcome.status == PitCandidateStatus.MODEL_DOMAIN:
                model_domain += 1
                continue

            if outcome.result is None:
                raise PitNeutralizationError("Evaluated candidate has no baseline forecast.")

            result = self.forecaster.adjust(
                plan,
                outcome.result,
                scenario,
            )

            evaluated += 1

            ranked.append(result)
            ranked.sort(key=neutralization_ranking_key)

            if len(ranked) > configuration.top_k:
                ranked.pop()

        return PitNeutralizationOptimizationResult(
            configuration=configuration,
            neutralization_configuration=(self.forecaster.configuration),
            scenario=scenario,
            inventory=inventory,
            generated_candidates=generated,
            evaluated_candidates=evaluated,
            infeasible_candidates=infeasible,
            model_domain_candidates=model_domain,
            ranked_results=tuple(ranked),
        )
