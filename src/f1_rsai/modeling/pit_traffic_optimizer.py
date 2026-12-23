"""Exhaustive bounded traffic-aware pit strategy optimization."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.pit_traffic_contract import (
    PitTrafficConfig,
    PitTrafficContext,
    PitTrafficError,
)
from f1_rsai.modeling.pit_traffic_integration import (
    PitTrafficForecast,
    PitTrafficForecaster,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


def traffic_ranking_key(
    result: PitTrafficForecast,
) -> tuple[float, int, str]:
    return (
        result.remaining_race_time_seconds,
        result.baseline.future_pit_stops,
        result.baseline.plan.fingerprint(),
    )


@dataclass(frozen=True, slots=True)
class PitTrafficOptimizationResult:
    configuration: PitOptimizationConfig
    traffic_configuration: PitTrafficConfig
    race_state: PitRaceState
    inventory: StrategyTyreInventory
    context: PitTrafficContext
    generated_candidates: int
    evaluated_candidates: int
    infeasible_candidates: int
    model_domain_candidates: int
    ranked_results: tuple[PitTrafficForecast, ...]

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
            raise PitTrafficError("Traffic optimization candidate counts are inconsistent.")

        if self.generated_candidates > self.configuration.maximum_candidates:
            raise PitTrafficError("Traffic optimization exceeded its candidate budget.")

        if (
            self.context.driver_id != self.race_state.driver_id
            or self.context.circuit_id != self.race_state.circuit_id
            or self.context.completed_laps != self.race_state.completed_laps
        ):
            raise PitTrafficError("Optimization context does not match the race state.")

        expected_count = min(
            self.evaluated_candidates,
            self.configuration.top_k,
        )

        if len(self.ranked_results) != expected_count:
            raise PitTrafficError("Incorrect number of retained traffic strategies.")

        if self.ranked_results != tuple(
            sorted(
                self.ranked_results,
                key=traffic_ranking_key,
            )
        ):
            raise PitTrafficError("Traffic strategies are not correctly ranked.")

        seen: set[str] = set()

        for result in self.ranked_results:
            plan = result.baseline.plan

            if (
                plan.race_state != self.race_state
                or plan.inventory != self.inventory
                or result.context != self.context
                or result.configuration != self.traffic_configuration
            ):
                raise PitTrafficError("Traffic optimization provenance is inconsistent.")

            if (
                plan.allow_remounting != self.configuration.allow_remounting
                or plan.maximum_remount_age_laps != self.configuration.maximum_remount_age_laps
            ):
                raise PitTrafficError("Strategy remounting policy does not match the search.")

            fingerprint = plan.fingerprint()

            if fingerprint in seen:
                raise PitTrafficError("Duplicate ranked traffic strategy.")

            seen.add(fingerprint)

    @property
    def best_strategy(self) -> PitTrafficForecast | None:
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
            "traffic_configuration_fingerprint": (self.traffic_configuration.fingerprint()),
            "race_state_fingerprint": self.race_state.fingerprint(),
            "inventory_fingerprint": self.inventory.fingerprint(),
            "context_fingerprint": self.context.fingerprint(),
            "generated_candidates": self.generated_candidates,
            "evaluated_candidates": self.evaluated_candidates,
            "infeasible_candidates": self.infeasible_candidates,
            "model_domain_candidates": self.model_domain_candidates,
            "ranked_results": [result.fingerprint() for result in self.ranked_results],
            "search_complete": self.search_complete,
            "all_feasible_candidates_scored": (self.all_feasible_candidates_scored),
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitTrafficOptimizer:
    """Score every feasible candidate using sequential traffic estimates."""

    def __init__(
        self,
        optimizer: PitStrategyOptimizer,
        traffic_configuration: PitTrafficConfig | None = None,
    ) -> None:
        self.optimizer = optimizer
        self.forecaster = PitTrafficForecaster(traffic_configuration)

    def optimize(
        self,
        race_state: PitRaceState,
        inventory: StrategyTyreInventory,
        context: PitTrafficContext,
    ) -> PitTrafficOptimizationResult:
        if (
            context.driver_id != race_state.driver_id
            or context.circuit_id != race_state.circuit_id
            or context.completed_laps != race_state.completed_laps
        ):
            raise PitTrafficError("Optimization context does not match the race state.")

        if race_state.remaining_laps > self.forecaster.model.configuration.maximum_forecast_laps:
            raise PitTrafficError("Traffic optimization exceeds the configured horizon.")

        for opponent in context.opponents:
            if opponent.last_lap < race_state.scheduled_laps:
                raise PitTrafficError("Opponent forecast does not cover the race horizon.")

        configuration = self.optimizer.configuration

        generated = 0
        evaluated = 0
        infeasible = 0
        model_domain = 0

        ranked: list[PitTrafficForecast] = []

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

            if outcome.result is None:
                raise PitTrafficError("Evaluated candidate has no baseline forecast.")

            adjusted = self.forecaster.evaluate(
                outcome.result,
                context,
            )

            evaluated += 1
            ranked.append(adjusted)
            ranked.sort(key=traffic_ranking_key)

            if len(ranked) > configuration.top_k:
                ranked.pop()

        return PitTrafficOptimizationResult(
            configuration=configuration,
            traffic_configuration=(self.forecaster.model.configuration),
            race_state=race_state,
            inventory=inventory,
            context=context,
            generated_candidates=generated,
            evaluated_candidates=evaluated,
            infeasible_candidates=infeasible,
            model_domain_candidates=model_domain,
            ranked_results=tuple(ranked),
        )
