"""Exhaustive strategy optimization using neutralized field projections."""

from dataclasses import dataclass, replace
from enum import Enum

from f1_rsai.modeling.pit_lane_availability import (
    PitLaneAvailability,
)
from f1_rsai.modeling.pit_neutralization_contract import (
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_neutralization_optimizer import (
    PitNeutralizationOptimizer,
)
from f1_rsai.modeling.pit_neutralized_field import (
    PitFieldEvolutionConfig,
)
from f1_rsai.modeling.pit_neutralized_field_integration import (
    PitNeutralizedFieldContext,
    PitNeutralizedFieldForecaster,
    PitNeutralizedFieldResult,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
    PitOptimizationConfig,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    StrategyTyreInventory,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


class PitFieldObjective(str, Enum):
    MINIMUM_RACE_TIME = "minimum_race_time"
    BEST_PROJECTED_POSITION = "best_projected_position"


def field_ranking_key(
    result: PitNeutralizedFieldResult,
    objective: PitFieldObjective,
) -> tuple[float, float, float, int, str]:
    if objective == PitFieldObjective.MINIMUM_RACE_TIME:
        return (
            result.remaining_race_time_seconds,
            float(result.final_position),
            result.final_gap_to_leader_seconds,
            result.forecast.plan.future_pit_stops,
            result.forecast.plan.fingerprint(),
        )

    if objective == PitFieldObjective.BEST_PROJECTED_POSITION:
        return (
            float(result.final_position),
            result.final_gap_to_leader_seconds,
            result.remaining_race_time_seconds,
            result.forecast.plan.future_pit_stops,
            result.forecast.plan.fingerprint(),
        )

    raise PitNeutralizationError("Unsupported field optimization objective.")


@dataclass(frozen=True, slots=True)
class PitFieldOptimizationResult:
    availability: PitLaneAvailability
    context: PitNeutralizedFieldContext
    inventory: StrategyTyreInventory
    configuration: PitOptimizationConfig
    field_configuration: PitFieldEvolutionConfig
    objective: PitFieldObjective
    generated_candidates: int
    evaluated_candidates: int
    infeasible_candidates: int
    model_domain_candidates: int
    ranked_results: tuple[PitNeutralizedFieldResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.objective, PitFieldObjective):
            raise PitNeutralizationError("Invalid field optimization objective.")

        for name, value in (
            ("generated_candidates", self.generated_candidates),
            ("evaluated_candidates", self.evaluated_candidates),
            ("infeasible_candidates", self.infeasible_candidates),
            ("model_domain_candidates", self.model_domain_candidates),
        ):
            validate_integer(
                name,
                value,
                minimum=0,
            )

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
                key=lambda result: field_ranking_key(
                    result,
                    self.objective,
                ),
            )
        ):
            raise PitNeutralizationError("Field strategies are incorrectly ranked.")

        seen: set[str] = set()

        for result in self.ranked_results:
            plan = result.forecast.plan

            if result.context != self.context:
                raise PitNeutralizationError("Field context mismatch.")

            if result.configuration != self.field_configuration:
                raise PitNeutralizationError("Field configuration mismatch.")

            if result.forecast.scenario != self.availability.scenario:
                raise PitNeutralizationError("Condition scenario mismatch.")

            if plan.inventory != self.inventory:
                raise PitNeutralizationError("Tyre inventory mismatch.")

            if (
                plan.allow_remounting != self.configuration.allow_remounting
                or plan.maximum_remount_age_laps != self.configuration.maximum_remount_age_laps
            ):
                raise PitNeutralizationError("Remounting policy mismatch.")

            self.availability.require_permitted(plan)

            fingerprint = plan.fingerprint()

            if fingerprint in seen:
                raise PitNeutralizationError("Duplicate ranked strategy.")

            seen.add(fingerprint)

    @property
    def best_strategy(self) -> PitNeutralizedFieldResult | None:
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
            "availability_fingerprint": (self.availability.fingerprint()),
            "context_fingerprint": self.context.fingerprint(),
            "inventory_fingerprint": self.inventory.fingerprint(),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "field_configuration_fingerprint": (self.field_configuration.fingerprint()),
            "objective": self.objective.value,
            "generated_candidates": self.generated_candidates,
            "evaluated_candidates": self.evaluated_candidates,
            "infeasible_candidates": self.infeasible_candidates,
            "model_domain_candidates": self.model_domain_candidates,
            "ranked_results": [result.fingerprint() for result in self.ranked_results],
            "search_complete": self.search_complete,
            "all_feasible_candidates_scored": (self.all_feasible_candidates_scored),
            "position_projection_calibrated": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitNeutralizedFieldOptimizer:
    """Score every bounded candidate against a common field scenario."""

    def __init__(
        self,
        optimizer: PitNeutralizationOptimizer,
        field_configuration: PitFieldEvolutionConfig | None = None,
        *,
        objective: PitFieldObjective = (PitFieldObjective.MINIMUM_RACE_TIME),
    ) -> None:
        if not isinstance(objective, PitFieldObjective):
            raise PitNeutralizationError("Invalid field optimization objective.")

        self.optimizer = optimizer
        self.objective = objective

        self.field_forecaster = PitNeutralizedFieldForecaster(field_configuration)

    def optimize(
        self,
        availability: PitLaneAvailability,
        inventory: StrategyTyreInventory,
        context: PitNeutralizedFieldContext,
    ) -> PitFieldOptimizationResult:
        original = self.optimizer.optimizer
        configuration = original.configuration
        scenario = availability.scenario

        state = scenario.race_state

        if (
            context.subject_driver_id != state.driver_id
            or context.initial_field.race_lap != state.completed_laps
        ):
            raise PitNeutralizationError("Field context does not match race state.")

        for opponent in context.opponents:
            if len(opponent.laps) != state.remaining_laps:
                raise PitNeutralizationError("Opponent schedule does not cover race horizon.")

        generated = 0
        evaluated = 0
        infeasible = 0
        model_domain = 0

        ranked: list[PitNeutralizedFieldResult] = []

        for plan in original.generator.generate(
            state,
            inventory,
        ):
            generated += 1

            if not availability.permits(plan):
                infeasible += 1
                continue

            green_plan = replace(
                plan,
                race_state=replace(
                    state,
                    track_condition=PitTrackCondition.GREEN,
                ),
            )

            outcome = original.evaluate_candidate(green_plan)

            if outcome.status == PitCandidateStatus.INFEASIBLE:
                infeasible += 1
                continue

            if outcome.status == PitCandidateStatus.MODEL_DOMAIN:
                model_domain += 1
                continue

            if outcome.result is None:
                raise PitNeutralizationError("Evaluated candidate has no baseline forecast.")

            forecast = self.optimizer.forecaster.adjust(
                plan,
                outcome.result,
                scenario,
            )

            result = self.field_forecaster.evaluate(
                forecast,
                context,
            )

            evaluated += 1

            ranked.append(result)

            ranked.sort(
                key=lambda item: field_ranking_key(
                    item,
                    self.objective,
                )
            )

            if len(ranked) > configuration.top_k:
                ranked.pop()

        return PitFieldOptimizationResult(
            availability=availability,
            context=context,
            inventory=inventory,
            configuration=configuration,
            field_configuration=(self.field_forecaster.configuration),
            objective=self.objective,
            generated_candidates=generated,
            evaluated_candidates=evaluated,
            infeasible_candidates=infeasible,
            model_domain_candidates=model_domain,
            ranked_results=tuple(ranked),
        )
