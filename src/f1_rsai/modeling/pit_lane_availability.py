"""Explicit pit-lane availability constraints for strategy scenarios."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionScenario,
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_strategy_constraints import (
    PitStrategyConstraints,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitLaneClosure:
    """Inclusive interval during which planned pit stops are prohibited."""

    first_lap: int
    last_lap: int

    def __post_init__(self) -> None:
        validate_integer(
            "first_lap",
            self.first_lap,
            minimum=1,
        )

        validate_integer(
            "last_lap",
            self.last_lap,
            minimum=1,
        )

        if self.last_lap < self.first_lap:
            raise PitNeutralizationError("Pit-lane closure boundaries are reversed.")

    def contains(self, race_lap: int) -> bool:
        return self.first_lap <= race_lap <= self.last_lap

    def payload(self) -> dict[str, object]:
        return {
            "first_lap": self.first_lap,
            "last_lap": self.last_lap,
        }


@dataclass(frozen=True, slots=True)
class PitLaneAvailability:
    """Declared pit-lane availability over a condition scenario."""

    scenario: PitConditionScenario
    closures: tuple[PitLaneClosure, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scenario, PitConditionScenario):
            raise PitNeutralizationError("Invalid condition scenario.")

        if not isinstance(self.closures, tuple):
            raise PitNeutralizationError("Pit-lane closures must be a tuple.")

        previous_end = self.scenario.race_state.completed_laps

        for closure in self.closures:
            if not isinstance(closure, PitLaneClosure):
                raise PitNeutralizationError("Invalid pit-lane closure.")

            if closure.first_lap <= previous_end:
                raise PitNeutralizationError("Pit-lane closures overlap or are unordered.")

            if closure.last_lap > self.scenario.race_state.scheduled_laps:
                raise PitNeutralizationError("Pit-lane closure exceeds race horizon.")

            previous_end = closure.last_lap

    def is_open(self, race_lap: int) -> bool:
        self.scenario.condition_at(race_lap)

        return not any(closure.contains(race_lap) for closure in self.closures)

    @property
    def closed_laps(self) -> tuple[int, ...]:
        return tuple(
            race_lap
            for closure in self.closures
            for race_lap in range(
                closure.first_lap,
                closure.last_lap + 1,
            )
        )

    def prohibited_stops(
        self,
        plan: PitStrategyPlan,
    ) -> tuple[int, ...]:
        if plan.race_state != self.scenario.race_state:
            raise PitNeutralizationError("Strategy does not match availability scenario.")

        return tuple(stop.pit_lap for stop in plan.stops if not self.is_open(stop.pit_lap))

    def permits(self, plan: PitStrategyPlan) -> bool:
        return not self.prohibited_stops(plan)

    def require_permitted(
        self,
        plan: PitStrategyPlan,
    ) -> None:
        prohibited = self.prohibited_stops(plan)

        if prohibited:
            raise PitNeutralizationError(
                f"Planned stops occur during pit-lane closure: {prohibited}"
            )

    def apply_constraints(
        self,
        constraints: PitStrategyConstraints,
    ) -> PitStrategyConstraints:
        if not isinstance(constraints, PitStrategyConstraints):
            raise PitNeutralizationError("Invalid strategy constraints.")

        prohibited = tuple(sorted(set(constraints.prohibited_pit_laps) | set(self.closed_laps)))

        return replace(
            constraints,
            prohibited_pit_laps=prohibited,
        )

    def payload(self) -> dict[str, object]:
        return {
            "scenario_fingerprint": self.scenario.fingerprint(),
            "closures": [closure.payload() for closure in self.closures],
            "closed_laps": list(self.closed_laps),
            "availability_assumed": True,
            "official_race_control_verified": False,
            "regulatory_compliance_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
