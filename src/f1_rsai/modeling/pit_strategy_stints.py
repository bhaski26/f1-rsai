"""Deterministic conversion of pit-stop plans into future race stints."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
    PitStrategyPlan,
    StrategyTyreSet,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class StrategyStint:
    """A consecutive interval of future race laps on one tyre set."""

    start_lap: int
    end_lap: int
    tyre: StrategyTyreSet

    def __post_init__(self) -> None:
        validate_integer("start_lap", self.start_lap, minimum=1)
        validate_integer("end_lap", self.end_lap, minimum=1)

        if self.end_lap < self.start_lap:
            raise PitStrategyError("Stint end precedes stint start.")

        if not isinstance(self.tyre, StrategyTyreSet):
            raise PitStrategyError("Invalid stint tyre.")

    @property
    def lap_count(self) -> int:
        return self.end_lap - self.start_lap + 1

    @property
    def first_lap_tyre_age(self) -> int:
        return self.tyre.age_laps + 1

    @property
    def final_tyre_age(self) -> int:
        return self.tyre.age_laps + self.lap_count

    def tyre_age_at(self, race_lap: int) -> int:
        validate_integer("race_lap", race_lap, minimum=1)

        if not self.start_lap <= race_lap <= self.end_lap:
            raise PitStrategyError("Race lap lies outside the stint.")

        return self.tyre.age_laps + race_lap - self.start_lap + 1

    def payload(self) -> dict[str, object]:
        return {
            "start_lap": self.start_lap,
            "end_lap": self.end_lap,
            "tyre": self.tyre.payload(),
            "lap_count": self.lap_count,
            "first_lap_tyre_age": self.first_lap_tyre_age,
            "final_tyre_age": self.final_tyre_age,
        }


def build_strategy_stints(
    plan: PitStrategyPlan,
) -> tuple[StrategyStint, ...]:
    """Construct the complete future race-lap partition."""
    if not isinstance(plan, PitStrategyPlan):
        raise PitStrategyError("Invalid pit strategy plan.")

    state = plan.race_state

    if state.race_finished:
        return ()

    start_lap = state.completed_laps + 1
    tyre = state.current_tyre
    stints: list[StrategyStint] = []

    for stop, replacement in zip(
        plan.stops,
        plan.replacement_tyres(),
        strict=True,
    ):
        stints.append(
            StrategyStint(
                start_lap=start_lap,
                end_lap=stop.pit_lap,
                tyre=tyre,
            )
        )

        start_lap = stop.pit_lap + 1
        tyre = replacement

    stints.append(
        StrategyStint(
            start_lap=start_lap,
            end_lap=state.scheduled_laps,
            tyre=tyre,
        )
    )

    return tuple(stints)


@dataclass(frozen=True, slots=True)
class StrategyStintSchedule:
    """A validated and reproducible expansion of a strategy plan."""

    plan: PitStrategyPlan
    stints: tuple[StrategyStint, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.plan, PitStrategyPlan):
            raise PitStrategyError("Invalid strategy plan.")

        expected = build_strategy_stints(self.plan)

        if self.stints != expected:
            raise PitStrategyError("Stint schedule does not match strategy plan.")

    @classmethod
    def from_plan(
        cls,
        plan: PitStrategyPlan,
    ) -> "StrategyStintSchedule":
        return cls(
            plan=plan,
            stints=build_strategy_stints(plan),
        )

    @property
    def total_laps(self) -> int:
        return sum(stint.lap_count for stint in self.stints)

    def stint_for(self, race_lap: int) -> StrategyStint:
        validate_integer("race_lap", race_lap, minimum=1)

        for stint in self.stints:
            if stint.start_lap <= race_lap <= stint.end_lap:
                return stint

        raise PitStrategyError("Race lap lies outside the future schedule.")

    def payload(self) -> dict[str, object]:
        return {
            "plan_fingerprint": self.plan.fingerprint(),
            "stints": [stint.payload() for stint in self.stints],
            "total_laps": self.total_laps,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
