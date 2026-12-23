"""Reconcile previously recommended strategies with observed race events."""

from dataclasses import dataclass
from enum import Enum

from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateError,
    PitObservedTransition,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
    PitStrategyPlan,
    PlannedPitStop,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)


class PitRevisionStatus(str, Enum):
    """Continuation status after observed race progress."""

    CONTINUABLE = "continuable"
    INVALIDATED = "invalidated"
    RACE_FINISHED = "race_finished"


def stop_identity(
    stop: PlannedPitStop,
) -> tuple[int, str]:
    return stop.pit_lap, stop.tyre_set_id


def stop_payload(
    stop: PlannedPitStop,
) -> dict[str, object]:
    return {
        "pit_lap": stop.pit_lap,
        "tyre_set_id": stop.tyre_set_id,
    }


@dataclass(frozen=True, slots=True)
class PitStrategyRevision:
    """Reconciliation of an earlier plan with an observed transition."""

    previous_plan: PitStrategyPlan
    transition: PitObservedTransition

    def __post_init__(self) -> None:
        if (
            self.previous_plan.race_state != self.transition.before.race_state
            or self.previous_plan.inventory != self.transition.before.inventory
        ):
            raise PitDynamicStateError("Previous plan does not belong to the observation origin.")

    @property
    def elapsed_planned_stops(self) -> tuple[PlannedPitStop, ...]:
        completed = self.transition.after.race_state.completed_laps

        return tuple(stop for stop in self.previous_plan.stops if stop.pit_lap <= completed)

    @property
    def matched_stops(self) -> tuple[PlannedPitStop, ...]:
        executed = {stop_identity(stop) for stop in self.transition.update.executed_stops}

        return tuple(stop for stop in self.elapsed_planned_stops if stop_identity(stop) in executed)

    @property
    def missed_stops(self) -> tuple[PlannedPitStop, ...]:
        executed = {stop_identity(stop) for stop in self.transition.update.executed_stops}

        return tuple(
            stop for stop in self.elapsed_planned_stops if stop_identity(stop) not in executed
        )

    @property
    def unexpected_stops(self) -> tuple[PlannedPitStop, ...]:
        planned = {stop_identity(stop) for stop in self.elapsed_planned_stops}

        return tuple(
            stop
            for stop in self.transition.update.executed_stops
            if stop_identity(stop) not in planned
        )

    @property
    def future_stops(self) -> tuple[PlannedPitStop, ...]:
        completed = self.transition.after.race_state.completed_laps

        return tuple(stop for stop in self.previous_plan.stops if stop.pit_lap > completed)

    @property
    def execution_deviated(self) -> bool:
        return bool(self.missed_stops or self.unexpected_stops)

    def build_continuation(self) -> PitStrategyPlan:
        if self.transition.after.race_finished:
            raise PitDynamicStateError("Finished races have no continuation strategy.")

        return PitStrategyPlan(
            race_state=self.transition.after.race_state,
            inventory=self.transition.after.inventory,
            stops=self.future_stops,
            objective=self.previous_plan.objective,
            allow_remounting=self.previous_plan.allow_remounting,
            maximum_remount_age_laps=(self.previous_plan.maximum_remount_age_laps),
        )

    @property
    def continuation(self) -> PitStrategyPlan | None:
        if self.transition.after.race_finished:
            return None

        try:
            return self.build_continuation()
        except PitStrategyError:
            return None

    @property
    def invalidation_reason(self) -> str | None:
        if self.transition.after.race_finished:
            return "Race finished."

        try:
            _ = self.build_continuation()
        except PitStrategyError as error:
            return str(error)

        return None

    @property
    def status(self) -> PitRevisionStatus:
        if self.transition.after.race_finished:
            return PitRevisionStatus.RACE_FINISHED

        if self.continuation is None:
            return PitRevisionStatus.INVALIDATED

        return PitRevisionStatus.CONTINUABLE

    def payload(self) -> dict[str, object]:
        continuation = self.continuation

        return {
            "previous_plan_fingerprint": (self.previous_plan.fingerprint()),
            "transition_fingerprint": (self.transition.fingerprint()),
            "status": self.status.value,
            "matched_stops": [stop_payload(stop) for stop in self.matched_stops],
            "missed_stops": [stop_payload(stop) for stop in self.missed_stops],
            "unexpected_stops": [stop_payload(stop) for stop in self.unexpected_stops],
            "future_stops": [stop_payload(stop) for stop in self.future_stops],
            "execution_deviated": self.execution_deviated,
            "continuation_fingerprint": (
                continuation.fingerprint() if continuation is not None else None
            ),
            "invalidation_reason": self.invalidation_reason,
            "continuation_feasibility_verified": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitStrategyReconciler:
    """Reconcile a previous recommendation against observed execution."""

    def reconcile(
        self,
        previous_plan: PitStrategyPlan,
        transition: PitObservedTransition,
    ) -> PitStrategyRevision:
        return PitStrategyRevision(
            previous_plan,
            transition,
        )
