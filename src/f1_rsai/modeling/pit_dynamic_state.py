"""Observed race-state advancement and executed pit-stop reconciliation."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyError,
    PitTrackCondition,
    PlannedPitStop,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
    PitInventoryState,
    PitTyreInventoryEngine,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)

PIT_DYNAMIC_STATE_VERSION = "1.0.0"


class PitDynamicStateError(PitStrategyError):
    """Invalid dynamic race-state transition."""


@dataclass(frozen=True, slots=True)
class PitRaceSnapshot:
    """Observed race state and tyre inventory at a decision boundary."""

    race_state: PitRaceState
    inventory: StrategyTyreInventory
    elapsed_time_seconds: float
    revision: int = 0

    def __post_init__(self) -> None:
        validate_finite_number(
            "elapsed_time_seconds",
            self.elapsed_time_seconds,
            minimum=0.0,
        )

        validate_integer(
            "revision",
            self.revision,
            minimum=0,
        )

        _ = PitInventoryState(
            self.race_state,
            self.inventory,
        )

    @property
    def race_finished(self) -> bool:
        return self.race_state.race_finished

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_DYNAMIC_STATE_VERSION,
            "race_state": self.race_state.payload(),
            "inventory": self.inventory.payload(),
            "elapsed_time_seconds": self.elapsed_time_seconds,
            "revision": self.revision,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitObservedUpdate:
    """Observed progress since the previous race snapshot."""

    completed_laps: int
    elapsed_time_seconds: float
    track_condition: PitTrackCondition
    executed_stops: tuple[PlannedPitStop, ...] = ()

    def __post_init__(self) -> None:
        validate_integer(
            "completed_laps",
            self.completed_laps,
            minimum=0,
        )

        validate_finite_number(
            "elapsed_time_seconds",
            self.elapsed_time_seconds,
            minimum=0.0,
        )

        if not isinstance(
            self.track_condition,
            PitTrackCondition,
        ):
            raise PitDynamicStateError("Invalid observed track condition.")

        if not isinstance(self.executed_stops, tuple):
            raise PitDynamicStateError("Executed stops must be a tuple.")

        if any(not isinstance(stop, PlannedPitStop) for stop in self.executed_stops):
            raise PitDynamicStateError("Invalid executed pit stop.")

        laps = tuple(stop.pit_lap for stop in self.executed_stops)

        if laps != tuple(sorted(set(laps))):
            raise PitDynamicStateError("Executed pit stops must be unique and ordered.")

        if any(lap > self.completed_laps for lap in laps):
            raise PitDynamicStateError("Executed stop lies beyond observed race progress.")

    def payload(self) -> dict[str, object]:
        return {
            "completed_laps": self.completed_laps,
            "elapsed_time_seconds": self.elapsed_time_seconds,
            "track_condition": self.track_condition.value,
            "executed_stops": [
                {
                    "pit_lap": stop.pit_lap,
                    "tyre_set_id": stop.tyre_set_id,
                }
                for stop in self.executed_stops
            ],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def apply_observed_update(
    before: PitRaceSnapshot,
    update: PitObservedUpdate,
    policy: PitInventoryPolicy,
) -> PitRaceSnapshot:
    """Replay observed stops and advance the race to its new boundary."""

    previous = before.race_state

    if before.race_finished:
        raise PitDynamicStateError("Cannot advance a finished race.")

    if update.completed_laps < previous.completed_laps:
        raise PitDynamicStateError("Observed race progress cannot move backwards.")

    if update.completed_laps > previous.scheduled_laps:
        raise PitDynamicStateError("Observed race progress exceeds scheduled distance.")

    if update.elapsed_time_seconds < before.elapsed_time_seconds:
        raise PitDynamicStateError("Elapsed race time cannot move backwards.")

    if (
        update.completed_laps > previous.completed_laps
        and update.elapsed_time_seconds <= before.elapsed_time_seconds
    ):
        raise PitDynamicStateError("Completed laps require positive elapsed time.")

    if (
        update.completed_laps == previous.completed_laps
        and update.elapsed_time_seconds == before.elapsed_time_seconds
        and update.track_condition == previous.track_condition
        and not update.executed_stops
    ):
        raise PitDynamicStateError("Observed update contains no new information.")

    engine = PitTyreInventoryEngine(policy)

    state = PitInventoryState(
        previous,
        before.inventory,
    )

    for stop in update.executed_stops:
        if stop.pit_lap <= previous.completed_laps:
            raise PitDynamicStateError("Executed stop precedes the observation boundary.")

        if stop.pit_lap >= previous.scheduled_laps:
            raise PitDynamicStateError("Executed stop cannot occur after the final racing lap.")

        transition = engine.pit(
            state,
            pit_lap=stop.pit_lap,
            replacement_set_id=stop.tyre_set_id,
        )

        state = transition.after

    if update.completed_laps > state.race_state.completed_laps:
        state = engine.advance(
            state,
            completed_laps=update.completed_laps,
        )

    race_state = replace(
        state.race_state,
        track_condition=update.track_condition,
    )

    return PitRaceSnapshot(
        race_state=race_state,
        inventory=state.inventory,
        elapsed_time_seconds=update.elapsed_time_seconds,
        revision=before.revision + 1,
    )


@dataclass(frozen=True, slots=True)
class PitObservedTransition:
    """Validated before-and-after observation transition."""

    before: PitRaceSnapshot
    update: PitObservedUpdate
    after: PitRaceSnapshot
    policy: PitInventoryPolicy

    def __post_init__(self) -> None:
        expected = apply_observed_update(
            self.before,
            self.update,
            self.policy,
        )

        if expected != self.after:
            raise PitDynamicStateError("Observed transition does not match replayed state.")

    @property
    def laps_advanced(self) -> int:
        return self.after.race_state.completed_laps - self.before.race_state.completed_laps

    @property
    def elapsed_delta_seconds(self) -> float:
        return self.after.elapsed_time_seconds - self.before.elapsed_time_seconds

    @property
    def executed_stop_count(self) -> int:
        return len(self.update.executed_stops)

    @property
    def condition_changed(self) -> bool:
        return self.before.race_state.track_condition != self.after.race_state.track_condition

    def payload(self) -> dict[str, object]:
        return {
            "before_fingerprint": self.before.fingerprint(),
            "update": self.update.payload(),
            "inventory_policy": {
                "allow_remounting": self.policy.allow_remounting,
                "maximum_remount_age_laps": (self.policy.maximum_remount_age_laps),
            },
            "after_fingerprint": self.after.fingerprint(),
            "laps_advanced": self.laps_advanced,
            "elapsed_delta_seconds": self.elapsed_delta_seconds,
            "executed_stop_count": self.executed_stop_count,
            "condition_changed": self.condition_changed,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitDynamicStateEngine:
    """Advance immutable race snapshots from observed race events."""

    def __init__(
        self,
        policy: PitInventoryPolicy | None = None,
    ) -> None:
        self.policy = PitInventoryPolicy() if policy is None else policy

    def advance(
        self,
        snapshot: PitRaceSnapshot,
        update: PitObservedUpdate,
    ) -> PitObservedTransition:
        after = apply_observed_update(
            snapshot,
            update,
            self.policy,
        )

        return PitObservedTransition(
            before=snapshot,
            update=update,
            after=after,
            policy=self.policy,
        )
