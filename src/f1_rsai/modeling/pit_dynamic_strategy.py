"""Orchestrate observation-driven pit-strategy replanning."""

from collections.abc import Callable

from f1_rsai.modeling.pit_decision_history import (
    PitDecisionHistory,
)
from f1_rsai.modeling.pit_dynamic_replanning import (
    PitDynamicReplanner,
    PitReplanningDecision,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateEngine,
    PitDynamicStateError,
    PitObservedUpdate,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_strategy_revision import (
    PitStrategyReconciler,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)

PitReplannerFactory = Callable[
    [PitRaceSnapshot],
    PitDynamicReplanner,
]


class PitDynamicStrategyEngine:
    """Maintain immutable decision history across observed race updates."""

    def __init__(
        self,
        replanner_factory: PitReplannerFactory,
        *,
        inventory_policy: PitInventoryPolicy | None = None,
    ) -> None:
        if not callable(replanner_factory):
            raise PitDynamicStateError("Replanner factory must be callable.")

        self.replanner_factory = replanner_factory
        self.state_engine = PitDynamicStateEngine(inventory_policy)
        self.reconciler = PitStrategyReconciler()

    def replanner_for(
        self,
        snapshot: PitRaceSnapshot,
    ) -> PitDynamicReplanner:
        if snapshot.race_finished:
            return PitDynamicReplanner(
                lambda _: None,
                lambda _: None,
                degradation_fingerprint(
                    {
                        "snapshot": snapshot.fingerprint(),
                        "race_finished": True,
                    }
                ),
            )

        replanner = self.replanner_factory(snapshot)

        if not isinstance(
            replanner,
            PitDynamicReplanner,
        ):
            raise PitDynamicStateError("Factory returned an invalid replanner.")

        return replanner

    def initialize(
        self,
        snapshot: PitRaceSnapshot,
    ) -> PitDecisionHistory:
        decision = self.replanner_for(snapshot).replan(snapshot)

        return PitDecisionHistory().append(decision)

    def update(
        self,
        history: PitDecisionHistory,
        observation: PitObservedUpdate,
    ) -> PitDecisionHistory:
        previous = history.latest

        if previous is None:
            raise PitDynamicStateError("Initialize decision history before applying observations.")

        transition = self.state_engine.advance(
            previous.decision.snapshot,
            observation,
        )

        previous_selected = previous.decision.selected
        revision = None
        continuation = None

        if previous_selected is not None:
            revision = self.reconciler.reconcile(
                previous_selected.plan,
                transition,
            )

            continuation = revision.continuation

        replanner = self.replanner_for(transition.after)

        decision = replanner.replan(
            transition.after,
            continuation=continuation,
            previous_strategy_available=(previous_selected is not None),
        )

        return history.append(
            decision,
            transition=transition,
            revision=revision,
        )

    def replay(
        self,
        initial_snapshot: PitRaceSnapshot,
        observations: tuple[PitObservedUpdate, ...],
    ) -> PitDecisionHistory:
        if not isinstance(observations, tuple):
            raise PitDynamicStateError("Replay observations must be a tuple.")

        history = self.initialize(initial_snapshot)

        for observation in observations:
            history = self.update(
                history,
                observation,
            )

        return history

    @staticmethod
    def latest_decision(
        history: PitDecisionHistory,
    ) -> PitReplanningDecision:
        latest = history.latest

        if latest is None:
            raise PitDynamicStateError("Decision history is empty.")

        return latest.decision
