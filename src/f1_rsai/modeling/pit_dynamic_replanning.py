"""Dynamic pit-strategy selection with recommendation hysteresis."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateError,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)

PIT_DYNAMIC_REPLANNING_VERSION = "1.0.0"


class PitReplanningStatus(str, Enum):
    """Reason for the selected replanning decision."""

    INITIAL = "initial"
    RETAINED = "retained"
    IMPROVED = "improved"
    FORCED = "forced"
    NO_FEASIBLE_STRATEGY = "no_feasible_strategy"
    RACE_FINISHED = "race_finished"


@dataclass(frozen=True, slots=True)
class PitReplanningConfig:
    """Minimum score improvement required to change strategy."""

    minimum_improvement_seconds: float = 0.5

    def __post_init__(self) -> None:
        validate_finite_number(
            "minimum_improvement_seconds",
            self.minimum_improvement_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "minimum_improvement_seconds": (self.minimum_improvement_seconds),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitReplanningCandidate:
    """Comparable strategy score at a single decision boundary."""

    plan: PitStrategyPlan
    score_seconds: float
    forecast_fingerprint: str
    evaluation_context_fingerprint: str

    def __post_init__(self) -> None:
        validate_finite_number(
            "score_seconds",
            self.score_seconds,
            minimum=0.0,
        )

        validate_digest(
            "forecast_fingerprint",
            self.forecast_fingerprint,
        )

        validate_digest(
            "evaluation_context_fingerprint",
            self.evaluation_context_fingerprint,
        )

    def payload(self) -> dict[str, object]:
        return {
            "plan_fingerprint": self.plan.fingerprint(),
            "score_seconds": self.score_seconds,
            "forecast_fingerprint": self.forecast_fingerprint,
            "evaluation_context_fingerprint": (self.evaluation_context_fingerprint),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def validate_candidate_context(
    candidate: PitReplanningCandidate,
    snapshot: PitRaceSnapshot,
    context_fingerprint: str,
) -> None:
    if (
        candidate.plan.race_state != snapshot.race_state
        or candidate.plan.inventory != snapshot.inventory
    ):
        raise PitDynamicStateError("Replanning candidate belongs to a different race snapshot.")

    if candidate.evaluation_context_fingerprint != context_fingerprint:
        raise PitDynamicStateError("Replanning candidate evaluation context mismatch.")


def choose_replanning_candidate(
    snapshot: PitRaceSnapshot,
    configuration: PitReplanningConfig,
    best: PitReplanningCandidate | None,
    incumbent: PitReplanningCandidate | None,
    previous_strategy_available: bool,
) -> tuple[
    PitReplanningStatus,
    PitReplanningCandidate | None,
]:
    """Select a recommendation without comparing stale forecasts."""

    if snapshot.race_finished:
        return PitReplanningStatus.RACE_FINISHED, None

    if best is None and incumbent is None:
        return (
            PitReplanningStatus.NO_FEASIBLE_STRATEGY,
            None,
        )

    if incumbent is None:
        status = (
            PitReplanningStatus.FORCED
            if previous_strategy_available
            else PitReplanningStatus.INITIAL
        )

        return status, best

    if best is None:
        return PitReplanningStatus.RETAINED, incumbent

    if best.plan.fingerprint() == incumbent.plan.fingerprint():
        return PitReplanningStatus.RETAINED, incumbent

    improvement = incumbent.score_seconds - best.score_seconds

    if improvement > 0.0 and improvement >= configuration.minimum_improvement_seconds:
        return PitReplanningStatus.IMPROVED, best

    return PitReplanningStatus.RETAINED, incumbent


@dataclass(frozen=True, slots=True)
class PitReplanningDecision:
    """Validated dynamic recommendation and its comparison evidence."""

    snapshot: PitRaceSnapshot
    configuration: PitReplanningConfig
    evaluation_context_fingerprint: str
    best: PitReplanningCandidate | None
    incumbent: PitReplanningCandidate | None
    previous_strategy_available: bool
    status: PitReplanningStatus
    selected: PitReplanningCandidate | None

    def __post_init__(self) -> None:
        validate_digest(
            "evaluation_context_fingerprint",
            self.evaluation_context_fingerprint,
        )

        if not isinstance(
            self.previous_strategy_available,
            bool,
        ):
            raise PitDynamicStateError("Previous strategy availability must be boolean.")

        if self.incumbent is not None and not self.previous_strategy_available:
            raise PitDynamicStateError("Incumbent requires a previous strategy.")

        for candidate in (
            self.best,
            self.incumbent,
            self.selected,
        ):
            if candidate is not None:
                validate_candidate_context(
                    candidate,
                    self.snapshot,
                    self.evaluation_context_fingerprint,
                )

        if (
            self.best is not None
            and self.incumbent is not None
            and (
                self.best.plan.fingerprint() == self.incumbent.plan.fingerprint()
                and self.best.score_seconds != self.incumbent.score_seconds
            )
        ):
            raise PitDynamicStateError("Identical plans have inconsistent scores.")

        if self.snapshot.race_finished and any(
            candidate is not None
            for candidate in (
                self.best,
                self.incumbent,
                self.selected,
            )
        ):
            raise PitDynamicStateError("Finished races cannot contain active recommendations.")

        expected_status, expected_selected = choose_replanning_candidate(
            self.snapshot,
            self.configuration,
            self.best,
            self.incumbent,
            self.previous_strategy_available,
        )

        if self.status != expected_status or self.selected != expected_selected:
            raise PitDynamicStateError("Replanning decision does not match selection policy.")

    @property
    def available_improvement_seconds(self) -> float | None:
        if self.best is None or self.incumbent is None:
            return None

        return self.incumbent.score_seconds - self.best.score_seconds

    @property
    def realized_score_improvement_seconds(self) -> float | None:
        if self.selected is None or self.incumbent is None:
            return None

        return self.incumbent.score_seconds - self.selected.score_seconds

    @property
    def strategy_changed(self) -> bool:
        return self.status in (
            PitReplanningStatus.IMPROVED,
            PitReplanningStatus.FORCED,
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_DYNAMIC_REPLANNING_VERSION,
            "snapshot_fingerprint": self.snapshot.fingerprint(),
            "configuration": self.configuration.payload(),
            "evaluation_context_fingerprint": (self.evaluation_context_fingerprint),
            "previous_strategy_available": (self.previous_strategy_available),
            "status": self.status.value,
            "best": (self.best.payload() if self.best is not None else None),
            "incumbent": (self.incumbent.payload() if self.incumbent is not None else None),
            "selected": (self.selected.payload() if self.selected is not None else None),
            "available_improvement_seconds": (self.available_improvement_seconds),
            "realized_score_improvement_seconds": (self.realized_score_improvement_seconds),
            "strategy_changed": self.strategy_changed,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


PitBestStrategyProvider = Callable[
    [PitRaceSnapshot],
    PitReplanningCandidate | None,
]

PitIncumbentEvaluator = Callable[
    [PitStrategyPlan],
    PitReplanningCandidate | None,
]


class PitDynamicReplanner:
    """Reoptimize and compare an incumbent at the latest race boundary."""

    def __init__(
        self,
        best_provider: PitBestStrategyProvider,
        incumbent_evaluator: PitIncumbentEvaluator,
        evaluation_context_fingerprint: str,
        configuration: PitReplanningConfig | None = None,
    ) -> None:
        validate_digest(
            "evaluation_context_fingerprint",
            evaluation_context_fingerprint,
        )

        if not callable(best_provider):
            raise PitDynamicStateError("Best strategy provider must be callable.")

        if not callable(incumbent_evaluator):
            raise PitDynamicStateError("Incumbent evaluator must be callable.")

        self.best_provider = best_provider
        self.incumbent_evaluator = incumbent_evaluator
        self.evaluation_context_fingerprint = evaluation_context_fingerprint

        self.configuration = PitReplanningConfig() if configuration is None else configuration

    def replan(
        self,
        snapshot: PitRaceSnapshot,
        *,
        continuation: PitStrategyPlan | None = None,
        previous_strategy_available: bool = False,
    ) -> PitReplanningDecision:
        if not isinstance(
            previous_strategy_available,
            bool,
        ):
            raise PitDynamicStateError("Previous strategy availability must be boolean.")

        if continuation is not None:
            if (
                continuation.race_state != snapshot.race_state
                or continuation.inventory != snapshot.inventory
            ):
                raise PitDynamicStateError("Continuation belongs to a stale race boundary.")

            previous_strategy_available = True

        best = None
        incumbent = None

        if not snapshot.race_finished:
            best = self.best_provider(snapshot)

            if continuation is not None:
                incumbent = self.incumbent_evaluator(continuation)

                if incumbent is not None and incumbent.plan != continuation:
                    raise PitDynamicStateError("Incumbent evaluator returned a different strategy.")

        status, selected = choose_replanning_candidate(
            snapshot,
            self.configuration,
            best,
            incumbent,
            previous_strategy_available,
        )

        return PitReplanningDecision(
            snapshot=snapshot,
            configuration=self.configuration,
            evaluation_context_fingerprint=(self.evaluation_context_fingerprint),
            best=best,
            incumbent=incumbent,
            previous_strategy_available=previous_strategy_available,
            status=status,
            selected=selected,
        )


class PitDeterministicReplanningAdapter:
    """Connect deterministic strategy optimization to dynamic replanning."""

    def __init__(
        self,
        optimizer: PitStrategyOptimizer,
        evaluation_context_fingerprint: str,
    ) -> None:
        validate_digest(
            "evaluation_context_fingerprint",
            evaluation_context_fingerprint,
        )

        self.optimizer = optimizer
        self.evaluation_context_fingerprint = evaluation_context_fingerprint

    def best(
        self,
        snapshot: PitRaceSnapshot,
    ) -> PitReplanningCandidate | None:
        if snapshot.race_finished:
            return None

        result = self.optimizer.optimize(
            snapshot.race_state,
            snapshot.inventory,
        )

        forecast = result.best_strategy

        if forecast is None:
            return None

        return PitReplanningCandidate(
            plan=forecast.plan,
            score_seconds=forecast.remaining_race_time_seconds,
            forecast_fingerprint=forecast.fingerprint(),
            evaluation_context_fingerprint=(self.evaluation_context_fingerprint),
        )

    def evaluate(
        self,
        plan: PitStrategyPlan,
    ) -> PitReplanningCandidate | None:
        outcome = self.optimizer.evaluate_candidate(plan)

        if outcome.status != PitCandidateStatus.EVALUATED:
            return None

        forecast = outcome.result

        if forecast is None:
            raise PitDynamicStateError("Evaluated strategy has no forecast.")

        return PitReplanningCandidate(
            plan=forecast.plan,
            score_seconds=forecast.remaining_race_time_seconds,
            forecast_fingerprint=forecast.fingerprint(),
            evaluation_context_fingerprint=(self.evaluation_context_fingerprint),
        )

    def replanner(
        self,
        configuration: PitReplanningConfig | None = None,
    ) -> PitDynamicReplanner:
        return PitDynamicReplanner(
            self.best,
            self.evaluate,
            self.evaluation_context_fingerprint,
            configuration,
        )
