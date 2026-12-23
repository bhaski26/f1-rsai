"""Deterministic pit-window sensitivity analysis."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_optimization_contract import (
    PitCandidateStatus,
    PitOptimizationError,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_strategy_optimizer import (
    PitStrategyOptimizer,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitWindowPoint:
    """Best evaluated strategy beginning with a stop on one lap."""

    pit_lap: int
    best_remaining_time_seconds: float
    evaluated_candidates: int
    strategy_fingerprint: str

    def __post_init__(self) -> None:
        validate_integer("pit_lap", self.pit_lap, minimum=1)

        validate_integer(
            "evaluated_candidates",
            self.evaluated_candidates,
            minimum=1,
        )

        validate_finite_number(
            "best_remaining_time_seconds",
            self.best_remaining_time_seconds,
            minimum=0.0,
        )

        from f1_rsai.modeling.tyre_degradation_contract import (
            validate_digest,
        )

        validate_digest(
            "strategy_fingerprint",
            self.strategy_fingerprint,
        )

    def payload(self) -> dict[str, object]:
        return {
            "pit_lap": self.pit_lap,
            "best_remaining_time_seconds": (self.best_remaining_time_seconds),
            "evaluated_candidates": self.evaluated_candidates,
            "strategy_fingerprint": self.strategy_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class PitWindowResult:
    """Near-optimal evaluated first-stop laps."""

    tolerance_seconds: float
    points: tuple[PitWindowPoint, ...]

    def __post_init__(self) -> None:
        validate_finite_number(
            "tolerance_seconds",
            self.tolerance_seconds,
            minimum=0.0,
        )

        laps = tuple(point.pit_lap for point in self.points)

        if laps != tuple(sorted(set(laps))):
            raise PitOptimizationError("Pit-window laps must be unique and ordered.")

    @property
    def best_point(self) -> PitWindowPoint | None:
        if not self.points:
            return None

        return min(
            self.points,
            key=lambda point: (
                point.best_remaining_time_seconds,
                point.pit_lap,
                point.strategy_fingerprint,
            ),
        )

    @property
    def competitive_laps(self) -> tuple[int, ...]:
        best = self.best_point

        if best is None:
            return ()

        return tuple(
            point.pit_lap
            for point in self.points
            if (
                point.best_remaining_time_seconds - best.best_remaining_time_seconds
                <= self.tolerance_seconds + 1e-12
            )
        )

    @property
    def contiguous_windows(
        self,
    ) -> tuple[tuple[int, int], ...]:
        windows: list[tuple[int, int]] = []

        for lap in self.competitive_laps:
            if windows and lap == windows[-1][1] + 1:
                start, _ = windows[-1]
                windows[-1] = (start, lap)
            else:
                windows.append((lap, lap))

        return tuple(windows)

    def payload(self) -> dict[str, object]:
        return {
            "tolerance_seconds": self.tolerance_seconds,
            "points": [point.payload() for point in self.points],
            "competitive_laps": list(self.competitive_laps),
            "contiguous_windows": [list(window) for window in self.contiguous_windows],
            "coverage_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitWindowAnalyzer:
    """Analyze all scored stopping candidates, not just top-k results."""

    def __init__(
        self,
        optimizer: PitStrategyOptimizer,
        *,
        tolerance_seconds: float = 1.0,
    ) -> None:
        validate_finite_number(
            "tolerance_seconds",
            tolerance_seconds,
            minimum=0.0,
        )

        self.optimizer = optimizer
        self.tolerance_seconds = tolerance_seconds

    def analyze(
        self,
        race_state: PitRaceState,
        inventory: StrategyTyreInventory,
    ) -> PitWindowResult:
        best_by_lap: dict[int, tuple[float, str]] = {}
        counts: dict[int, int] = {}

        for plan in self.optimizer.generator.generate(
            race_state,
            inventory,
        ):
            if not plan.stops:
                continue

            outcome = self.optimizer.evaluate_candidate(plan)

            if outcome.status is not PitCandidateStatus.EVALUATED:
                continue

            if outcome.result is None:
                raise PitOptimizationError("Missing evaluated race-time result.")

            pit_lap = plan.stops[0].pit_lap

            candidate = (
                outcome.result.remaining_race_time_seconds,
                plan.fingerprint(),
            )

            counts[pit_lap] = counts.get(pit_lap, 0) + 1

            previous = best_by_lap.get(pit_lap)

            if previous is None or candidate < previous:
                best_by_lap[pit_lap] = candidate

        points = tuple(
            PitWindowPoint(
                pit_lap=lap,
                best_remaining_time_seconds=best_by_lap[lap][0],
                evaluated_candidates=counts[lap],
                strategy_fingerprint=best_by_lap[lap][1],
            )
            for lap in sorted(best_by_lap)
        )

        return PitWindowResult(
            tolerance_seconds=self.tolerance_seconds,
            points=points,
        )
