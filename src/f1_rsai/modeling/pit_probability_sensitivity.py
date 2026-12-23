"""Probability stress testing and strategy preference sensitivity."""

from dataclasses import dataclass, replace
from math import fsum

from f1_rsai.modeling.pit_strategy_contract import validate_identifier
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustnessAnalyzer,
    PitRobustnessError,
    PitRobustnessMatrix,
    PitRobustScenario,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitProbabilityStress:
    """Replace one scenario probability and rescale all others."""

    scenario_id: str
    target_probability: float

    def __post_init__(self) -> None:
        validate_identifier(
            "scenario_id",
            self.scenario_id,
        )

        validate_finite_number(
            "target_probability",
            self.target_probability,
            minimum=0.0,
            maximum=1.0,
        )

        if not 0.0 < self.target_probability < 1.0:
            raise PitRobustnessError("Stress probability must be strictly between zero and one.")

    def apply(
        self,
        matrix: PitRobustnessMatrix,
    ) -> PitRobustnessMatrix:
        if len(matrix.scenarios) < 2:
            raise PitRobustnessError("Probability stress requires multiple scenarios.")

        selected = tuple(
            scenario for scenario in matrix.scenarios if scenario.scenario_id == self.scenario_id
        )

        if len(selected) != 1:
            raise PitRobustnessError("Unknown stress scenario.")

        remaining_probability = fsum(
            scenario.probability
            for scenario in matrix.scenarios
            if scenario.scenario_id != self.scenario_id
        )

        if remaining_probability <= 0.0:
            raise PitRobustnessError("Cannot rescale remaining scenario probabilities.")

        scale = (1.0 - self.target_probability) / remaining_probability

        scenarios = tuple(
            PitRobustScenario(
                scenario.scenario_id,
                (
                    self.target_probability
                    if scenario.scenario_id == self.scenario_id
                    else scenario.probability * scale
                ),
            )
            for scenario in matrix.scenarios
        )

        return replace(
            matrix,
            scenarios=scenarios,
        )

    def payload(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "target_probability": self.target_probability,
        }


@dataclass(frozen=True, slots=True)
class PitSensitivityPoint:
    """Optimization outcome under one probability stress."""

    stress: PitProbabilityStress
    matrix: PitRobustnessMatrix
    reference_strategy_fingerprint: str

    def __post_init__(self) -> None:
        _ = self.matrix.strategy_for(self.reference_strategy_fingerprint)

        probabilities = {item.scenario_id: item.probability for item in self.matrix.scenarios}

        if probabilities.get(self.stress.scenario_id) != self.stress.target_probability:
            raise PitRobustnessError("Sensitivity point probability mismatch.")

    @property
    def winner_fingerprint(self) -> str:
        return PitRobustnessAnalyzer().evaluate(self.matrix).expected_best.strategy_fingerprint

    @property
    def winner_expected_time_seconds(self) -> float:
        return PitRobustnessAnalyzer().evaluate(self.matrix).expected_best.expected_time_seconds

    @property
    def reference_expected_time_seconds(self) -> float:
        strategy = self.matrix.strategy_for(self.reference_strategy_fingerprint)

        return fsum(
            scenario.probability * strategy.time_for(scenario.scenario_id)
            for scenario in self.matrix.scenarios
        )

    @property
    def reference_regret_seconds(self) -> float:
        return max(
            0.0,
            self.reference_expected_time_seconds - self.winner_expected_time_seconds,
        )

    @property
    def preference_changed(self) -> bool:
        return self.winner_fingerprint != self.reference_strategy_fingerprint

    def payload(self) -> dict[str, object]:
        return {
            "stress": self.stress.payload(),
            "matrix_fingerprint": self.matrix.fingerprint(),
            "reference_strategy_fingerprint": (self.reference_strategy_fingerprint),
            "winner_fingerprint": self.winner_fingerprint,
            "winner_expected_time_seconds": (self.winner_expected_time_seconds),
            "reference_expected_time_seconds": (self.reference_expected_time_seconds),
            "reference_regret_seconds": (self.reference_regret_seconds),
            "preference_changed": self.preference_changed,
        }


@dataclass(frozen=True, slots=True)
class PitSensitivityResult:
    """Probability sweep with explicit strategy preference changes."""

    baseline: PitRobustnessMatrix
    scenario_id: str
    points: tuple[PitSensitivityPoint, ...]

    def __post_init__(self) -> None:
        validate_identifier(
            "scenario_id",
            self.scenario_id,
        )

        if not isinstance(self.points, tuple) or not self.points:
            raise PitRobustnessError("Sensitivity points must be a nonempty tuple.")

        probabilities = tuple(point.stress.target_probability for point in self.points)

        if probabilities != tuple(sorted(set(probabilities))):
            raise PitRobustnessError("Sensitivity probabilities must be unique and ordered.")

        reference = (
            PitRobustnessAnalyzer().evaluate(self.baseline).expected_best.strategy_fingerprint
        )

        for point in self.points:
            if point.stress.scenario_id != self.scenario_id:
                raise PitRobustnessError("Sensitivity scenario mismatch.")

            if point.reference_strategy_fingerprint != reference:
                raise PitRobustnessError("Sensitivity reference mismatch.")

            expected = point.stress.apply(self.baseline)

            if expected.fingerprint() != point.matrix.fingerprint():
                raise PitRobustnessError("Sensitivity matrix mismatch.")

    @property
    def preference_change_count(self) -> int:
        return sum(point.preference_changed for point in self.points)

    @property
    def maximum_reference_regret_seconds(self) -> float:
        return max(point.reference_regret_seconds for point in self.points)

    @property
    def transition_intervals(
        self,
    ) -> tuple[tuple[float, float], ...]:
        return tuple(
            (
                previous.stress.target_probability,
                current.stress.target_probability,
            )
            for previous, current in zip(
                self.points[:-1],
                self.points[1:],
                strict=True,
            )
            if previous.winner_fingerprint != current.winner_fingerprint
        )

    @property
    def robust_across_grid(self) -> bool:
        return self.preference_change_count == 0

    def payload(self) -> dict[str, object]:
        return {
            "baseline_fingerprint": self.baseline.fingerprint(),
            "scenario_id": self.scenario_id,
            "points": [point.payload() for point in self.points],
            "preference_change_count": self.preference_change_count,
            "maximum_reference_regret_seconds": (self.maximum_reference_regret_seconds),
            "transition_intervals": [list(interval) for interval in self.transition_intervals],
            "robust_across_grid": self.robust_across_grid,
            "continuous_probability_robustness_proven": False,
            "probabilities_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitProbabilitySensitivityAnalyzer:
    """Stress one scenario probability over a bounded grid."""

    def __init__(
        self,
        *,
        maximum_points: int = 1000,
    ) -> None:
        validate_integer(
            "maximum_points",
            maximum_points,
            minimum=1,
        )

        self.maximum_points = maximum_points

    def evaluate(
        self,
        matrix: PitRobustnessMatrix,
        *,
        scenario_id: str,
        probabilities: tuple[float, ...],
    ) -> PitSensitivityResult:
        if not isinstance(probabilities, tuple):
            raise PitRobustnessError("Probability grid must be a tuple.")

        if not probabilities:
            raise PitRobustnessError("Probability grid cannot be empty.")

        if len(probabilities) > self.maximum_points:
            raise PitRobustnessError("Probability sensitivity budget exceeded.")

        stresses = tuple(
            PitProbabilityStress(
                scenario_id,
                probability,
            )
            for probability in probabilities
        )

        if len(set(probabilities)) != len(probabilities):
            raise PitRobustnessError("Duplicate probability grid value.")

        reference = PitRobustnessAnalyzer().evaluate(matrix).expected_best.strategy_fingerprint

        points = tuple(
            PitSensitivityPoint(
                stress=stress,
                matrix=stress.apply(matrix),
                reference_strategy_fingerprint=reference,
            )
            for stress in sorted(
                stresses,
                key=lambda item: item.target_probability,
            )
        )

        return PitSensitivityResult(
            baseline=matrix,
            scenario_id=scenario_id,
            points=points,
        )
